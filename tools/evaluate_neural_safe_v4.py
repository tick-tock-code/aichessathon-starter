"""Evaluate float/quantised bounded residual inference on a held-out split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from engine_neural_safe_v4 import BoundedResidualHalfKP  # noqa: E402
from tools.train_neural_safe_v4 import ResidualNet  # noqa: E402


def summarize(
    base: np.ndarray, target: np.ndarray, residual: np.ndarray, bound: int
) -> dict[str, object]:
    hybrid = base + np.clip(residual, -bound, bound)
    errors = np.abs(hybrid - target)
    masks = {str(limit): np.abs(target - base) >= limit for limit in (100, 200, 500)}
    return {
        "mae_cp": float(errors.mean()),
        "sign_accuracy": float(np.mean((hybrid >= 0) == (target >= 0))),
        "errors_ge_100": int(np.sum(errors >= 100)),
        "errors_ge_200": int(np.sum(errors >= 200)),
        "errors_ge_500": int(np.sum(errors >= 500)),
        "worst_error_cp": float(errors.max()) if errors.size else 0.0,
        "tail_mae_cp": {
            key: float(errors[mask].mean()) if mask.any() else None for key, mask in masks.items()
        },
        "saturation_rate": float(np.mean(np.abs(residual) >= bound)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.dataset, allow_pickle=False) as data:
        split = np.asarray(data["split"], dtype=np.uint8)
        selected = split == args.split
        features = np.asarray(data["features"], dtype=np.uint16)[selected]
        turns = np.asarray(data["turn"], dtype=np.uint8)[selected]
        target = np.asarray(data["target_cp"], dtype=np.float32)[selected]
        base = np.asarray(data["handcrafted_cp"], dtype=np.float32)[selected]
        fens = np.asarray(data["fen"]).astype(str)[selected]
        strata = np.asarray(data["stratum"]).astype(str)[selected]
        mate = np.asarray(data["mate"], dtype=np.uint8)[selected]
    float_model = ResidualNet()
    float_model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    float_model.eval()
    with torch.no_grad():
        float_residual = (
            float_model(torch.from_numpy(features), torch.from_numpy(turns)).numpy() * 400.0
        )
    quant_model = BoundedResidualHalfKP.from_shipped_weights(str(args.weights), bound_cp=100)
    if not quant_model.enabled:
        raise RuntimeError("quantised v4 weights failed to load")
    quant_residual: list[float] = []
    quant_base: list[int] = []
    for fen in fens:
        board = chess.Board(fen)
        quant_model.start(board)
        quant_residual.append(float(quant_model.residual(board)))
        quant_base.append(int(base[len(quant_base)]))
    quant_res = np.asarray(quant_residual, dtype=np.float32)
    quant_b = np.asarray(quant_base, dtype=np.float32)
    parity = np.abs(float_residual - quant_res)
    out: dict[str, object] = {
        "split": args.split,
        "rows": int(target.size),
        "residual_parity_cp": {
            "median_abs_cp": float(np.median(parity)),
            "p99_abs_cp": float(np.percentile(parity, 99)),
            "max_abs_cp": float(np.max(parity)) if parity.size else 0.0,
        },
        "base": summarize(quant_b, target, np.zeros_like(target), 1),
        "float_full_value": summarize(quant_b, target, float_residual, 2_000),
        "quantised_full_value": summarize(quant_b, target, quant_res, 2_000),
        "hybrids": {
            str(bound): summarize(quant_b, target, quant_res, bound) for bound in (25, 50, 100)
        },
        "strata": {},
        "mate_rows": int(mate.sum()),
    }
    strata_out = out["strata"]
    assert isinstance(strata_out, dict)
    for name in sorted(set(strata)):
        mask = strata == name
        strata_out[name] = {
            "rows": int(mask.sum()),
            "base_mae_cp": float(np.abs(quant_b[mask] - target[mask]).mean()),
            "hybrid50_mae_cp": float(
                np.abs(quant_b[mask] + np.clip(quant_res[mask], -50, 50) - target[mask]).mean()
            ),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
