"""Export and validate compact inference weights for the team-trained HalfKP NNUE."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_halfkp import HalfKPNNUE  # noqa: E402
from tools.train_halfkp import HalfKPNet  # noqa: E402


def quantise(values: np.ndarray, maximum_scale: float = 32_760.0) -> tuple[np.ndarray, float]:
    """Symmetrically quantise one tensor to int16 and return its exact scale."""
    values = np.asarray(values, dtype=np.float32)
    maximum = float(np.max(np.abs(values))) if values.size else 0.0
    scale = maximum_scale if maximum == 0.0 else min(maximum_scale, 32_760.0 / maximum)
    result = np.clip(np.rint(values * scale), -32_760, 32_760).astype(np.int16)
    return result, scale


def export(model: HalfKPNet, destination: Path) -> None:
    state = model.state_dict()
    feature_weights = state["transformer.weight"].cpu().numpy()[:-1]
    feature_bias = state["transformer_bias"].cpu().numpy()
    maximum = max(float(np.max(np.abs(feature_weights))), float(np.max(np.abs(feature_bias))))
    feature_scale = min(16_384.0, 32_760.0 / max(maximum, 1e-12))
    feature_weights_q = np.clip(
        np.rint(feature_weights * feature_scale), -32_760, 32_760
    ).astype(np.int16)
    feature_bias_q = np.rint(feature_bias * feature_scale).astype(np.int32)

    arrays: dict[str, np.ndarray] = {
        "format_version": np.asarray(1, dtype=np.int16),
        "feature_weights": feature_weights_q,
        "feature_bias": feature_bias_q,
        "feature_scale": np.asarray(feature_scale, dtype=np.float32),
    }
    mapping = {
        "hidden_one_weight": "hidden_one.weight",
        "hidden_one_bias": "hidden_one.bias",
        "hidden_two_weight": "hidden_two.weight",
        "hidden_two_bias": "hidden_two.bias",
        "output_weight": "output.weight",
        "output_bias": "output.bias",
    }
    for exported_name, state_name in mapping.items():
        quantised, scale = quantise(state[state_name].cpu().numpy())
        arrays[exported_name] = quantised
        arrays[f"{exported_name}_scale"] = np.asarray(scale, dtype=np.float32)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)


def test_rows(dataset: Path, limit: int) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    turns: list[np.ndarray] = []
    paths = sorted(dataset.glob("*.npz")) if dataset.is_dir() else [dataset]
    remaining = limit
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            selected = np.flatnonzero(np.asarray(data["split"]) == 2)[:remaining]
            features.append(np.asarray(data["features"])[selected])
            turns.append(np.asarray(data["turn"])[selected])
        remaining -= len(selected)
        if remaining <= 0:
            break
    if not features or not sum(len(item) for item in features):
        raise ValueError("no test rows found")
    return np.concatenate(features), np.concatenate(turns)


def parity(
    model: HalfKPNet,
    inference: HalfKPNNUE,
    features: np.ndarray,
    turns: np.ndarray,
    device: torch.device,
) -> dict[str, float | int]:
    float_predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(features), 4_096):
            batch_features = torch.from_numpy(features[offset : offset + 4_096]).to(device)
            batch_turns = torch.from_numpy(turns[offset : offset + 4_096]).to(device)
            prediction = model(batch_features, batch_turns) * 400.0
            float_predictions.append(prediction.cpu().numpy())
    expected = np.concatenate(float_predictions)
    actual = np.asarray(
        [
            inference.evaluate_encoded(encoded, bool(turn))
            for encoded, turn in zip(features, turns, strict=True)
        ],
        dtype=np.float32,
    )
    error = np.abs(expected - actual)
    return {
        "rows": len(error),
        "median_abs_cp": float(np.median(error)),
        "p99_abs_cp": float(np.percentile(error, 99)),
        "max_abs_cp": float(np.max(error)),
        "mean_abs_cp": float(np.mean(error)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact HalfKP weights")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    arguments = parser.parse_args()

    device = torch.device(arguments.device)
    checkpoint = torch.load(arguments.checkpoint, map_location=device, weights_only=False)
    model = HalfKPNet().to(device)
    model.load_state_dict(checkpoint["model"])
    export(model, arguments.out)
    relative = arguments.out.resolve().relative_to(ROOT).as_posix()
    inference = HalfKPNNUE.from_shipped_weights(relative)
    if not inference.enabled:
        raise SystemExit("exported model failed runtime validation")
    features, turns = test_rows(arguments.dataset, max(1, arguments.samples))
    metrics = parity(model, inference, features, turns, device)
    metrics.update(
        {
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "weight_bytes": arguments.out.stat().st_size,
        }
    )
    report = arguments.out.with_suffix(".parity.json")
    report.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
