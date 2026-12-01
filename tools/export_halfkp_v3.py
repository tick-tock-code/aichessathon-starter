"""Quantise/export HalfKP v3 and enforce scalar/logit parity gates."""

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
from engine_halfkp import HalfKPAccumulator  # noqa: E402
from engine_halfkp_v3 import HalfKPV3  # noqa: E402
from tools.train_halfkp_v3 import V3Net  # noqa: E402


def quantise(array: np.ndarray) -> tuple[np.ndarray, float]:
    maximum = float(np.max(np.abs(array))) if array.size else 0.0
    scale = 32767.0 if maximum == 0.0 else min(32767.0, 32767.0 / maximum)
    return np.clip(np.rint(array * scale), -32767, 32767).astype(np.int16), scale


def export(model: V3Net, destination: Path, safety_lambda: float) -> dict[str, object]:
    state = model.state_dict()
    feature = state["transformer.weight"].detach().cpu().numpy()[:-1]
    maximum_feature = max(
        float(np.max(np.abs(feature))),
        float(np.max(np.abs(state["transformer_bias"].detach().cpu().numpy()))),
    )
    feature_scale = min(16_384.0, 32_760.0 / max(maximum_feature, 1e-12))
    feature_q = np.clip(np.rint(feature * feature_scale), -32767, 32767).astype(np.int16)
    feature_bias = np.rint(
        state["transformer_bias"].detach().cpu().numpy() * feature_scale
    ).astype(np.int32)
    arrays: dict[str, np.ndarray] = {
        "feature_weights": feature_q,
        "feature_bias": feature_bias,
        "feature_scale": np.asarray(feature_scale, dtype=np.float32),
        "safety_lambda": np.asarray(safety_lambda, dtype=np.float32),
    }
    mapping = {
        "hidden_one_weight": "hidden_one.weight",
        "hidden_one_bias": "hidden_one.bias",
        "hidden_two_weight": "hidden_two.weight",
        "hidden_two_bias": "hidden_two.bias",
        "value_weight": "value.weight",
        "value_bias": "value.bias",
        "mate_weight": "mate.weight",
        "mate_bias": "mate.bias",
    }
    for output_name, state_name in mapping.items():
        quantised, scale = quantise(state[state_name].detach().cpu().numpy())
        arrays[output_name] = quantised
        arrays[f"{output_name}_scale"] = np.asarray(scale, dtype=np.float32)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    return {
        "feature_scale": feature_scale,
        "safety_lambda": safety_lambda,
        "bytes": destination.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--lambda", dest="safety_lambda", type=float, default=0.0)
    args = parser.parse_args()
    device = torch.device(args.device)
    model = V3Net().to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    info = export(model, args.out, args.safety_lambda)
    # Load parity through the same production reader and compare raw value/logits.
    output_path = args.out.resolve()
    loaded = HalfKPV3.from_shipped_weights(str(output_path.relative_to(ROOT)))
    if not loaded.enabled:
        raise SystemExit("export failed to load")
    # Quantisation parity compares the raw network outputs; safety calibration
    # is applied only after this gate and remains stored in the artifact.
    loaded.safety_lambda = 0.0
    with np.load(args.dataset, allow_pickle=False) as data:
        features = np.asarray(data["features"][: min(5000, len(data["features"]))], dtype=np.uint16)
        turns = np.asarray(data["turn"][: len(features)], dtype=np.uint8)
    scalar_errors: list[float] = []
    logit_errors: list[float] = []
    with torch.no_grad():
        for start in range(0, len(features), 512):
            f = torch.from_numpy(features[start : start + 512]).to(device)
            t = torch.from_numpy(turns[start : start + 512]).to(device)
            value, logits = model(f, t)
            for i in range(len(f)):
                # Per-perspective gather mirrors runtime exactly.
                acts = np.empty((2, loaded.transformer.bias.size), dtype=np.int32)
                for p in range(2):
                    idx = features[start + i, p]
                    idx = idx[idx != loaded.transformer.feature_weights.shape[0]]
                    acts[p] = loaded.transformer.bias
                    if len(idx):
                        acts[p] += loaded.transformer.feature_weights[idx].sum(
                            axis=0, dtype=np.int32
                        )
                pred, probs = loaded.evaluate_accumulator(
                    HalfKPAccumulator(acts), bool(turns[start + i])
                )
                scalar_errors.append(abs(float(value[i]) * 400.0 - pred))
                expected = torch.softmax(logits[i], dim=0).cpu().numpy()
                logit_errors.append(float(np.max(np.abs(expected - probs))))
    parity = {
        "scalar_median_cp": float(np.median(scalar_errors)),
        "scalar_p99_cp": float(np.percentile(scalar_errors, 99)),
        "mate_probability_median_abs": float(np.median(logit_errors)),
        "mate_probability_p99_abs": float(np.percentile(logit_errors, 99)),
        "rows": len(scalar_errors),
    }
    if (
        parity["scalar_median_cp"] > 1.0
        or parity["scalar_p99_cp"] > 3.0
        or parity["mate_probability_p99_abs"] > 0.03
    ):
        raise SystemExit(json.dumps({"parity": parity}))
    args.out.with_suffix(".parity.json").write_text(
        json.dumps({"export": info, "parity": parity}, indent=2), encoding="utf-8"
    )
    print(json.dumps({"export": info, "parity": parity}, sort_keys=True))


if __name__ == "__main__":
    main()
