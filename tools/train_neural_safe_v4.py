"""Train/export the compact HalfKP-128 bounded residual model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from engine_halfkp import HALFKP_FEATURES, PADDING_FEATURE  # noqa: E402

VALUE_SCALE = 400.0
FEATURE_DIM = 128
HIDDEN_DIM = 32


class ResidualNet(nn.Module):
    """Small HalfKP trunk predicting residual cp / VALUE_SCALE."""

    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Embedding(
            HALFKP_FEATURES + 1, FEATURE_DIM, padding_idx=PADDING_FEATURE, sparse=True
        )
        self.transformer_bias = nn.Parameter(torch.zeros(FEATURE_DIM))
        self.hidden_one = nn.Linear(FEATURE_DIM * 2, HIDDEN_DIM)
        self.hidden_two = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.residual = nn.Linear(HIDDEN_DIM, 1)
        nn.init.normal_(self.transformer.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            self.transformer.weight[PADDING_FEATURE].zero_()

    def forward(self, features: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
        embedded = self.transformer(features.long()).sum(dim=2) + self.transformer_bias
        selector = turn.bool().unsqueeze(1)
        white, black = embedded[:, 0], embedded[:, 1]
        us, them = torch.where(selector, white, black), torch.where(selector, black, white)
        combined = torch.cat((torch.clamp(us, 0.0, 1.0), torch.clamp(them, 0.0, 1.0)), 1)
        hidden = torch.clamp(self.hidden_one(combined), 0.0, 1.0)
        hidden = torch.clamp(self.hidden_two(hidden), 0.0, 1.0)
        return self.residual(hidden).squeeze(1)


class Rows(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, path: Path, split: int) -> None:
        with np.load(path, allow_pickle=False) as data:
            splits = np.asarray(data["split"], dtype=np.uint8)
            selected = splits == split
            self.features = torch.from_numpy(
                np.asarray(data["features"], dtype=np.uint16)[selected]
            )
            self.turn = torch.from_numpy(np.asarray(data["turn"], dtype=np.uint8)[selected])
            self.residual = torch.from_numpy(
                np.asarray(data["residual_cp"], dtype=np.float32)[selected]
            )
            self.base = torch.from_numpy(
                np.asarray(data["handcrafted_cp"], dtype=np.float32)[selected]
            )
            self.target = torch.from_numpy(
                np.asarray(data["target_cp"], dtype=np.float32)[selected]
            )
            self.weight = torch.from_numpy(np.asarray(data["weight"], dtype=np.float32)[selected])
            self.stratum = np.asarray(data["stratum"]).astype(str)[selected]

    def __len__(self) -> int:
        return len(self.residual)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "features": self.features[index],
            "turn": self.turn[index],
            "residual": self.residual[index],
            "base": self.base[index],
            "target": self.target[index],
            "weight": self.weight[index],
        }


def evaluate(
    model: ResidualNet, loader: DataLoader[object], device: torch.device, batch_size: int
) -> dict[str, object]:
    model.eval()
    pred: list[np.ndarray] = []
    base: list[np.ndarray] = []
    target: list[np.ndarray] = []
    residual: list[np.ndarray] = []
    with torch.no_grad():
        for raw in loader:
            batch = {key: value.to(device) for key, value in raw.items()}
            residual_pred = model(batch["features"], batch["turn"]) * VALUE_SCALE
            pred.append((batch["base"] + residual_pred).cpu().numpy())
            base.append(batch["base"].cpu().numpy())
            target.append(batch["target"].cpu().numpy())
            residual.append((batch["residual"] - residual_pred).abs().cpu().numpy())
    predicted = np.concatenate(pred)
    base_arr = np.concatenate(base)
    target_arr = np.concatenate(target)
    residual_error = np.concatenate(residual)
    out: dict[str, object] = {
        "rows": int(target_arr.size),
        "base_mae_cp": float(np.abs(base_arr - target_arr).mean()),
        "neural_mae_cp": float(np.abs(predicted - target_arr).mean()),
        "base_sign_accuracy": float(np.mean((base_arr >= 0) == (target_arr >= 0))),
        "neural_sign_accuracy": float(np.mean((predicted >= 0) == (target_arr >= 0))),
        "residual_mae_cp": float(residual_error.mean()),
        "tail_base_mae_cp": {},
        "tail_neural_mae_cp": {},
    }
    base_tail = out["tail_base_mae_cp"]
    neural_tail = out["tail_neural_mae_cp"]
    assert isinstance(base_tail, dict) and isinstance(neural_tail, dict)
    for limit in (100, 200, 500):
        mask = np.abs(target_arr - base_arr) >= limit
        base_tail[str(limit)] = (
            float(np.abs(base_arr[mask] - target_arr[mask]).mean()) if mask.any() else None
        )
        neural_tail[str(limit)] = (
            float(np.abs(predicted[mask] - target_arr[mask]).mean()) if mask.any() else None
        )
    for bound in (25, 50, 100):
        hybrid = base_arr + np.clip(predicted - base_arr, -bound, bound)
        errors = np.abs(hybrid - target_arr)
        key = f"hybrid_{bound}"
        out[key] = {
            "mae_cp": float(errors.mean()),
            "sign_accuracy": float(np.mean((hybrid >= 0) == (target_arr >= 0))),
            "tail_mae_cp": {
                str(limit): float(errors[np.abs(target_arr - base_arr) >= limit].mean())
                if np.any(np.abs(target_arr - base_arr) >= limit)
                else None
                for limit in (100, 200, 500)
            },
            "saturation_rate": float(np.mean(np.abs(predicted - base_arr) >= bound)),
            "errors_ge_100": int(np.sum(errors >= 100)),
            "errors_ge_200": int(np.sum(errors >= 200)),
            "errors_ge_500": int(np.sum(errors >= 500)),
            "worst_error_cp": float(errors.max()) if errors.size else 0.0,
        }
    return out


def _quantise(array: np.ndarray, bits: int = 15) -> tuple[np.ndarray, float]:
    maximum = float(np.max(np.abs(array)))
    scale = (2**bits - 1) / max(maximum, 1e-9)
    return np.clip(np.rint(array * scale), -32768, 32767).astype(np.int16), scale


def export(model: ResidualNet, out: Path) -> dict[str, float]:
    state = {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}
    feature_weight, feature_scale = _quantise(state["transformer.weight"][:-1])
    feature_bias = np.clip(
        np.rint(state["transformer_bias"] * feature_scale), -(2**31), 2**31 - 1
    ).astype(np.int32)
    h1, h1_scale = _quantise(state["hidden_one.weight"])
    h1b, h1b_scale = _quantise(state["hidden_one.bias"])
    h2, h2_scale = _quantise(state["hidden_two.weight"])
    h2b, h2b_scale = _quantise(state["hidden_two.bias"])
    outw, outw_scale = _quantise(state["residual.weight"].reshape(-1))
    outb, outb_scale = _quantise(state["residual.bias"])
    # The embedding and bias use a shared activation scale.  The large
    # transformer table stays int16 while runtime accumulators stay int32.
    common = feature_scale
    np.savez_compressed(
        out,
        feature_weights=feature_weight,
        feature_bias=feature_bias.astype(np.int32),
        feature_scale=np.asarray(common, dtype=np.float32),
        hidden_one_weight=h1,
        hidden_one_weight_scale=np.asarray(h1_scale, dtype=np.float32),
        hidden_one_bias=h1b,
        hidden_one_bias_scale=np.asarray(h1b_scale, dtype=np.float32),
        hidden_two_weight=h2,
        hidden_two_weight_scale=np.asarray(h2_scale, dtype=np.float32),
        hidden_two_bias=h2b,
        hidden_two_bias_scale=np.asarray(h2b_scale, dtype=np.float32),
        output_weight=outw,
        output_weight_scale=np.asarray(outw_scale, dtype=np.float32),
        output_bias=outb,
        output_bias_scale=np.asarray(outb_scale, dtype=np.float32),
        residual_scale=np.asarray(VALUE_SCALE, dtype=np.float32),
        architecture=np.asarray("HalfKP-128-32-32-residual"),
    )
    return {
        "feature_scale": common,
        "hidden_one_weight_scale": h1_scale,
        "hidden_one_bias_scale": h1b_scale,
        "hidden_two_weight_scale": h2_scale,
        "hidden_two_bias_scale": h2b_scale,
        "output_weight_scale": outw_scale,
        "output_bias_scale": outb_scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=20260907)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    datasets = [Rows(args.dataset, split) for split in range(3)]
    loaders = [
        DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=i == 0,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        for i, ds in enumerate(datasets)
    ]
    model = ResidualNet().to(device)
    sparse = list(model.transformer.parameters())
    dense_ids = {id(x) for x in sparse}
    dense = [x for x in model.parameters() if id(x) not in dense_ids]
    sparse_opt = torch.optim.SparseAdam(sparse, lr=args.learning_rate)
    dense_opt = torch.optim.AdamW(dense, lr=args.learning_rate)
    history: list[dict[str, object]] = []
    best_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for raw in loaders[0]:
            batch = {key: value.to(device) for key, value in raw.items()}
            sparse_opt.zero_grad(set_to_none=True)
            dense_opt.zero_grad(set_to_none=True)
            prediction = model(batch["features"], batch["turn"])
            target = torch.clamp(batch["residual"], -1_500.0, 1_500.0) / VALUE_SCALE
            robust = functional.smooth_l1_loss(prediction, target, beta=0.5, reduction="none")
            tail_weight = 1.0 + 0.75 * (batch["residual"].abs() >= 500).float()
            loss = (robust * batch["weight"] * tail_weight).sum() / batch["weight"].sum().clamp_min(
                1.0
            )
            loss.backward()
            sparse_opt.step()
            dense_opt.step()
            total += float(loss.item())
        metrics = evaluate(model, loaders[1], device, args.batch_size)
        hybrid50 = metrics["hybrid_50"]
        assert isinstance(hybrid50, dict)
        objective = float(hybrid50["mae_cp"]) + 0.75 * float(hybrid50["tail_mae_cp"]["500"] or 0.0)
        record = {
            "epoch": epoch,
            "train_loss": total / max(1, len(loaders[0])),
            "validation": metrics,
            "selection_objective": objective,
        }
        history.append(record)
        if objective < best_score:
            best_score = objective
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("no checkpoint selected")
    model.load_state_dict(best_state)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.checkpoint)
    export_info = export(model, args.export)
    validation = evaluate(model, loaders[1], device, args.batch_size)
    test = evaluate(model, loaders[2], device, args.batch_size)
    args.checkpoint.with_suffix(".history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    args.checkpoint.with_suffix(".validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    args.checkpoint.with_suffix(".test.json").write_text(
        json.dumps(test, indent=2), encoding="utf-8"
    )
    args.export.with_suffix(".export.json").write_text(
        json.dumps(export_info, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {"best_objective": best_score, "validation": validation, "test": test}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
