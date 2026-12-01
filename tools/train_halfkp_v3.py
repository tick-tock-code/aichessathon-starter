"""Train HalfKP v3's scalar value and explicit three-class mate heads."""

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


class V3Net(nn.Module):
    """384-wide HalfKP transformer, shared 64-64 trunk, two output heads."""

    def __init__(self, transformer_size: int = 384, hidden_size: int = 64) -> None:
        super().__init__()
        self.transformer = nn.Embedding(
            HALFKP_FEATURES + 1, transformer_size, padding_idx=PADDING_FEATURE, sparse=True
        )
        self.transformer_bias = nn.Parameter(torch.zeros(transformer_size))
        self.hidden_one = nn.Linear(transformer_size * 2, hidden_size)
        self.hidden_two = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, 1)
        self.mate = nn.Linear(hidden_size, 3)
        nn.init.normal_(self.transformer.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            self.transformer.weight[PADDING_FEATURE].zero_()

    def forward(
        self, features: torch.Tensor, turn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.transformer(features.long()).sum(dim=2) + self.transformer_bias
        selector = turn.bool().unsqueeze(1)
        white, black = embedded[:, 0], embedded[:, 1]
        us = torch.where(selector, white, black)
        them = torch.where(selector, black, white)
        combined = torch.cat((torch.clamp(us, 0.0, 1.0), torch.clamp(them, 0.0, 1.0)), 1)
        hidden = torch.clamp(self.hidden_one(combined), 0.0, 1.0)
        hidden = torch.clamp(self.hidden_two(hidden), 0.0, 1.0)
        return self.value(hidden).squeeze(1), self.mate(hidden)


class Rows(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, path: Path, split: int) -> None:
        with np.load(path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.uint16)
            turns = np.asarray(data["turn"], dtype=np.uint8)
            target = np.asarray(data["target_cp"], dtype=np.float32)
            splits = np.asarray(data["split"], dtype=np.uint8)
            weights = np.asarray(data["weight"], dtype=np.float32)
            classes = np.asarray(data["mate_class"], dtype=np.int64)
            strata = np.asarray(data["stratum"]).astype(str)
        selected = splits == split
        self.features = torch.from_numpy(features[selected])
        self.turns = torch.from_numpy(turns[selected])
        self.targets = torch.from_numpy(target[selected])
        self.weights = torch.from_numpy(weights[selected])
        self.classes = torch.from_numpy(classes[selected])
        names = {
            name: i
            for i, name in enumerate(("ordinary", "endgame", "tactical", "forcing", "search_leaf"))
        }
        self.strata = torch.from_numpy(
            np.asarray([names.get(str(x), 0) for x in strata[selected]], dtype=np.int64)
        )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "features": self.features[index],
            "turn": self.turns[index],
            "target": self.targets[index],
            "weight": self.weights[index],
            "class": self.classes[index],
            "stratum": self.strata[index],
        }


def objective(
    value: torch.Tensor,
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    class_weights: torch.Tensor,
) -> torch.Tensor:
    target = torch.clamp(batch["target"], -2_000.0, 2_000.0) / VALUE_SCALE
    robust = functional.smooth_l1_loss(value, target, beta=0.5, reduction="none")
    sign = (target >= 0).float()
    sign_loss = functional.binary_cross_entropy_with_logits(value * 5.0, sign, reduction="none")
    # Class-0 (forced loss) has double cost: a false safe prediction is the dangerous failure.
    class_loss = functional.cross_entropy(
        logits, batch["class"], weight=class_weights, reduction="none"
    )
    forced_loss_penalty = torch.where(
        batch["class"] == 0,
        functional.softplus(logits[:, 1] - logits[:, 0]),
        torch.zeros_like(value),
    )
    weights = batch["weight"]
    return (
        (robust + 0.10 * sign_loss + 0.45 * class_loss + 0.35 * forced_loss_penalty) * weights
    ).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def metrics(model: V3Net, loader: DataLoader[object], device: torch.device) -> dict[str, object]:
    model.eval()
    errors: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    values: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    actual: list[np.ndarray] = []
    strata: list[np.ndarray] = []
    for raw in loader:
        batch = {key: value.to(device) for key, value in raw.items()}
        value, logits = model(batch["features"], batch["turn"])
        errors.append(torch.abs(value * VALUE_SCALE - batch["target"]).cpu().numpy())
        targets.append(batch["target"].cpu().numpy())
        values.append((value * VALUE_SCALE).cpu().numpy())
        predicted.append(torch.argmax(logits, dim=1).cpu().numpy())
        actual.append(batch["class"].cpu().numpy())
        strata.append(batch["stratum"].cpu().numpy())
    error = np.concatenate(errors)
    target = np.concatenate(targets)
    value_pred = np.concatenate(values)
    pred = np.concatenate(predicted)
    actual_arr = np.concatenate(actual)
    stratum_arr = np.concatenate(strata)
    confusion = np.zeros((3, 3), dtype=np.int64)
    for a, p in zip(actual_arr, pred, strict=True):
        confusion[int(a), int(p)] += 1
    tail = {
        str(limit): float(np.mean(error[np.abs(target) >= limit]))
        if np.any(np.abs(target) >= limit)
        else None
        for limit in (100, 200, 500)
    }
    recalls = [
        (float(confusion[i, i] / confusion[i].sum()) if confusion[i].sum() else None)
        for i in range(3)
    ]
    return {
        "rows": len(target),
        "mae_cp": float(np.mean(error)),
        "sign_accuracy": float(np.mean(value_sign(value_pred) == value_sign(target))),
        "tail_mae_cp": tail,
        "mate_confusion": confusion.tolist(),
        "mate_recall": recalls,
        "forced_loss_recall": recalls[0],
        "strata": {
            str(k): {
                "rows": int(np.sum(stratum_arr == k)),
                "mae_cp": float(np.mean(error[stratum_arr == k])),
            }
            for k in np.unique(stratum_arr)
        },
    }


def value_sign(x: np.ndarray) -> np.ndarray:
    return x >= 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=20260906)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    datasets = [Rows(args.dataset, split) for split in range(3)]
    loaders = [
        DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=i == 0,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        for i, dataset in enumerate(datasets)
    ]
    counts = torch.bincount(datasets[0].classes, minlength=3).float()
    # Inverse-frequency weighting is deliberate: mate labels are rare and a
    # majority-class head would otherwise report zero forced-loss recall.
    class_weights = (counts.sum() / counts.clamp_min(1.0)).to(device)
    class_weights = class_weights / class_weights.mean()
    model = V3Net().to(device)
    sparse = list(model.transformer.parameters())
    sparse_ids = {id(x) for x in sparse}
    dense = [x for x in model.parameters() if id(x) not in sparse_ids]
    sparse_opt = torch.optim.SparseAdam(sparse, lr=args.learning_rate)
    dense_opt = torch.optim.AdamW(dense, lr=args.learning_rate, weight_decay=1e-5)
    history: list[dict[str, object]] = []
    best_score = float("inf")
    best_epoch = 0
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for raw in loaders[0]:
            batch = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
            sparse_opt.zero_grad(set_to_none=True)
            dense_opt.zero_grad(set_to_none=True)
            value, logits = model(batch["features"], batch["turn"])
            loss = objective(value, logits, batch, class_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(dense, 5.0)
            dense_opt.step()
            sparse_opt.step()
            total += float(loss)
        validation = metrics(model, loaders[1], device)
        score = (
            float(validation["mae_cp"])
            + 0.25 * float(validation["tail_mae_cp"]["200"] or 0.0)
            + 100.0 * (1.0 - float(validation["forced_loss_recall"] or 0.0))
        )
        row = {
            "epoch": epoch + 1,
            "train_loss_mean": total / max(1, len(loaders[0])),
            "validation": validation,
            "selection_score": score,
        }
        history.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "history": history,
                "seed": args.seed,
            },
            args.checkpoint,
        )
        if score < best_score:
            best_score = score
            best_epoch = epoch + 1
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "history": history,
                    "seed": args.seed,
                },
                args.checkpoint.with_stem(args.checkpoint.stem + "-best"),
            )
    selected = torch.load(
        args.checkpoint.with_stem(args.checkpoint.stem + "-best"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(selected["model"])
    final_validation = metrics(model, loaders[1], device)
    final_test = metrics(model, loaders[2], device)
    args.checkpoint.with_suffix(".history.json").write_text(
        json.dumps(
            {
                "history": history,
                "best_epoch": best_epoch,
                "validation": final_validation,
                "test_once_after_selection": final_test,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
