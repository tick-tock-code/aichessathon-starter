"""Fine-tune HalfKP from v1 with weighted tactical and mate-aware supervision."""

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
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train_halfkp import HalfKPNet  # noqa: E402

VALUE_SCALE = 400.0


class Rows(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self, path: Path, *, split: int, fresh: bool, fixed_mate_target: bool = False
    ) -> None:
        with np.load(path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.uint16)
            turns = np.asarray(data["turn"], dtype=np.uint8)
            targets = np.asarray(data["target_cp"], dtype=np.float32)
            splits = np.asarray(data["split"], dtype=np.uint8)
            selected = splits == split
            self.features = torch.from_numpy(features[selected])
            self.turns = torch.from_numpy(turns[selected])
            self.targets = torch.from_numpy(targets[selected])
            self.fresh = fresh
            if fresh:
                self.weights = torch.from_numpy(
                    np.asarray(data["weight"], dtype=np.float32)[selected]
                )
                self.mates = torch.from_numpy(np.asarray(data["mate"], dtype=np.float32)[selected])
                if fixed_mate_target:
                    self.targets = torch.where(
                        self.mates > 0, torch.sign(self.targets) * 2_000.0, self.targets
                    )
                names = np.asarray(data["stratum"]).astype(str)[selected]
                labels = {
                    name: i
                    for i, name in enumerate(
                        ("ordinary", "endgame", "tactical", "forcing", "search_leaf")
                    )
                }
                self.strata = torch.from_numpy(
                    np.asarray([labels.get(str(x), 0) for x in names], dtype=np.int64)
                )
            else:
                self.weights = torch.full((len(self.targets),), 0.20, dtype=torch.float32)
                self.mates = torch.zeros(len(self.targets), dtype=torch.float32)
                self.strata = torch.zeros(len(self.targets), dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "features": self.features[index],
            "turn": self.turns[index],
            "target": self.targets[index],
            "weight": self.weights[index],
            "mate": self.mates[index],
            "stratum": self.strata[index],
        }


def datasets(
    old: Path, fresh: Path, fixed_mate_target: bool = False
) -> tuple[Dataset[dict[str, torch.Tensor]], ...]:
    old_paths = sorted(old.glob("*.npz")) if old.is_dir() else [old]
    old_sets = [
        ConcatDataset([Rows(path, split=i, fresh=False) for path in old_paths]) for i in range(3)
    ]
    fresh_sets = [
        Rows(fresh, split=i, fresh=True, fixed_mate_target=fixed_mate_target) for i in range(3)
    ]
    return tuple(ConcatDataset((old_sets[i], fresh_sets[i])) for i in range(3))  # type: ignore[return-value]


def loss(
    pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, mate: torch.Tensor
) -> torch.Tensor:
    scaled = torch.clamp(target, -2_000.0, 2_000.0) / VALUE_SCALE
    robust = functional.smooth_l1_loss(pred, scaled, beta=0.5, reduction="none")
    sign = (scaled >= 0).float()
    wdl = functional.binary_cross_entropy_with_logits(pred * 5.0, sign, reduction="none")
    # A bounded margin explicitly separates forced mates from merely large wins;
    # no move or position identity enters this objective.
    mate_margin = functional.relu(1.6 - torch.abs(pred)) * mate
    return ((robust + 0.10 * wdl + 0.35 * mate_margin) * weights).sum() / weights.sum().clamp_min(
        1.0
    )


@torch.no_grad()
def metrics(
    model: nn.Module, loader: DataLoader[dict[str, torch.Tensor]], device: torch.device
) -> dict[str, object]:
    model.eval()
    sums: dict[int, list[float]] = {}
    total = [0.0, 0.0, 0.0]
    for batch in loader:
        pred = model(batch["features"].to(device), batch["turn"].to(device)) * VALUE_SCALE
        target = batch["target"].to(device)
        error = torch.abs(pred - target)
        correct = ((pred >= 0) == (target >= 0)).float()
        count = len(target)
        total[0] += float(error.sum())
        total[1] += float(correct.sum())
        total[2] += count
        for key in torch.unique(batch["stratum"]).tolist():
            mask = batch["stratum"] == key
            bucket = sums.setdefault(int(key), [0.0, 0.0, 0.0])
            bucket[0] += float(error.cpu()[mask].sum())
            bucket[1] += float(correct.cpu()[mask].sum())
            bucket[2] += float(mask.sum())
    return {
        "rows": int(total[2]),
        "mae_cp": total[0] / max(1, total[2]),
        "sign_accuracy": total[1] / max(1, total[2]),
        "strata": {
            str(k): {
                "rows": int(v[2]),
                "mae_cp": v[0] / max(1, v[2]),
                "sign_accuracy": v[1] / max(1, v[2]),
            }
            for k, v in sums.items()
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--fresh", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--fixed-mate-target", action="store_true")
    p.add_argument("--seed", type=int, default=20260906)
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    train, validation, test = datasets(a.old, a.fresh, a.fixed_mate_target)
    loaders = [
        DataLoader(
            x,
            batch_size=a.batch_size,
            shuffle=i == 0,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        for i, x in enumerate((train, validation, test))
    ]
    model = HalfKPNet().to(device)
    state = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    sparse = list(model.transformer.parameters())
    sparse_ids = {id(x) for x in sparse}
    dense = [x for x in model.parameters() if id(x) not in sparse_ids]
    sparse_opt = torch.optim.SparseAdam(sparse, lr=a.learning_rate)
    dense_opt = torch.optim.AdamW(dense, lr=a.learning_rate, weight_decay=1e-5)
    dense_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        dense_opt, T_max=a.epochs, eta_min=a.learning_rate * 0.1
    )
    sparse_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        sparse_opt, T_max=a.epochs, eta_min=a.learning_rate * 0.1
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, object]] = []
    print(
        f"device={device} train={len(train):,} validation={len(validation):,} test={len(test):,}",
        flush=True,
    )
    for epoch in range(a.epochs):
        model.train()
        running = 0.0
        for batch in loaders[0]:
            features = batch["features"].to(device, non_blocking=True)
            turns = batch["turn"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            weights = batch["weight"].to(device, non_blocking=True)
            mate = batch["mate"].to(device, non_blocking=True)
            dense_opt.zero_grad(set_to_none=True)
            sparse_opt.zero_grad(set_to_none=True)
            current = loss(model(features, turns), target, weights, mate)
            current.backward()
            nn.utils.clip_grad_norm_(dense, 5.0)
            dense_opt.step()
            sparse_opt.step()
            running += float(current)
        dense_sched.step()
        sparse_sched.step()
        row = {
            "epoch": epoch + 1,
            "train_loss_mean": running / max(1, len(loaders[0])),
            "validation": metrics(model, loaders[1], device),
            "test": metrics(model, loaders[2], device),
        }
        history.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        torch.save(
            {"model": model.state_dict(), "epoch": epoch + 1, "history": history, "seed": a.seed},
            a.out,
        )
        if len(history) == 1 or float(row["validation"]["mae_cp"]) < min(
            float(x["validation"]["mae_cp"]) for x in history[:-1]
        ):
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "history": history,
                    "seed": a.seed,
                },
                a.out.with_stem(a.out.stem + "-best"),
            )
    a.out.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
