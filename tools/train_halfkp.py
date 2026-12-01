"""Train the team-owned HalfKP value network; development only.

Input datasets are NPZ shards with:

* ``features``: uint16 ``[N, 2, 30]`` HalfKP indices;
* ``turn``: uint8 ``[N]`` where one means White to move;
* ``target_cp``: float32/int16 Stockfish scores from the side to move;
* ``split``: uint8 ``[N]`` (0 train, 1 validation, 2 test); and
* optional ``result``: int8 ``[N]`` (-1 loss, 0 draw, 1 win) from side to move.

The script saves a resumable checkpoint after every epoch.  It does not export
submission weights until a separate quantisation-parity gate has passed.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_halfkp import HALFKP_FEATURES, MAX_ACTIVE_FEATURES, PADDING_FEATURE  # noqa: E402

VALUE_SCALE = 400.0


class HalfKPNet(nn.Module):
    """HalfKP-256x2-32-32-1 network designed for integer CPU inference."""

    def __init__(self, transformer_size: int = 256, hidden_size: int = 32) -> None:
        super().__init__()
        self.transformer = nn.Embedding(
            HALFKP_FEATURES + 1,
            transformer_size,
            padding_idx=PADDING_FEATURE,
            sparse=True,
        )
        self.transformer_bias = nn.Parameter(torch.zeros(transformer_size))
        self.hidden_one = nn.Linear(transformer_size * 2, hidden_size)
        self.hidden_two = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.transformer.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            self.transformer.weight[PADDING_FEATURE].zero_()

    def forward(self, features: torch.Tensor, white_to_move: torch.Tensor) -> torch.Tensor:
        embedded = self.transformer(features.long()).sum(dim=2) + self.transformer_bias
        white = embedded[:, 0]
        black = embedded[:, 1]
        selector = white_to_move.bool().unsqueeze(1)
        us = torch.where(selector, white, black)
        them = torch.where(selector, black, white)
        combined = torch.cat((torch.clamp(us, 0.0, 1.0), torch.clamp(them, 0.0, 1.0)), 1)
        hidden = torch.clamp(self.hidden_one(combined), 0.0, 1.0)
        hidden = torch.clamp(self.hidden_two(hidden), 0.0, 1.0)
        return self.output(hidden).squeeze(1)


class HalfKPShard(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """One labelled shard, filtered to one game-level split."""

    def __init__(self, path: Path, split: int) -> None:
        with np.load(path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.uint16)
            turn = np.asarray(data["turn"], dtype=np.uint8)
            target = np.asarray(data["target_cp"], dtype=np.float32)
            splits = np.asarray(data["split"], dtype=np.uint8)
            result = np.asarray(
                data["result"] if "result" in data else np.full(len(target), 2),
                dtype=np.int8,
            )
        if features.ndim != 3 or features.shape[1:] != (2, MAX_ACTIVE_FEATURES):
            raise ValueError(f"{path} has incompatible HalfKP features")
        if not (len(features) == len(turn) == len(target) == len(splits) == len(result)):
            raise ValueError(f"{path} arrays have different row counts")
        selected = splits == split
        self.features = torch.from_numpy(features[selected])
        self.turn = torch.from_numpy(turn[selected])
        self.target = torch.from_numpy(target[selected])
        self.result = torch.from_numpy(result[selected])

    def __len__(self) -> int:
        return len(self.target)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.features[index],
            self.turn[index],
            self.target[index],
            self.result[index],
        )


@dataclass(frozen=True, slots=True)
class Metrics:
    loss: float
    mae_cp: float
    sign_accuracy: float


def loaders(
    paths: list[Path], batch_size: int, workers: int
) -> tuple[DataLoader[object], DataLoader[object], DataLoader[object]]:
    expanded_paths = sorted(
        shard
        for path in paths
        for shard in (path.glob("*.npz") if path.is_dir() else (path,))
    )
    if not expanded_paths:
        raise ValueError("no NPZ dataset shards found")
    sets = [
        ConcatDataset([HalfKPShard(path, split) for path in expanded_paths])
        for split in range(3)
    ]
    if not all(len(dataset) for dataset in sets):
        raise ValueError("datasets must contain non-empty train, validation, and test splits")
    common = {"batch_size": batch_size, "num_workers": workers, "pin_memory": True}
    return (
        DataLoader(sets[0], shuffle=True, **common),
        DataLoader(sets[1], shuffle=False, **common),
        DataLoader(sets[2], shuffle=False, **common),
    )


def batch_loss(
    prediction: torch.Tensor, target: torch.Tensor, result: torch.Tensor
) -> torch.Tensor:
    bounded_target = torch.clamp(target, -2_000.0, 2_000.0) / VALUE_SCALE
    value_loss = functional.smooth_l1_loss(prediction, bounded_target, beta=0.25)
    known = result != 2
    if not bool(known.any()):
        return value_loss
    result_probability = (result[known].float() + 1.0) * 0.5
    wdl_loss = functional.binary_cross_entropy_with_logits(
        prediction[known] * (VALUE_SCALE / 250.0), result_probability
    )
    return value_loss + 0.25 * wdl_loss


@torch.no_grad()
def evaluate(
    model: HalfKPNet, loader: DataLoader[object], device: torch.device
) -> Metrics:
    model.eval()
    total_loss = 0.0
    total_absolute = 0.0
    correct_sign = 0
    rows = 0
    for raw_batch in loader:
        features, turn, target, result = raw_batch
        features = features.to(device, non_blocking=True)
        turn = turn.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        result = result.to(device, non_blocking=True)
        prediction = model(features, turn)
        prediction_cp = prediction * VALUE_SCALE
        batch_rows = len(target)
        total_loss += float(batch_loss(prediction, target, result)) * batch_rows
        total_absolute += float(torch.abs(prediction_cp - target).sum())
        correct_sign += int(((prediction_cp >= 0) == (target >= 0)).sum())
        rows += batch_rows
    return Metrics(total_loss / rows, total_absolute / rows, correct_sign / rows)


def save_checkpoint(
    path: Path,
    model: HalfKPNet,
    dense_optimiser: torch.optim.Optimizer,
    sparse_optimiser: torch.optim.Optimizer,
    dense_scheduler: torch.optim.lr_scheduler.LRScheduler,
    sparse_scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_validation: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "dense_optimiser": dense_optimiser.state_dict(),
            "sparse_optimiser": sparse_optimiser.state_dict(),
            "dense_scheduler": dense_scheduler.state_dict(),
            "sparse_scheduler": sparse_scheduler.state_dict(),
            "epoch": epoch,
            "best_validation": best_validation,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a genuine HalfKP NNUE")
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2_048)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()

    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but this PyTorch build has no CUDA support")
    use_cuda = arguments.device == "cuda" or (
        arguments.device == "auto" and torch.cuda.is_available()
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    train_loader, validation_loader, test_loader = loaders(
        arguments.dataset, arguments.batch_size, arguments.workers
    )
    model = HalfKPNet().to(device)
    sparse_parameters = list(model.transformer.parameters())
    sparse_ids = {id(parameter) for parameter in sparse_parameters}
    dense_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in sparse_ids
    ]
    sparse_optimiser = torch.optim.SparseAdam(
        sparse_parameters, lr=arguments.learning_rate
    )
    dense_optimiser = torch.optim.AdamW(
        dense_parameters, lr=arguments.learning_rate, weight_decay=1e-5
    )
    dense_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        dense_optimiser,
        T_max=max(1, arguments.epochs),
        eta_min=arguments.learning_rate * 0.05,
    )
    sparse_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        sparse_optimiser,
        T_max=max(1, arguments.epochs),
        eta_min=arguments.learning_rate * 0.05,
    )
    start_epoch = 0
    best_validation = float("inf")
    if arguments.resume and arguments.checkpoint.is_file():
        state = torch.load(arguments.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        dense_optimiser.load_state_dict(state["dense_optimiser"])
        sparse_optimiser.load_state_dict(state["sparse_optimiser"])
        if "dense_scheduler" in state:
            dense_scheduler.load_state_dict(state["dense_scheduler"])
        if "sparse_scheduler" in state:
            sparse_scheduler.load_state_dict(state["sparse_scheduler"])
        start_epoch = int(state["epoch"])
        best_validation = float(state["best_validation"])

    print(
        f"device={device} train={len(train_loader.dataset):,} "
        f"validation={len(validation_loader.dataset):,} test={len(test_loader.dataset):,}"
    )
    for epoch in range(start_epoch, arguments.epochs):
        epoch_start = perf_counter()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        model.train()
        for raw_batch in train_loader:
            features, turn, target, result = raw_batch
            features = features.to(device, non_blocking=True)
            turn = turn.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            result = result.to(device, non_blocking=True)
            dense_optimiser.zero_grad(set_to_none=True)
            sparse_optimiser.zero_grad(set_to_none=True)
            loss = batch_loss(model(features, turn), target, result)
            loss.backward()
            nn.utils.clip_grad_norm_(dense_parameters, 5.0)
            dense_optimiser.step()
            sparse_optimiser.step()
        validation = evaluate(model, validation_loader, device)
        improved = validation.loss < best_validation
        best_validation = min(best_validation, validation.loss)
        dense_scheduler.step()
        sparse_scheduler.step()
        save_checkpoint(
            arguments.checkpoint,
            model,
            dense_optimiser,
            sparse_optimiser,
            dense_scheduler,
            sparse_scheduler,
            epoch + 1,
            best_validation,
        )
        if improved:
            save_checkpoint(
                arguments.checkpoint.with_stem(arguments.checkpoint.stem + "-best"),
                model,
                dense_optimiser,
                sparse_optimiser,
                dense_scheduler,
                sparse_scheduler,
                epoch + 1,
                best_validation,
            )
        print(
            f"epoch {epoch + 1}/{arguments.epochs}: valid_loss={validation.loss:.3f} "
            f"mae={validation.mae_cp:.1f}cp sign={validation.sign_accuracy:.1%} "
            f"seconds={perf_counter() - epoch_start:.1f}"
            + (
                f" peak_gpu_mb={torch.cuda.max_memory_allocated() / 1_000_000:.0f}"
                if use_cuda
                else ""
            )
        )
    test = evaluate(model, test_loader, device)
    print(
        f"test: loss={test.loss:.3f} mae={test.mae_cp:.1f}cp "
        f"sign={test.sign_accuracy:.1%}"
    )


if __name__ == "__main__":
    main()
