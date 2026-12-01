"""Select the v3 safety coefficient from validation rows only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train_halfkp_v3 import Rows, V3Net  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    model = V3Net().to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    loader = DataLoader(Rows(args.dataset, 1), batch_size=4096, shuffle=False)
    values: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    classes: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            value, logits = model(batch["features"].to(device), batch["turn"].to(device))
            values.append((value * 400.0).cpu().numpy())
            probabilities.append(torch.softmax(logits, 1).cpu().numpy())
            targets.append(batch["target"].numpy())
            classes.append(batch["class"].numpy())
    raw = np.concatenate(values)
    probs = np.concatenate(probabilities)
    target = np.concatenate(targets)
    actual = np.concatenate(classes)
    grid: list[dict[str, object]] = []
    for coefficient in (0.0, 0.25, 0.5, 0.75, 1.0):
        adjusted = raw + coefficient * 800.0 * (probs[:, 2] - probs[:, 0])
        error = np.abs(adjusted - target)
        predicted_loss = probs[:, 0] >= 0.5
        forced_loss = actual == 0
        false_safe = int(np.sum(forced_loss & ~predicted_loss))
        recall = float(np.mean(predicted_loss[forced_loss])) if np.any(forced_loss) else 0.0
        grid.append({
            "lambda": coefficient,
            "mae_cp": float(np.mean(error)),
            "tail_200_mae_cp": float(np.mean(error[np.abs(target) >= 200])),
            "false_safe_forced_loss": false_safe,
            "forced_loss_recall_at_p05": recall,
        })
    chosen = min(
        grid,
        key=lambda row: (
            int(row["false_safe_forced_loss"]),
            float(row["tail_200_mae_cp"]),
            float(row["mae_cp"]),
        ),
    )
    result = {"grid": grid, "chosen": chosen, "source": "fresh validation split only"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
