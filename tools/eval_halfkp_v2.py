"""Report stratified fresh-test metrics for v2 checkpoints."""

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

from tools.train_halfkp_v2 import HalfKPNet, Rows  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with np.load(a.data, allow_pickle=False) as data:
        mask = np.asarray(data["split"]) == 2
        target = np.asarray(data["target_cp"])[mask]
        mate = np.asarray(data["mate"])[mask]
    ds = Rows(a.data, split=2, fresh=True)
    loader = DataLoader(ds, batch_size=4096)
    report: dict[str, object] = {
        "rows": len(target),
        "target_tail_100": int(sum(abs(target) >= 100)),
        "target_tail_200": int(sum(abs(target) >= 200)),
        "mate_rows": int(sum(mate)),
        "checkpoints": {},
    }
    for path in a.checkpoints:
        model = HalfKPNet().cuda()
        state = torch.load(path, map_location="cuda", weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        predictions: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                predictions.append(
                    (model(batch["features"].cuda(), batch["turn"].cuda()) * 400.0).cpu().numpy()
                )
        prediction = np.concatenate(predictions)
        error = abs(prediction - target)
        report["checkpoints"][path.stem] = {
            "mae_cp": float(error.mean()),
            "sign_accuracy": float(((prediction >= 0) == (target >= 0)).mean()),
            "error_ge_100": int(sum(error >= 100)),
            "error_ge_200": int(sum(error >= 200)),
            "mate_mae_cp": float(error[mate > 0].mean()),
            "mate_sign_accuracy": float(
                ((prediction[mate > 0] >= 0) == (target[mate > 0] >= 0)).mean()
            ),
        }
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
