"""Build a v3-only diagnostic archive without touching submission.zip."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = (
    "agent.py", "engine_aux.py", "engine_compact.py", "engine_core.py", "engine_eval.py",
    "engine_experimental.py", "engine_halfkp.py", "engine_halfkp_v3.py", "engine_neural.py",
    "engine_time.py", "fast_search.py",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results/halfkp_v3/halfkp_v3_candidate.zip")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="halfkp_v3_diag_") as directory:
        staging = Path(directory)
        for name in RUNTIME:
            shutil.copy2(ROOT / name, staging / name)
        (staging / "weights").mkdir()
        shutil.copy2(ROOT / "weights/halfkp_v3.npz", staging / "weights/halfkp_v3.npz")
        with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in staging.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(staging).as_posix())
        extracted = staging / "extract"
        extracted.mkdir()
        with zipfile.ZipFile(args.out) as archive:
            archive.extractall(extracted)
        code = "import agent; import chess; print(agent.get_move(chess.Board().fen(), 250))"
        started = time.perf_counter()
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=extracted, env={**os.environ, "CHESSATHON_HALFKP_V3": "1", "CHESSATHON_HALFKP_V3_VARIANT": "raw"},
            capture_output=True, text=True, timeout=90, check=False,
        )
        import_ms = (time.perf_counter() - started) * 1000.0
        if result.returncode != 0:
            raise SystemExit(result.stderr or result.stdout)
        print({"archive": str(args.out), "compressed_bytes": args.out.stat().st_size,
               "uncompressed_bytes": sum(info.file_size for info in zipfile.ZipFile(args.out).infolist()),
               "import_get_move_ms": round(import_ms, 2), "move": result.stdout.strip()})


if __name__ == "__main__":
    main()
