"""Safety and incremental-state tests for the opt-in v3 evaluator."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import chess
import numpy as np

from engine_halfkp_v3 import HalfKPV3


class HalfKPV3Tests(unittest.TestCase):
    def test_special_moves_and_stack_restore(self) -> None:
        model = HalfKPV3.from_shipped_weights()
        self.assertTrue(model.enabled)
        cases = (
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
            (chess.Board().fen(), "e2e4"),
        )
        for fen, uci in cases:
            board = chess.Board(fen)
            move = chess.Move.from_uci(uci)
            self.assertIn(move, board.legal_moves)
            model.start(board)
            root = model.evaluate(board)
            model.push(board, move)
            board.push(move)
            incremental = model.evaluate(board)
            rebuilt = model.transformer.accumulator(board)  # type: ignore[union-attr]
            rebuilt_result = model.evaluate_accumulator(rebuilt, board.turn)
            self.assertEqual(incremental[0], rebuilt_result[0])
            self.assertTrue(np.allclose(incremental[1], rebuilt_result[1], atol=1e-6))
            model.pop()
            restored = model.evaluate(chess.Board(fen))
            self.assertEqual(root[0], restored[0])
            self.assertTrue(np.allclose(root[1], restored[1], atol=1e-6))

    def test_null_move_and_fork_independence(self) -> None:
        board = chess.Board()
        model = HalfKPV3.from_shipped_weights()
        model.start(board)
        fork = model.fork()
        move = chess.Move.null()
        model.push(board, move)
        board.push(move)
        reference = fork.evaluate(chess.Board())
        self.assertEqual(len(model._stack), 2)
        # Forks share immutable weights but deliberately start with an empty,
        # independent accumulator stack; evaluate() rebuilds without retaining it.
        self.assertEqual(len(fork._stack), 0)
        model.pop()
        board.pop()
        restored = model.evaluate(board)
        self.assertEqual(restored[0], reference[0])
        self.assertTrue(np.allclose(restored[1], reference[1], atol=1e-6))

    def test_export_parity_gate_recorded(self) -> None:
        path = Path("weights/halfkp_v3.parity.json")
        self.assertTrue(path.is_file())
        result = json.loads(path.read_text(encoding="utf-8"))
        parity = result["parity"]
        self.assertLessEqual(float(parity["scalar_median_cp"]), 1.0)
        self.assertLessEqual(float(parity["scalar_p99_cp"]), 3.0)
        self.assertLessEqual(float(parity["mate_probability_p99_abs"]), 0.03)


if __name__ == "__main__":
    unittest.main()
