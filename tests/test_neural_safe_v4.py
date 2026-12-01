"""Correctness gates for opt-in bounded residual v4 inference."""

from __future__ import annotations

import unittest

import chess

from engine_eval import evaluate_for_side_to_move_v2
from engine_neural_safe_v4 import BoundedResidualHalfKP

MODEL_PATH = "weights/halfkp_safe_v4.npz"


class SafeV4Tests(unittest.TestCase):
    def make_model(self, bound: int = 50) -> BoundedResidualHalfKP:
        model = BoundedResidualHalfKP.from_shipped_weights(MODEL_PATH, bound_cp=bound)
        self.assertTrue(model.enabled)
        return model

    def test_bound_and_quantised_stateless_parity(self) -> None:
        model = self.make_model(25)
        for fen in (
            chess.STARTING_FEN,
            "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
        ):
            board = chess.Board(fen)
            value = model.hybrid_for_board(board)
            base = evaluate_for_side_to_move_v2(board)
            self.assertLessEqual(abs(value - base), 25)
            rebuilt = model.fork()
            rebuilt.start(board)
            self.assertEqual(value, rebuilt(board))

    def test_incremental_matches_rebuild_through_special_moves(self) -> None:
        model = self.make_model(50)
        cases = (
            chess.STARTING_FEN,
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
        )
        for fen in cases:
            board = chess.Board(fen)
            model.start(board)
            for ply in range(12):
                legal = list(board.legal_moves)
                if not legal:
                    break
                move = legal[(ply * 7 + 3) % len(legal)]
                model.push(board, move)
                board.push(move)
                self.assertEqual(model(board), model.hybrid_for_board(board))
            while len(model._stack) > 1:
                model.pop()
                board.pop()
            self.assertEqual(model.hybrid_for_board(board), model(board))

    def test_null_move_and_fork_do_not_share_stack(self) -> None:
        model = self.make_model(100)
        board = chess.Board()
        model.start(board)
        model.push(board, chess.Move.null())
        board.push(chess.Move.null())
        self.assertEqual(model(board), model.hybrid_for_board(board))
        model.pop()
        board.pop()
        fork = model.fork()
        fork.start(board)
        move = chess.Move.from_uci("e2e4")
        model.push(board, move)
        board.push(move)
        self.assertNotEqual(len(model._stack), len(fork._stack))
        self.assertEqual(fork.hybrid_for_board(chess.Board()), fork(chess.Board()))

    def test_root_order_negates_child_perspective(self) -> None:
        model = self.make_model(50)
        board = chess.Board()
        moves = list(board.legal_moves)[:4]
        scores = model.rank_root_moves(board, moves)
        for move in moves:
            child = board.copy(stack=False)
            child.push(move)
            self.assertEqual(scores[move], -float(model.hybrid_for_board(child)))


if __name__ == "__main__":
    unittest.main()
