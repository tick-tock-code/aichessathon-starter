from __future__ import annotations

import unittest

import chess

from engine_compact import CompactSearchEngine, evaluate_v2_compact
from engine_eval import evaluate_for_side_to_move_v2
from fast_search import (
    FastSearch,
    legal_moves,
    make_move,
    move_to_uci,
    perft,
    position_from_board,
    unmake_move,
)


class FastMoveGenerationTests(unittest.TestCase):
    def assert_move_parity(self, fen: str) -> None:
        board = chess.Board(fen)
        expected = {move.uci() for move in board.legal_moves}
        actual = {move_to_uci(move) for move in legal_moves(position_from_board(board))}
        self.assertEqual(actual, expected, fen)

    def test_start_position_perft(self) -> None:
        position = position_from_board(chess.Board())
        self.assertEqual(perft(position, 1), 20)
        self.assertEqual(perft(position, 2), 400)
        self.assertEqual(perft(position, 3), 8_902)

    def test_kiwipete_perft(self) -> None:
        position = position_from_board(
            chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        )
        self.assertEqual(perft(position, 1), 48)
        self.assertEqual(perft(position, 2), 2_039)

    def test_special_move_parity(self) -> None:
        for fen in (
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
            "8/8/8/8/8/2k5/2r5/2K5 w - - 0 1",
        ):
            self.assert_move_parity(fen)

    def test_make_unmake_preserves_special_positions(self) -> None:
        for fen in (
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
        ):
            position = position_from_board(chess.Board(fen))
            original = (
                position.board.copy(),
                position.side,
                position.castling,
                position.ep_square,
                position.halfmove_clock,
                position.white_king,
                position.black_king,
            )
            for move in legal_moves(position):
                undo = make_move(position, move)
                unmake_move(position, undo)
                self.assertEqual(position.board, original[0], move_to_uci(move))
                self.assertEqual(position.side, original[1])
                self.assertEqual(position.castling, original[2])
                self.assertEqual(position.ep_square, original[3])
                self.assertEqual(position.halfmove_clock, original[4])
                self.assertEqual(position.white_king, original[5])
                self.assertEqual(position.black_king, original[6])


class FastSearchTests(unittest.TestCase):
    def test_search_returns_legal_move(self) -> None:
        board = chess.Board()
        position = position_from_board(board)
        move = move_to_uci(FastSearch().choose_move(position, 1_000, move_time_ms=20, max_depth=4))
        self.assertIn(chess.Move.from_uci(move), board.legal_moves)

    def test_search_finds_mate_in_one(self) -> None:
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        position = position_from_board(board)
        move = chess.Move.from_uci(
            move_to_uci(FastSearch().choose_move(position, 1_000, move_time_ms=50, max_depth=3))
        )
        board.push(move)
        self.assertTrue(board.is_checkmate())

    def test_compact_evaluator_matches_production_v2(self) -> None:
        for fen in (
            chess.STARTING_FEN,
            "r1bq1rk1/ppp2ppp/2n5/2bpp3/4P3/2P1BN2/PPPQ1PPP/2N1R1K1 w - - 0 10",
            "8/2p5/3p4/3P1k2/2P5/5P2/6K1/8 w - - 0 1",
        ):
            board = chess.Board(fen)
            self.assertEqual(
                evaluate_v2_compact(position_from_board(board)),
                evaluate_for_side_to_move_v2(board),
            )

    def test_production_adapter_returns_legal_move(self) -> None:
        board = chess.Board()
        engine = CompactSearchEngine()
        move = engine.choose_move(board, 1_000, move_time_ms=20, max_depth=4)
        self.assertIn(move, board.legal_moves)
        self.assertGreaterEqual(engine.stats.completed_depth, 1)


if __name__ == "__main__":
    unittest.main()
