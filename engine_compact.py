"""Adapter from the production agent interface to the compact integer search."""

from __future__ import annotations

import os
from time import perf_counter

import chess
import numpy as np

from engine_core import INF, SearchStats
from engine_eval import BISHOP, PAWN, _packed_score, _strategic_score
from engine_time import TimeManager
from fast_search import FastSearch, Position, move_to_uci, position_from_board


def _simple_position_terms(position: Position) -> int:
    """Exact compact-state equivalent of ``engine_eval._simple_board_terms``."""
    pieces = position.board
    score = 28 if sum(piece == BISHOP for piece in pieces) >= 2 else 0
    score -= 28 if sum(piece == -BISHOP for piece in pieces) >= 2 else 0
    white_pawns = [square for square, piece in enumerate(pieces) if piece == PAWN]
    black_pawns = [square for square, piece in enumerate(pieces) if piece == -PAWN]
    for white, sign, own_pawns, enemy_pawns in (
        (True, 1, white_pawns, black_pawns),
        (False, -1, black_pawns, white_pawns),
    ):
        for square in own_pawns:
            file_index = square & 7
            rank_index = square >> 3
            enemy_ahead = any(
                (
                    (enemy_square >> 3) > rank_index
                    if white
                    else (enemy_square >> 3) < rank_index
                )
                and abs((enemy_square & 7) - file_index) <= 1
                for enemy_square in enemy_pawns
            )
            if not enemy_ahead:
                advance = rank_index if white else 7 - rank_index
                score += sign * (8 + advance * 7)
    return score


def evaluate_v2_compact(position: Position) -> int:
    """Evaluate exactly like the active hand-crafted production evaluator."""
    encoded = np.asarray(position.board, dtype=np.int8)
    white_score = (
        int(_packed_score(encoded))
        + _simple_position_terms(position)
        + int(_strategic_score(encoded))
    )
    return white_score if position.side == 0 else -white_score


def _bounded_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


class CompactSearchEngine:
    """Production-compatible wrapper around ``FastSearch``.

    This backend deliberately starts with fewer selective search tricks than
    ``SearchEngine``.  Its tuning knob is a bounded quiescence-depth bonus; the
    iterative deepener already converts extra throughput into completed depth.
    """

    def __init__(
        self,
        table_limit: int = 100_000,
        *,
        time_manager: TimeManager | None = None,
        time_manager_mode: str = "guarded",
        qdepth_bonus: int | None = None,
    ) -> None:
        self.table_limit = table_limit
        self.time_manager = time_manager or TimeManager()
        self.time_manager_mode = time_manager_mode
        self.qdepth_bonus = (
            _bounded_env_int("CHESSATHON_COMPACT_QDEPTH_BONUS", 0, 0, 8)
            if qdepth_bonus is None
            else max(0, min(8, qdepth_bonus))
        )
        self.search = FastSearch(table_limit, evaluator=evaluate_v2_compact)
        self.stats = SearchStats()

    def choose_move(
        self,
        board: chess.Board,
        time_left_ms: int,
        *,
        max_depth: int = 64,
        move_time_ms: int | None = None,
        cancel: object | None = None,
    ) -> chess.Move:
        start = perf_counter()
        budget = self.time_manager.initial_budget(board, time_left_ms)
        allocation = budget.soft_ms if move_time_ms is None else move_time_ms
        allocation = max(1, min(allocation, max(1, time_left_ms - 10)))
        self.search.qdepth_limit = min(16, budget.selectivity.qdepth_limit + self.qdepth_bonus)
        cancel_check = cancel if callable(cancel) else None
        encoded_move = self.search.choose_move(
            position_from_board(board),
            time_left_ms,
            move_time_ms=allocation,
            max_depth=max_depth,
            cancel=cancel_check,
        )
        elapsed_ms = int((perf_counter() - start) * 1_000)
        self.stats = SearchStats(
            nodes=self.search.nodes,
            qnodes=self.search.qnodes,
            completed_depth=self.search.completed_depth,
            elapsed_ms=elapsed_ms,
            allocated_soft_ms=allocation,
            allocated_hard_ms=allocation,
            root_best_score=self.search.last_score,
            root_second_score=-INF,
            root_urgency=budget.signals.urgency,
            root_legal_moves=budget.signals.legal_moves,
            root_checking_moves=budget.signals.checking_moves,
            root_capturing_moves=budget.signals.capturing_moves,
            iterations_started=self.search.completed_depth + 1,
            iterations_completed=self.search.completed_depth,
            stop_reason="time_budget",
        )
        return chess.Move.from_uci(move_to_uci(encoded_move))

    def absorb_pondered_search(self, pondered: CompactSearchEngine) -> None:
        """Reuse bounded compact transpositions from a compatible search."""
        if len(pondered.search.tt) > self.table_limit:
            return
        self.search.tt.update(pondered.search.tt)
        if len(self.search.tt) > self.table_limit:
            self.search.tt.clear()
