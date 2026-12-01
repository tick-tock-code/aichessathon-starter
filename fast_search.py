"""Compact chess search backend used behind the public agent boundary.

The adapter at the bottom accepts a ``python-chess`` board, but the search itself only
touches a mutable list of signed piece integers and encoded integer moves.  Keeping
move generation and make/unmake here makes the hot path substantially cheaper than
allocating ``chess.Board`` and ``chess.Move`` objects at every node.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import chess

WHITE: Final = 0
BLACK: Final = 1
PAWN: Final = 1
KNIGHT: Final = 2
BISHOP: Final = 3
ROOK: Final = 4
QUEEN: Final = 5
KING: Final = 6

WK: Final = 1
WQ: Final = 2
BK: Final = 4
BQ: Final = 8

FLAG_EP: Final = 1
FLAG_CASTLE: Final = 2
FLAG_DOUBLE: Final = 4

INF: Final = 1_000_000
MATE: Final = 100_000
PIECE_VALUES: Final = (0, 100, 320, 330, 500, 900, 0)

KNIGHT_STEPS: Final = (-17, -15, -10, -6, 6, 10, 15, 17)
KING_STEPS: Final = (-9, -8, -7, -1, 1, 7, 8, 9)
BISHOP_STEPS: Final = (-9, -7, 7, 9)
ROOK_STEPS: Final = (-8, -1, 1, 8)


def _same_row_or_file(source: int, target: int, step: int) -> bool:
    """Return whether one step from source to target did not wrap the board."""
    source_file = source & 7
    target_file = target & 7
    if step in (-1, 1):
        return abs(target_file - source_file) == 1
    if step in (-9, 7):
        return target_file == source_file - 1
    if step in (-7, 9):
        return target_file == source_file + 1
    return True


def _knight_target(source: int, target: int) -> bool:
    file_delta = abs((source & 7) - (target & 7))
    rank_delta = abs((source >> 3) - (target >> 3))
    return (file_delta, rank_delta) in ((1, 2), (2, 1))


def _ray_targets(square: int, step: int) -> tuple[int, ...]:
    targets: list[int] = []
    target = square + step
    while 0 <= target < 64 and _same_row_or_file(target - step, target, step):
        targets.append(target)
        target += step
    return tuple(targets)


KNIGHT_TARGETS: Final = tuple(
    tuple(
        target
        for target in (square + step for step in KNIGHT_STEPS)
        if 0 <= target < 64 and _knight_target(square, target)
    )
    for square in range(64)
)
KING_TARGETS: Final = tuple(
    tuple(
        target
        for step in KING_STEPS
        for target in (square + step,)
        if 0 <= target < 64 and _same_row_or_file(square, target, step)
    )
    for square in range(64)
)
BISHOP_RAYS: Final = tuple(
    tuple(_ray_targets(square, step) for step in BISHOP_STEPS) for square in range(64)
)
ROOK_RAYS: Final = tuple(
    tuple(_ray_targets(square, step) for step in ROOK_STEPS) for square in range(64)
)


def encode_move(source: int, target: int, promotion: int = 0, flags: int = 0) -> int:
    """Encode a move as source, target, promotion piece, and special flags."""
    return source | (target << 6) | (promotion << 12) | (flags << 16)


def move_source(move: int) -> int:
    return move & 63


def move_target(move: int) -> int:
    return (move >> 6) & 63


def move_promotion(move: int) -> int:
    return (move >> 12) & 7


def move_flags(move: int) -> int:
    return (move >> 16) & 7


def square_name(square: int) -> str:
    return f"{chr(97 + (square & 7))}{1 + (square >> 3)}"


def move_to_uci(move: int) -> str:
    promotion = move_promotion(move)
    suffix = "" if promotion == 0 else " pnbrqk"[promotion]
    return square_name(move_source(move)) + square_name(move_target(move)) + suffix


@dataclass(slots=True)
class Position:
    """Mutable rule state used by the inner search."""

    board: list[int]
    side: int
    castling: int
    ep_square: int = -1
    halfmove_clock: int = 0
    white_king: int = -1
    black_king: int = -1


@dataclass(slots=True)
class Undo:
    source: int
    target: int
    moved: int
    captured: int
    capture_square: int
    previous_castling: int
    previous_ep: int
    previous_halfmove: int
    previous_white_king: int
    previous_black_king: int
    rook_source: int = -1
    rook_target: int = -1


@dataclass(slots=True)
class TTEntry:
    depth: int
    score: int
    flag: int
    best_move: int


class SearchTimeout(Exception):
    """Raised when an iterative-deepening pass reaches its wall-clock budget."""


def position_from_board(board: chess.Board) -> Position:
    """Convert a validated ``python-chess`` board at the API boundary."""
    pieces = [0] * 64
    white_king = -1
    black_king = -1
    for square, piece in board.piece_map().items():
        pieces[square] = piece.piece_type if piece.color else -piece.piece_type
        if piece.piece_type == KING:
            if piece.color:
                white_king = square
            else:
                black_king = square
    castling = 0
    if board.has_kingside_castling_rights(True):
        castling |= WK
    if board.has_queenside_castling_rights(True):
        castling |= WQ
    if board.has_kingside_castling_rights(False):
        castling |= BK
    if board.has_queenside_castling_rights(False):
        castling |= BQ
    return Position(
        pieces,
        WHITE if board.turn else BLACK,
        castling,
        -1 if board.ep_square is None else board.ep_square,
        board.halfmove_clock,
        white_king,
        black_king,
    )


def _color(piece: int) -> int:
    return WHITE if piece > 0 else BLACK


def _piece_for_side(piece: int, side: int) -> int:
    return piece if side == WHITE else -piece


def _append_pawn_moves(moves: list[int], pos: Position, source: int, side: int) -> None:
    board = pos.board
    direction = 8 if side == WHITE else -8
    start_rank = 1 if side == WHITE else 6
    promotion_rank = 6 if side == WHITE else 1
    target = source + direction
    if 0 <= target < 64 and board[target] == 0:
        if source >> 3 == promotion_rank:
            for promotion in (QUEEN, ROOK, BISHOP, KNIGHT):
                moves.append(encode_move(source, target, promotion))
        else:
            moves.append(encode_move(source, target))
            double_target = source + 2 * direction
            if source >> 3 == start_rank and board[double_target] == 0:
                moves.append(encode_move(source, double_target, flags=FLAG_DOUBLE))
    source_file = source & 7
    for file_delta in (-1, 1):
        if not 0 <= source_file + file_delta < 8:
            continue
        target = source + direction + file_delta
        if not 0 <= target < 64:
            continue
        captured = board[target]
        if captured != 0 and _color(captured) != side:
            if source >> 3 == promotion_rank:
                for promotion in (QUEEN, ROOK, BISHOP, KNIGHT):
                    moves.append(encode_move(source, target, promotion))
            else:
                moves.append(encode_move(source, target))
        elif target == pos.ep_square and captured == 0:
            capture_square = target - direction
            if board[capture_square] == _piece_for_side(PAWN, 1 - side):
                moves.append(encode_move(source, target, flags=FLAG_EP))


def pseudo_moves(pos: Position) -> list[int]:
    """Generate pseudo-legal moves; king safety is checked by ``legal_moves``."""
    board = pos.board
    side = pos.side
    own_sign = 1 if side == WHITE else -1
    moves: list[int] = []
    for source, piece in enumerate(board):
        if piece == 0 or (1 if piece > 0 else -1) != own_sign:
            continue
        kind = abs(piece)
        if kind == PAWN:
            _append_pawn_moves(moves, pos, source, side)
            continue
        if kind == KNIGHT:
            for target in KNIGHT_TARGETS[source]:
                if board[target] == 0 or _color(board[target]) != side:
                    moves.append(encode_move(source, target))
            continue
        if kind in (BISHOP, ROOK, QUEEN):
            rays = BISHOP_RAYS[source] if kind == BISHOP else ROOK_RAYS[source]
            if kind == QUEEN:
                rays = BISHOP_RAYS[source] + ROOK_RAYS[source]
            for ray in rays:
                for target in ray:
                    if board[target] == 0:
                        moves.append(encode_move(source, target))
                    else:
                        if _color(board[target]) != side:
                            moves.append(encode_move(source, target))
                        break
            continue
        for target in KING_TARGETS[source]:
            if board[target] == 0 or _color(board[target]) != side:
                moves.append(encode_move(source, target))
        _append_castles(moves, pos, source)
    return moves


def _append_castles(moves: list[int], pos: Position, source: int) -> None:
    side = pos.side
    board = pos.board
    if source != (4 if side == WHITE else 60):
        return
    enemy = 1 - side
    if in_check(pos, side):
        return
    if side == WHITE:
        if (
            pos.castling & WK
            and board[7] == ROOK
            and board[5] == 0
            and board[6] == 0
            and not is_attacked(pos, 5, enemy)
            and not is_attacked(pos, 6, enemy)
        ):
            moves.append(encode_move(4, 6, flags=FLAG_CASTLE))
        if (
            pos.castling & WQ
            and board[0] == ROOK
            and board[1] == 0
            and board[2] == 0
            and board[3] == 0
            and not is_attacked(pos, 3, enemy)
            and not is_attacked(pos, 2, enemy)
        ):
            moves.append(encode_move(4, 2, flags=FLAG_CASTLE))
    else:
        if (
            pos.castling & BK
            and board[63] == -ROOK
            and board[61] == 0
            and board[62] == 0
            and not is_attacked(pos, 61, enemy)
            and not is_attacked(pos, 62, enemy)
        ):
            moves.append(encode_move(60, 62, flags=FLAG_CASTLE))
        if (
            pos.castling & BQ
            and board[56] == -ROOK
            and board[57] == 0
            and board[58] == 0
            and board[59] == 0
            and not is_attacked(pos, 59, enemy)
            and not is_attacked(pos, 58, enemy)
        ):
            moves.append(encode_move(60, 58, flags=FLAG_CASTLE))


def is_attacked(pos: Position, square: int, by_side: int) -> bool:
    """Return whether a square is attacked by one side in the current position."""
    board = pos.board
    sign = 1 if by_side == WHITE else -1
    rank = square >> 3
    file = square & 7
    pawn_source_rank = rank - 1 if by_side == WHITE else rank + 1
    if 0 <= pawn_source_rank < 8:
        for source_file in (file - 1, file + 1):
            if 0 <= source_file < 8 and board[pawn_source_rank * 8 + source_file] == sign * PAWN:
                return True
    for source in KNIGHT_TARGETS[square]:
        if board[source] == sign * KNIGHT:
            return True
    for source in KING_TARGETS[square]:
        if board[source] == sign * KING:
            return True
    for rays, attackers in (
        (BISHOP_RAYS[square], (BISHOP, QUEEN)),
        (ROOK_RAYS[square], (ROOK, QUEEN)),
    ):
        for ray in rays:
            for source in ray:
                piece = board[source]
                if piece != 0:
                    if piece == sign * attackers[0] or piece == sign * attackers[1]:
                        return True
                    break
    return False


def in_check(pos: Position, side: int | None = None) -> bool:
    checked_side = pos.side if side is None else side
    square = pos.white_king if checked_side == WHITE else pos.black_king
    if square < 0:
        king = KING if checked_side == WHITE else -KING
        try:
            square = pos.board.index(king)
        except ValueError:
            return True
    return is_attacked(pos, square, 1 - checked_side)


def make_move(pos: Position, move: int) -> Undo:
    source = move_source(move)
    target = move_target(move)
    flags = move_flags(move)
    moved = pos.board[source]
    captured = pos.board[target]
    capture_square = target
    previous = Undo(
        source,
        target,
        moved,
        captured,
        capture_square,
        pos.castling,
        pos.ep_square,
        pos.halfmove_clock,
        pos.white_king,
        pos.black_king,
    )
    pos.board[source] = 0
    if flags & FLAG_EP:
        capture_square = target - (8 if pos.side == WHITE else -8)
        previous.capture_square = capture_square
        captured = pos.board[capture_square]
        previous.captured = captured
        pos.board[capture_square] = 0
    promotion = move_promotion(move)
    pos.board[target] = (promotion if pos.side == WHITE else -promotion) if promotion else moved
    if flags & FLAG_CASTLE:
        if target > source:
            previous.rook_source, previous.rook_target = source + 3, source + 1
        else:
            previous.rook_source, previous.rook_target = source - 4, source - 1
        pos.board[previous.rook_target] = pos.board[previous.rook_source]
        pos.board[previous.rook_source] = 0
    if abs(moved) == KING:
        if pos.side == WHITE:
            pos.white_king = target
        else:
            pos.black_king = target
    pos.castling = _updated_castling(pos.castling, moved, source, captured, capture_square)
    pos.ep_square = source + (target - source) // 2 if flags & FLAG_DOUBLE else -1
    pos.halfmove_clock = 0 if abs(moved) == PAWN or captured != 0 else pos.halfmove_clock + 1
    pos.side = 1 - pos.side
    return previous


def _updated_castling(
    castling: int, moved: int, source: int, captured: int, capture_square: int
) -> int:
    if moved == KING:
        castling &= ~(WK | WQ)
    elif moved == -KING:
        castling &= ~(BK | BQ)
    elif moved == ROOK:
        if source == 0:
            castling &= ~WQ
        elif source == 7:
            castling &= ~WK
    elif moved == -ROOK:
        if source == 56:
            castling &= ~BQ
        elif source == 63:
            castling &= ~BK
    if captured == ROOK:
        if capture_square == 0:
            castling &= ~WQ
        elif capture_square == 7:
            castling &= ~WK
    elif captured == -ROOK:
        if capture_square == 56:
            castling &= ~BQ
        elif capture_square == 63:
            castling &= ~BK
    return castling


def unmake_move(pos: Position, undo: Undo) -> None:
    pos.side = 1 - pos.side
    pos.castling = undo.previous_castling
    pos.ep_square = undo.previous_ep
    pos.halfmove_clock = undo.previous_halfmove
    pos.white_king = undo.previous_white_king
    pos.black_king = undo.previous_black_king
    if undo.rook_source >= 0:
        pos.board[undo.rook_source] = pos.board[undo.rook_target]
        pos.board[undo.rook_target] = 0
    pos.board[undo.source] = undo.moved
    pos.board[undo.target] = 0
    pos.board[undo.capture_square] = undo.captured


def legal_moves(pos: Position) -> list[int]:
    result: list[int] = []
    mover = pos.side
    for move in pseudo_moves(pos):
        undo = make_move(pos, move)
        legal = not in_check(pos, mover)
        unmake_move(pos, undo)
        if legal:
            result.append(move)
    return result


def perft(pos: Position, depth: int) -> int:
    """Count legal move-tree leaves, useful for validating the rules implementation."""
    if depth == 0:
        return 1
    total = 0
    for move in legal_moves(pos):
        undo = make_move(pos, move)
        total += perft(pos, depth - 1)
        unmake_move(pos, undo)
    return total


def _evaluate(pos: Position) -> int:
    score = 0
    for square, piece in enumerate(pos.board):
        if piece == 0:
            continue
        value = PIECE_VALUES[abs(piece)]
        rank = square >> 3
        file = square & 7
        centre = 7 - abs(3 - file) - abs(3 - rank)
        positional = centre * (4 if abs(piece) in (KNIGHT, BISHOP) else 2)
        score += (value + positional) if piece > 0 else -(value + positional)
    return score if pos.side == WHITE else -score


def _capture_score(pos: Position, move: int) -> int:
    target = move_target(move)
    victim = pos.board[target]
    if move_flags(move) & FLAG_EP:
        victim = -PAWN if pos.side == WHITE else PAWN
    attacker = abs(pos.board[move_source(move)])
    promotion = PIECE_VALUES[move_promotion(move)]
    return PIECE_VALUES[abs(victim)] * 16 - PIECE_VALUES[attacker] + promotion


class FastSearch:
    """Iterative-deepening alpha-beta over the compact internal position."""

    def __init__(
        self,
        table_limit: int = 100_000,
        *,
        evaluator: Callable[[Position], int] | None = None,
        qdepth_limit: int = 6,
    ) -> None:
        self.table_limit = table_limit
        self.evaluator = evaluator or _evaluate
        self.qdepth_limit = max(1, min(16, qdepth_limit))
        self.tt: dict[tuple[object, ...], TTEntry] = {}
        self.nodes = 0
        self.qnodes = 0
        self.completed_depth = 0
        self.last_score = -INF
        self._deadline = 0.0
        self._cancel: Callable[[], bool] | None = None

    @staticmethod
    def _key(pos: Position) -> tuple[object, ...]:
        return (
            tuple(pos.board),
            pos.side,
            pos.castling,
            pos.ep_square,
            min(pos.halfmove_clock, 100),
        )

    def choose_move(
        self,
        pos: Position,
        time_left_ms: int,
        *,
        move_time_ms: int | None = None,
        max_depth: int = 64,
        cancel: Callable[[], bool] | None = None,
    ) -> int:
        moves = legal_moves(pos)
        if not moves:
            raise ValueError("choose_move requires a position with at least one legal move")
        budget = move_time_ms if move_time_ms is not None else max(5, time_left_ms // 30 + 20)
        budget = max(1, min(budget, max(1, time_left_ms - 10)))
        self._deadline = perf_counter() + budget / 1_000.0
        self.nodes = 0
        self.qnodes = 0
        self.completed_depth = 0
        self.last_score = -INF
        self._cancel = cancel
        best_move = moves[0]
        previous_score = 0
        for depth in range(1, max_depth + 1):
            try:
                score, move = self._root(pos, moves, depth, previous_score)
            except SearchTimeout:
                break
            if move != 0:
                best_move = move
                previous_score = score
                self.last_score = score
            self.completed_depth = depth
            moves.sort(
                key=lambda candidate: self._move_order(pos, candidate, best_move), reverse=True
            )
            if abs(score) >= MATE - 100:
                break
        return best_move

    def _root(
        self, pos: Position, moves: list[int], depth: int, previous_score: int
    ) -> tuple[int, int]:
        del previous_score
        key = self._key(pos)
        entry = self.tt.get(key)
        tt_move = entry.best_move if entry is not None else 0
        ordered = sorted(moves, key=lambda move: self._move_order(pos, move, tt_move), reverse=True)
        alpha = -INF
        beta = INF
        best_score = -INF
        best_move = 0
        for move in ordered:
            self._check_time()
            undo = make_move(pos, move)
            try:
                score = -self._search(pos, depth - 1, -beta, -alpha, 1)
            finally:
                unmake_move(pos, undo)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
        self._store(key, TTEntry(depth, best_score, 0, best_move))
        return best_score, best_move

    def _search(self, pos: Position, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if self.nodes & 31 == 0:
            self._check_time()
        if pos.halfmove_clock >= 100:
            return 0
        if depth <= 0:
            return self._quiescence(pos, alpha, beta, ply, 0)
        key = self._key(pos)
        entry = self.tt.get(key)
        original_alpha = alpha
        if entry is not None and entry.depth >= depth:
            if entry.flag == 0:
                return entry.score
            if entry.flag == 1:
                alpha = max(alpha, entry.score)
            else:
                beta = min(beta, entry.score)
            if alpha >= beta:
                return entry.score
        moves = legal_moves(pos)
        if not moves:
            return -MATE + ply if in_check(pos) else 0
        tt_move = entry.best_move if entry is not None else 0
        moves.sort(key=lambda move: self._move_order(pos, move, tt_move), reverse=True)
        best_score = -INF
        best_move = 0
        for move in moves:
            undo = make_move(pos, move)
            try:
                score = -self._search(pos, depth - 1, -beta, -alpha, ply + 1)
            finally:
                unmake_move(pos, undo)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        flag = 0 if best_score > original_alpha and best_score < beta else 2
        if best_score >= beta:
            flag = 1
        self._store(key, TTEntry(depth, best_score, flag, best_move))
        return best_score

    def _quiescence(self, pos: Position, alpha: int, beta: int, ply: int, qdepth: int) -> int:
        self.qnodes += 1
        if self.qnodes & 31 == 0:
            self._check_time()
        checked = in_check(pos)
        stand_pat = -INF if checked else self.evaluator(pos)
        if not checked:
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
        if qdepth >= self.qdepth_limit:
            return stand_pat if not checked else self.evaluator(pos)
        moves = legal_moves(pos)
        if not checked:
            moves = [
                move
                for move in moves
                if pos.board[move_target(move)] != 0
                or move_flags(move) & FLAG_EP
                or move_promotion(move)
            ]
        if not moves:
            return -MATE + ply if checked else alpha
        moves.sort(key=lambda move: _capture_score(pos, move), reverse=True)
        for move in moves:
            undo = make_move(pos, move)
            try:
                score = -self._quiescence(pos, -beta, -alpha, ply + 1, qdepth + 1)
            finally:
                unmake_move(pos, undo)
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    @staticmethod
    def _move_order(pos: Position, move: int, tt_move: int) -> int:
        if move == tt_move:
            return 10_000_000
        score = 0
        if pos.board[move_target(move)] != 0 or move_flags(move) & FLAG_EP:
            score += 1_000_000 + _capture_score(pos, move)
        if move_promotion(move):
            score += 900_000 + PIECE_VALUES[move_promotion(move)]
        return score

    def _store(self, key: tuple[object, ...], entry: TTEntry) -> None:
        if len(self.tt) >= self.table_limit:
            self.tt.clear()
        old = self.tt.get(key)
        if old is None or entry.depth >= old.depth:
            self.tt[key] = entry

    def _check_time(self) -> None:
        if (self._cancel is not None and self._cancel()) or perf_counter() >= self._deadline:
            raise SearchTimeout
