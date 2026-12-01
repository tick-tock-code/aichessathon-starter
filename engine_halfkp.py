"""Shared HalfKP features and an incrementally updated feature transformer.

The training tools import this module so the trained feature convention is exactly
the one used at runtime.  Kings select a perspective-relative feature bucket and
are not themselves active piece features.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import chess
import numpy as np

PIECE_KINDS: Final = 5
PIECE_PLANES: Final = 2 * PIECE_KINDS
KING_BUCKETS: Final = 64
HALFKP_FEATURES: Final = KING_BUCKETS * PIECE_PLANES * 64
MAX_ACTIVE_FEATURES: Final = 30
PADDING_FEATURE: Final = HALFKP_FEATURES
PERSPECTIVES: Final = (chess.WHITE, chess.BLACK)
VALUE_SCALE: Final = 400.0


def orient_square(square: chess.Square, perspective: chess.Color) -> chess.Square:
    """Orient either colour's perspective as though its pieces move upwards."""
    return square if perspective == chess.WHITE else square ^ 56


def halfkp_feature_index(
    board: chess.Board,
    perspective: chess.Color,
    piece: chess.Piece,
    square: chess.Square,
) -> int:
    """Return the king-relative index for one non-king piece."""
    if piece.piece_type == chess.KING:
        raise ValueError("kings select HalfKP buckets and are not active features")
    king_square = board.king(perspective)
    if king_square is None:
        raise ValueError("HalfKP requires both kings")
    oriented_king = orient_square(king_square, perspective)
    oriented_piece = orient_square(square, perspective)
    relation = 0 if piece.color == perspective else 1
    piece_plane = relation * PIECE_KINDS + piece.piece_type - 1
    return (oriented_king * PIECE_PLANES + piece_plane) * 64 + oriented_piece


def encode_halfkp(board: chess.Board) -> np.ndarray:
    """Return padded ``[white perspective, black perspective]`` feature indices."""
    encoded = np.full(
        (2, MAX_ACTIVE_FEATURES), PADDING_FEATURE, dtype=np.uint16
    )
    pieces = [
        (square, piece)
        for square, piece in sorted(board.piece_map().items())
        if piece.piece_type != chess.KING
    ]
    if len(pieces) > MAX_ACTIVE_FEATURES:
        raise ValueError("a legal chess position cannot contain more than 30 non-king pieces")
    for perspective_index, perspective in enumerate(PERSPECTIVES):
        for active_index, (square, piece) in enumerate(pieces):
            encoded[perspective_index, active_index] = halfkp_feature_index(
                board, perspective, piece, square
            )
    return encoded


@dataclass(slots=True)
class HalfKPAccumulator:
    """The two king-perspective feature-transformer accumulators."""

    activations: np.ndarray


class HalfKPFeatureTransformer:
    """Integer HalfKP transformer with exact incremental move updates."""

    def __init__(self, feature_weights: np.ndarray, bias: np.ndarray) -> None:
        if (
            feature_weights.ndim != 2
            or feature_weights.shape[0] != HALFKP_FEATURES
            or bias.shape != (feature_weights.shape[1],)
        ):
            raise ValueError("incompatible HalfKP feature-transformer arrays")
        self.feature_weights = np.asarray(feature_weights, dtype=np.int16)
        self.bias = np.asarray(bias, dtype=np.int32)

    def accumulator(self, board: chess.Board) -> HalfKPAccumulator:
        """Build both accumulators from scratch at the root."""
        active = encode_halfkp(board)
        result = np.empty((2, self.bias.size), dtype=np.int32)
        for perspective_index in range(2):
            indices = active[perspective_index]
            indices = indices[indices != PADDING_FEATURE]
            result[perspective_index] = self.bias
            if len(indices):
                result[perspective_index] += self.feature_weights[indices].sum(
                    axis=0, dtype=np.int32
                )
        return HalfKPAccumulator(result)

    def apply_move(
        self, accumulator: HalfKPAccumulator, board: chess.Board, move: chess.Move
    ) -> HalfKPAccumulator:
        """Return the child accumulator for a legal move on the pre-move board.

        Ordinary moves update both perspectives with a few vector additions.  A
        king move rebuilds only that king's perspective because its HalfKP bucket
        changes; the opposite perspective remains incremental.
        """
        moving = board.piece_at(move.from_square)
        if moving is None or move not in board.legal_moves:
            raise ValueError("apply_move requires a legal move")
        child = HalfKPAccumulator(accumulator.activations.copy())
        rebuilt = {moving.color} if moving.piece_type == chess.KING else set()

        captured_square = move.to_square
        if board.is_en_passant(move):
            captured_square += -8 if board.turn == chess.WHITE else 8
        captured = board.piece_at(captured_square)

        for perspective_index, perspective in enumerate(PERSPECTIVES):
            if perspective in rebuilt:
                continue
            target = child.activations[perspective_index]
            if moving.piece_type != chess.KING:
                target -= self.feature_weights[
                    halfkp_feature_index(board, perspective, moving, move.from_square)
                ]
                placed = chess.Piece(move.promotion or moving.piece_type, moving.color)
                target += self.feature_weights[
                    halfkp_feature_index(board, perspective, placed, move.to_square)
                ]
            if captured is not None and captured.piece_type != chess.KING:
                target -= self.feature_weights[
                    halfkp_feature_index(board, perspective, captured, captured_square)
                ]
            if board.is_castling(move):
                rook_from, rook_to = _castle_rook_squares(move)
                rook = board.piece_at(rook_from)
                if rook is not None:
                    target -= self.feature_weights[
                        halfkp_feature_index(board, perspective, rook, rook_from)
                    ]
                    target += self.feature_weights[
                        halfkp_feature_index(board, perspective, rook, rook_to)
                    ]

        if rebuilt:
            after = board.copy(stack=False)
            after.push(move)
            rebuilt_full = self.accumulator(after)
            for perspective_index, perspective in enumerate(PERSPECTIVES):
                if perspective in rebuilt:
                    child.activations[perspective_index] = rebuilt_full.activations[
                        perspective_index
                    ]
        return child


class HalfKPNNUE:
    """Compact HalfKP value network with a search-synchronised accumulator stack."""

    def __init__(
        self,
        transformer: HalfKPFeatureTransformer | None = None,
        *,
        feature_scale: float = 1.0,
        hidden_one_weight: np.ndarray | None = None,
        hidden_one_bias: np.ndarray | None = None,
        hidden_two_weight: np.ndarray | None = None,
        hidden_two_bias: np.ndarray | None = None,
        output_weight: np.ndarray | None = None,
        output_bias: float = 0.0,
    ) -> None:
        self.transformer = transformer
        self.feature_scale = max(float(feature_scale), 1.0)
        self.hidden_one_weight = hidden_one_weight
        self.hidden_one_bias = hidden_one_bias
        self.hidden_two_weight = hidden_two_weight
        self.hidden_two_bias = hidden_two_bias
        self.output_weight = output_weight
        self.output_bias = float(output_bias)
        self._stack: list[HalfKPAccumulator] = []

    @property
    def enabled(self) -> bool:
        return self.transformer is not None

    def fork(self) -> HalfKPNNUE:
        """Share immutable weights while keeping an independent search stack."""
        return HalfKPNNUE(
            self.transformer,
            feature_scale=self.feature_scale,
            hidden_one_weight=self.hidden_one_weight,
            hidden_one_bias=self.hidden_one_bias,
            hidden_two_weight=self.hidden_two_weight,
            hidden_two_bias=self.hidden_two_bias,
            output_weight=self.output_weight,
            output_bias=self.output_bias,
        )

    @classmethod
    def from_shipped_weights(
        cls, relative_path: str = "weights/halfkp.npz"
    ) -> HalfKPNNUE:
        """Load only a model bundled beside this source file, disabling on failure."""
        root = Path(__file__).resolve().parent
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return cls()
        try:
            with np.load(path, allow_pickle=False) as data:
                feature_weights = np.asarray(data["feature_weights"], dtype=np.int16)
                feature_bias = np.asarray(data["feature_bias"], dtype=np.int32)
                feature_scale = float(np.asarray(data["feature_scale"]).item())
                h1_weight = _dequantise(data, "hidden_one_weight")
                h1_bias = _dequantise(data, "hidden_one_bias")
                h2_weight = _dequantise(data, "hidden_two_weight")
                h2_bias = _dequantise(data, "hidden_two_bias")
                output_weight = _dequantise(data, "output_weight").reshape(-1)
                output_bias = float(_dequantise(data, "output_bias").item())
            transformer = HalfKPFeatureTransformer(feature_weights, feature_bias)
            hidden_size = h1_weight.shape[0]
            if (
                feature_scale <= 0
                or h1_weight.shape != (hidden_size, feature_bias.size * 2)
                or h1_bias.shape != (hidden_size,)
                or h2_weight.shape != (hidden_size, hidden_size)
                or h2_bias.shape != (hidden_size,)
                or output_weight.shape != (hidden_size,)
            ):
                return cls()
            return cls(
                transformer,
                feature_scale=feature_scale,
                hidden_one_weight=h1_weight,
                hidden_one_bias=h1_bias,
                hidden_two_weight=h2_weight,
                hidden_two_bias=h2_bias,
                output_weight=output_weight,
                output_bias=output_bias,
            )
        except (KeyError, OSError, TypeError, ValueError):
            return cls()

    def start(self, board: chess.Board) -> None:
        """Reset the state stack to a freshly supplied search root."""
        if self.transformer is None:
            self._stack.clear()
            return
        self._stack = [self.transformer.accumulator(board)]

    def push(self, board: chess.Board, move: chess.Move) -> None:
        """Push the child accumulator before ``board.push(move)``."""
        if self.transformer is None:
            return
        if not self._stack:
            self.start(board)
        if not move:
            self._stack.append(self._stack[-1])
        else:
            self._stack.append(self.transformer.apply_move(self._stack[-1], board, move))

    def pop(self) -> None:
        """Return to the parent accumulator after a search-board pop."""
        if len(self._stack) <= 1:
            raise RuntimeError("cannot pop the HalfKP root accumulator")
        self._stack.pop()

    def __call__(self, board: chess.Board) -> int:
        """Return a centipawn score from the side-to-move perspective."""
        if self.transformer is None:
            return 0
        accumulator = (
            self._stack[-1] if self._stack else self.transformer.accumulator(board)
        )
        return self.evaluate_accumulator(accumulator, board.turn)

    def evaluate_accumulator(
        self, accumulator: HalfKPAccumulator, white_to_move: bool
    ) -> int:
        """Evaluate an already-built accumulator, primarily for parity tests."""
        white, black = accumulator.activations.astype(np.float32) / self.feature_scale
        us, them = (white, black) if white_to_move else (black, white)
        combined = np.concatenate((np.clip(us, 0.0, 1.0), np.clip(them, 0.0, 1.0)))
        assert self.hidden_one_weight is not None
        assert self.hidden_one_bias is not None
        assert self.hidden_two_weight is not None
        assert self.hidden_two_bias is not None
        assert self.output_weight is not None
        hidden = np.clip(
            self.hidden_one_weight @ combined + self.hidden_one_bias, 0.0, 1.0
        )
        hidden = np.clip(
            self.hidden_two_weight @ hidden + self.hidden_two_bias, 0.0, 1.0
        )
        prediction = float(self.output_weight @ hidden + self.output_bias)
        return round(prediction * VALUE_SCALE)

    def evaluate_encoded(self, features: np.ndarray, white_to_move: bool) -> int:
        """Evaluate one padded encoded position without constructing a board."""
        if self.transformer is None or features.shape != (2, MAX_ACTIVE_FEATURES):
            raise ValueError("enabled HalfKP weights and a [2, 30] encoding are required")
        activations = np.empty((2, self.transformer.bias.size), dtype=np.int32)
        for perspective in range(2):
            indices = features[perspective]
            indices = indices[indices != PADDING_FEATURE]
            activations[perspective] = self.transformer.bias
            if len(indices):
                activations[perspective] += self.transformer.feature_weights[indices].sum(
                    axis=0, dtype=np.int32
                )
        return self.evaluate_accumulator(HalfKPAccumulator(activations), white_to_move)


class HalfKPBlend:
    """Incremental neural value blended with a stable classical evaluator."""

    def __init__(
        self,
        network: HalfKPNNUE,
        classical: Callable[[chess.Board], int],
        neural_weight: float,
    ) -> None:
        self.network = network
        self.classical = classical
        self.neural_weight = min(1.0, max(0.0, neural_weight))

    def start(self, board: chess.Board) -> None:
        self.network.start(board)

    def push(self, board: chess.Board, move: chess.Move) -> None:
        self.network.push(board, move)

    def pop(self) -> None:
        self.network.pop()

    def __call__(self, board: chess.Board) -> int:
        neural = self.network(board)
        classical = self.classical(board)
        return round(self.neural_weight * neural + (1.0 - self.neural_weight) * classical)


def _dequantise(data: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
    quantised = np.asarray(data[name], dtype=np.int16)
    scale = float(np.asarray(data[f"{name}_scale"]).item())
    if scale <= 0:
        raise ValueError(f"invalid scale for {name}")
    return quantised.astype(np.float32) / scale


def _castle_rook_squares(move: chess.Move) -> tuple[chess.Square, chess.Square]:
    if chess.square_file(move.to_square) > chess.square_file(move.from_square):
        return move.to_square + 1, move.to_square - 1
    return move.to_square - 2, move.to_square + 1
