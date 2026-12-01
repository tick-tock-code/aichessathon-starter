"""Opt-in bounded HalfKP residual and root-only ordering for v4 experiments."""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

from engine_eval import evaluate_for_side_to_move_v2
from engine_halfkp import (
    HalfKPAccumulator,
    HalfKPFeatureTransformer,
)


class BoundedResidualHalfKP:
    """Incremental residual network whose correction is hard-bounded in cp."""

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
        residual_scale: float = 400.0,
        bound_cp: int = 50,
    ) -> None:
        self.transformer = transformer
        self.feature_scale = max(float(feature_scale), 1.0)
        self.hidden_one_weight = hidden_one_weight
        self.hidden_one_bias = hidden_one_bias
        self.hidden_two_weight = hidden_two_weight
        self.hidden_two_bias = hidden_two_bias
        self.output_weight = output_weight
        self.output_bias = float(output_bias)
        self.residual_scale = float(residual_scale)
        self.bound_cp = max(0, int(bound_cp))
        self._stack: list[HalfKPAccumulator] = []
        self._root_order_cache: dict[tuple[str, str], float] = {}

    @property
    def enabled(self) -> bool:
        return self.transformer is not None

    @classmethod
    def from_shipped_weights(
        cls, relative_path: str = "weights/halfkp_safe_v4.npz", bound_cp: int = 50
    ) -> BoundedResidualHalfKP:
        root = Path(__file__).resolve().parent
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return cls(bound_cp=bound_cp)
        try:
            with np.load(path, allow_pickle=False) as data:
                feature_weights = np.asarray(data["feature_weights"], dtype=np.int16)
                feature_bias = np.asarray(data["feature_bias"], dtype=np.int32)
                feature_scale = float(np.asarray(data["feature_scale"]).item())
                h1 = _dequantise(data, "hidden_one_weight")
                h1b = _dequantise(data, "hidden_one_bias")
                h2 = _dequantise(data, "hidden_two_weight")
                h2b = _dequantise(data, "hidden_two_bias")
                out = _dequantise(data, "output_weight").reshape(-1)
                outb = float(_dequantise(data, "output_bias").reshape(-1)[0])
                residual_scale = float(np.asarray(data["residual_scale"]).item())
            transformer = HalfKPFeatureTransformer(feature_weights, feature_bias)
            if (
                feature_weights.shape != (transformer.feature_weights.shape[0], 128)
                or feature_bias.shape != (128,)
                or h1.shape != (32, 256)
                or h1b.shape != (32,)
                or h2.shape != (32, 32)
                or h2b.shape != (32,)
                or out.shape != (32,)
                or residual_scale <= 0
            ):
                return cls(bound_cp=bound_cp)
            return cls(
                transformer,
                feature_scale=feature_scale,
                hidden_one_weight=h1,
                hidden_one_bias=h1b,
                hidden_two_weight=h2,
                hidden_two_bias=h2b,
                output_weight=out,
                output_bias=outb,
                residual_scale=residual_scale,
                bound_cp=bound_cp,
            )
        except (KeyError, OSError, TypeError, ValueError):
            return cls(bound_cp=bound_cp)

    def fork(self) -> BoundedResidualHalfKP:
        return BoundedResidualHalfKP(
            self.transformer,
            feature_scale=self.feature_scale,
            hidden_one_weight=self.hidden_one_weight,
            hidden_one_bias=self.hidden_one_bias,
            hidden_two_weight=self.hidden_two_weight,
            hidden_two_bias=self.hidden_two_bias,
            output_weight=self.output_weight,
            output_bias=self.output_bias,
            residual_scale=self.residual_scale,
            bound_cp=self.bound_cp,
        )

    def start(self, board: chess.Board) -> None:
        self._stack = [self.transformer.accumulator(board)] if self.enabled else []  # type: ignore[union-attr]

    def push(self, board: chess.Board, move: chess.Move) -> None:
        if not self.enabled:
            return
        if not self._stack:
            self.start(board)
        self._stack.append(
            self._stack[-1]
            if not move
            else self.transformer.apply_move(self._stack[-1], board, move)  # type: ignore[union-attr]
        )

    def pop(self) -> None:
        if len(self._stack) <= 1:
            raise RuntimeError("cannot pop the residual root accumulator")
        self._stack.pop()

    def residual(self, board: chess.Board) -> int:
        if not self.enabled:
            return 0
        accumulator = self._stack[-1] if self._stack else self.transformer.accumulator(board)  # type: ignore[union-attr]
        white, black = accumulator.activations.astype(np.float32) / self.feature_scale
        us, them = (white, black) if board.turn == chess.WHITE else (black, white)
        combined = np.concatenate((np.clip(us, 0.0, 1.0), np.clip(them, 0.0, 1.0)))
        assert self.hidden_one_weight is not None and self.hidden_one_bias is not None
        assert self.hidden_two_weight is not None and self.hidden_two_bias is not None
        assert self.output_weight is not None
        hidden = np.clip(self.hidden_one_weight @ combined + self.hidden_one_bias, 0.0, 1.0)
        hidden = np.clip(self.hidden_two_weight @ hidden + self.hidden_two_bias, 0.0, 1.0)
        return round(float(self.output_weight @ hidden + self.output_bias) * self.residual_scale)

    def __call__(self, board: chess.Board) -> int:
        base = evaluate_for_side_to_move_v2(board)
        correction = max(-self.bound_cp, min(self.bound_cp, self.residual(board)))
        return base + correction

    def hybrid_for_board(self, board: chess.Board) -> int:
        """Stateless helper used by the root-only move-ordering hook."""
        if not self.enabled:
            return evaluate_for_side_to_move_v2(board)
        accumulator = self.transformer.accumulator(board)  # type: ignore[union-attr]
        old_stack = self._stack
        self._stack = [accumulator]
        try:
            return self(board)
        finally:
            self._stack = old_stack

    def rank_root_moves(
        self, board: chess.Board, moves: list[chess.Move]
    ) -> dict[chess.Move, float]:
        """Return root desirability only; search scores remain handcrafted."""
        scores: dict[chess.Move, float] = {}
        root_key = board.fen()
        for move in moves:
            cache_key = (root_key, move.uci())
            cached = self._root_order_cache.get(cache_key)
            if cached is None:
                child = board.copy(stack=False)
                child.push(move)
                # Child is opponent-to-move; negate to return root perspective.
                cached = float(-self.hybrid_for_board(child))
                if len(self._root_order_cache) >= 2_048:
                    self._root_order_cache.clear()
                self._root_order_cache[cache_key] = cached
            scores[move] = cached
        return scores


def _dequantise(data: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
    values = np.asarray(data[name], dtype=np.int16)
    scale = float(np.asarray(data[f"{name}_scale"]).item())
    if scale <= 0:
        raise ValueError(f"invalid scale for {name}")
    return values.astype(np.float32) / scale
