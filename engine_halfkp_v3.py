"""Opt-in HalfKP v3 inference with a scalar and tactical mate head.

The feature transformer and its move protocol are shared with the established
HalfKP implementation.  v3 adds a compact 3-class head trained independently
of the bounded scalar target: class 0 is forced loss, class 1 is no short
forced mate, and class 2 is forced win.  ``safety`` uses the validation-chosen
formula ``raw_cp + lambda*800*(p_win-p_loss)``.
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

from engine_halfkp import (
    HALFKP_FEATURES,
    HalfKPAccumulator,
    HalfKPFeatureTransformer,
    _dequantise,
)

VALUE_SCALE = 400.0
MATE_CLASSES = 3


class HalfKPV3:
    """Incremental integer transformer with raw and safety-adjusted values."""

    def __init__(
        self,
        transformer: HalfKPFeatureTransformer | None = None,
        *,
        feature_scale: float = 1.0,
        hidden_one_weight: np.ndarray | None = None,
        hidden_one_bias: np.ndarray | None = None,
        hidden_two_weight: np.ndarray | None = None,
        hidden_two_bias: np.ndarray | None = None,
        value_weight: np.ndarray | None = None,
        value_bias: float = 0.0,
        mate_weight: np.ndarray | None = None,
        mate_bias: np.ndarray | None = None,
        safety_lambda: float = 0.0,
    ) -> None:
        self.transformer = transformer
        self.feature_scale = max(float(feature_scale), 1.0)
        self.hidden_one_weight = hidden_one_weight
        self.hidden_one_bias = hidden_one_bias
        self.hidden_two_weight = hidden_two_weight
        self.hidden_two_bias = hidden_two_bias
        self.value_weight = value_weight
        self.value_bias = float(value_bias)
        self.mate_weight = mate_weight
        self.mate_bias = mate_bias
        self.safety_lambda = float(safety_lambda)
        self._stack: list[HalfKPAccumulator] = []

    @property
    def enabled(self) -> bool:
        return self.transformer is not None

    def fork(self) -> HalfKPV3:
        return HalfKPV3(
            self.transformer,
            feature_scale=self.feature_scale,
            hidden_one_weight=self.hidden_one_weight,
            hidden_one_bias=self.hidden_one_bias,
            hidden_two_weight=self.hidden_two_weight,
            hidden_two_bias=self.hidden_two_bias,
            value_weight=self.value_weight,
            value_bias=self.value_bias,
            mate_weight=self.mate_weight,
            mate_bias=self.mate_bias,
            safety_lambda=self.safety_lambda,
        )

    @classmethod
    def from_shipped_weights(cls, relative_path: str = "weights/halfkp_v3.npz") -> HalfKPV3:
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
                value_weight = _dequantise(data, "value_weight").reshape(-1)
                value_bias = float(_dequantise(data, "value_bias").item())
                mate_weight = _dequantise(data, "mate_weight")
                mate_bias = _dequantise(data, "mate_bias").reshape(-1)
                safety_lambda = float(np.asarray(data["safety_lambda"]).item())
            if feature_weights.shape != (HALFKP_FEATURES, 384):
                return cls()
            transformer = HalfKPFeatureTransformer(feature_weights, feature_bias)
            hidden_size = h1_weight.shape[0]
            if (
                feature_scale <= 0
                or hidden_size != 64
                or h1_weight.shape != (64, 768)
                or h1_bias.shape != (64,)
                or h2_weight.shape != (64, 64)
                or h2_bias.shape != (64,)
                or value_weight.shape != (64,)
                or mate_weight.shape != (3, 64)
                or mate_bias.shape != (3,)
            ):
                return cls()
            return cls(
                transformer,
                feature_scale=feature_scale,
                hidden_one_weight=h1_weight,
                hidden_one_bias=h1_bias,
                hidden_two_weight=h2_weight,
                hidden_two_bias=h2_bias,
                value_weight=value_weight,
                value_bias=value_bias,
                mate_weight=mate_weight,
                mate_bias=mate_bias,
                safety_lambda=safety_lambda,
            )
        except (KeyError, OSError, TypeError, ValueError):
            return cls()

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
            raise RuntimeError("cannot pop the HalfKP v3 root accumulator")
        self._stack.pop()

    def __call__(self, board: chess.Board) -> int:
        return self.evaluate(board)[0]

    def evaluate(self, board: chess.Board) -> tuple[int, np.ndarray]:
        if not self.enabled:
            return 0, np.zeros(MATE_CLASSES, dtype=np.float32)
        accumulator = self._stack[-1] if self._stack else self.transformer.accumulator(board)  # type: ignore[union-attr]
        return self.evaluate_accumulator(accumulator, board.turn)

    def evaluate_accumulator(
        self, accumulator: HalfKPAccumulator, white_to_move: bool
    ) -> tuple[int, np.ndarray]:
        assert self.hidden_one_weight is not None and self.hidden_one_bias is not None
        assert self.hidden_two_weight is not None and self.hidden_two_bias is not None
        assert self.value_weight is not None and self.mate_weight is not None
        assert self.mate_bias is not None
        white, black = accumulator.activations.astype(np.float32) / self.feature_scale
        us, them = (white, black) if white_to_move else (black, white)
        combined = np.concatenate((np.clip(us, 0.0, 1.0), np.clip(them, 0.0, 1.0)))
        hidden = np.clip(self.hidden_one_weight @ combined + self.hidden_one_bias, 0.0, 1.0)
        hidden = np.clip(self.hidden_two_weight @ hidden + self.hidden_two_bias, 0.0, 1.0)
        raw = round(float(self.value_weight @ hidden + self.value_bias) * VALUE_SCALE)
        logits = self.mate_weight @ hidden + self.mate_bias
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        adjusted = raw + round(self.safety_lambda * 800.0 * float(probs[2] - probs[0]))
        return adjusted, probs

    def raw(self, board: chess.Board) -> int:
        if not self.enabled:
            return 0
        _adjusted, probs = self.evaluate(board)
        # Re-evaluate only the small scalar head while retaining exact state.
        accumulator = self._stack[-1] if self._stack else self.transformer.accumulator(board)  # type: ignore[union-attr]
        value, _ = self.evaluate_accumulator(accumulator, board.turn)
        correction = round(self.safety_lambda * 800.0 * float(probs[2] - probs[0]))
        return value - correction

    def probabilities(self, board: chess.Board) -> np.ndarray:
        return self.evaluate(board)[1]
