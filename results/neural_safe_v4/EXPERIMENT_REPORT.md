# Neural Safe v4 experiment report

## Decision

**NO-SHIP.** The default agent remains unchanged. The bounded residual and
root-only ordering modes are opt-in diagnostics only. Independent review fixed
the root-order integration and completed a small valid paired game sample; it
did not outperform the handcrafted control.

## Data and training

The existing `fresh_v3.npz` has no FEN, so it cannot provide exact handcrafted
residual targets. A new reproducible corpus was generated from 40,000 source
games with FEN retained, game-group splits assigned before encoding, and
offline Stockfish 18 labels at 2,500 nodes. It contains 23,540 unique rows,
6,855 groups, 3,559 search-leaf rows, and train/validation/test splits of
18,678/2,477/2,385 with zero group overlap. The exact 13/30 screen positions
were evaluation-only.

The model is HalfKP-128 with a 32-32 trunk and one scalar residual head. The
runtime value is always `handcrafted + clamp(residual, -B, +B)` for B=25, 50,
or 100 cp. The 10.2 MB quantized export has float-to-quantized residual parity
of 0.25 cp median, 0.49 cp p99, and 0.50 cp maximum on the untouched test.

On the expanded held-out test, handcrafted MAE/sign was 248.8 cp/79.92%.
Hybrid B25/B50/B100 was 242.7/239.4/238.8 cp and 82.14%/83.06%/82.05%.
However, residual predictions are poorly calibrated: correlation with the
held-out residual is 0.146, with B25/B50/B100 saturation of 100.0%/97.9%/78.3%.
This is not safe evidence that the residual should displace search leaves.

## Exact screens

The pilot model's equal-depth Stockfish-10 replay at a 1,200 ms budget is
retained in `critical13_1200_scored.json` and `broad30_1200_scored.json` for
diagnostic comparison. On critical 13, control/residual25/residual50/residual100/
root_order mean losses were 63.6/63.5/70.8/73.9/63.4 cp; no variant had a
forced-mate loss. On broad 30, the 1,200 ms control had one shallow-budget mate
loss and every candidate had the same single mate case; mean losses were
3328.8/3330.4/3338.9/3330.8/3331.6 cp for control/B25/B50/B100/root_order.
The broad screen is therefore a gate report, not tuning data, and its shallow
budget explains why control itself is not zero-mate.

The expanded model's held-out calibration and runtime data were insufficient
to justify residual game play. Root ordering was independently re-tested with
the expanded weights: it had no added forced-mate regression on the critical
screen and no added >=500 cp loss versus control on the broad comparison.

## Runtime and correctness

All 53 unit tests pass. Ruff and strict mypy pass for touched runtime and
replay files. Incremental tests cover full rebuild parity, promotion,
en-passant, castling, king moves, captures, null moves, pop restoration, fork
independence, perspective/sign, quantized parity, and root-order negation.

At equal 250 ms on 30 positions, the cached repeat measured control 7,591
nodes/s and root_order 6,840 nodes/s (90.1%), with mean depth 2.33 versus 2.37.
The first uncached repeat was 79.3% and is retained to document warm-cache
variance. Import was 3.33 s default, 3.03 s residual, and 3.06 s root_order.

## Independent root-order correction and paired result

The first root-order replay used a 100 cp residual while the agent accidentally
instantiated a zero-bound residual, reducing its supposed neural ordering to
handcrafted ordering. Both paths were corrected to the validation-preferred
50 cp bound.

The corrected mode used 3,838 nodes/s versus 4,207 for control at 250 ms
(91.2%) with identical mean completed depth 1.97. At 1,200 ms it exactly
matched control on the critical 13: 68.7 cp mean loss, 177 cp maximum, and no
>=200 cp or mate errors. On the broad 30 it avoided the shallow control's
single mate failure: root-order mean/maximum loss was 25.2/238 cp with no >=500
cp or mate error, versus control 3,323.8/98,957 cp with one mate error.

Two attempts at a ten-game real-clock tournament were invalidated when the host
was suspended overnight: control and candidate flagged simultaneously. Four
fully colour-reversed games per arm were completed without suspension, using
two shared openings, Stockfish 18 skill 5 at 20 ms/move, and 120 s + 0.5 s:

| Evaluator | W-D-L | Score |
| --- | ---: | ---: |
| Handcrafted control | 3-0-1 | 75% |
| 50 cp residual root ordering | 1-2-1 | 50% |

This sample is far too small for an Elo conclusion, but supplies no evidence
that the 9% throughput cost improves playing strength. The corrected result
therefore remains **NO-SHIP**.

## Integration and limitations

`CHESSATHON_NEURAL_SAFE_V4=residual25|residual50|residual100` enables bounded
residual evaluation; `root_order` enables only root move ranking while every
leaf, terminal score, pruning threshold, and deeper move order remains
handcrafted. With no flag, v4 weights are not loaded and production behavior
is unchanged. No submission archive was modified.

The residual arm is **inconclusive/no-ship** because its prediction distribution
remains near-constant/extreme despite the expanded dataset. Root ordering is
tactically safer but also remains **no-ship** because its small paired sample did
not outperform control and its throughput is lower.
