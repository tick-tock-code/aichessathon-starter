# HalfKP v2 experiment report — 6 September 2026

## Decision

No-ship. The production evaluator and v1 opt-in model remain unchanged. Both
v2 candidates stay opt-in only because the exact 30-position screen still has a
forced-mate tail failure. The fixed-mate retry reduced the count but did not
remove it.

## Audit and hypothesis

V1 improves the leakage-free Kaggle test (246.3 cp MAE / 81.9% sign versus
handcrafted 280.4 / 79.0), yet its search leaves are distribution-shifted toward
shallow tactical frontiers. Correlated game rows dominate, rare losing/high-|eval|
positions are sparse, and mates were represented by a bounded scalar. Alpha-beta
amplifies a few bad leaves into a catastrophic root move. Round 10 move 29 and
the failed 25/50/75% classical blends rule out a simple blend or move patch.

## Data pipeline

```
python tools/generate_halfkp_v2.py --pgn training_data/lichess_db_standard_rated_2015-08.pgn --stockfish training_data/stockfish18/stockfish/stockfish-windows-x86-64-avx2.exe --out results/halfkp_v2/fresh_fixed_nodes.npz --games 30000 --rows 50000 --leaf-rows 8000 --workers 8 --nodes 2500
```

This used 30,000 source games, two seeded samples per game, a recorder evaluator
for shallow alpha-beta leaves, one Stockfish thread, 32 MB hash, and exactly
2,500 nodes per label. Invalid/terminal FENs were rejected and FENs deduplicated.
The known 30-position failure cohort was not training data.

**Independent review correction:** the generated artifact gave search leaves a
new group rather than inheriting the source game's group. Exact FEN overlap was
removed, but correlated roots and descendants could cross the 80/10/10 split.
Consequently the fresh validation/test metrics below are provisional and must
not be described as leakage-free. The generator has been corrected for the next
run. This does not weaken the no-ship decision: the independent exact-position
screen already fails catastrophically.

| Stratum | Rows |
| --- | ---: |
| forcing/check exposure | 26,552 |
| tactical/capture/promotion | 19,144 |
| search-produced leaves | 7,233 |
| endgame | 1,311 |
| ordinary | 2,823 |
| **total** | **57,063** |

Splits were 45,856 train, 5,483 validation, and 5,724 test. The fresh test had
4,120 targets at |eval| >=100 cp, 3,211 at >=200 cp, and 200 mate targets.
Provenance, weights, mate flags, and strata are in the NPZ and manifest.

## Objective and training

`tools/train_halfkp_v2.py` fine-tuned v1 at learning rate 0.0003, batch 4,096,
CUDA, seed 20260906, four epochs. The loss is weighted smooth-L1 plus sign/WDL
and a bounded mate margin. Kaggle rows use weight 0.20; fresh rows use
provenance weights 1.0–4.0 and a 1.5 tail multiplier. The selected v2
checkpoint is epoch 4.

| Epoch | Validation MAE | Validation sign | Test MAE | Test sign |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 245.7 | 83.0% | 248.9 | 82.6% |
| 2 | 245.1 | 83.2% | 247.8 | 82.6% |
| 3 | 245.2 | 83.2% | 248.0 | 82.6% |
| 4 | 244.5 | 83.3% | 247.3 | 82.6% |

On the untouched 52,978-row Kaggle test, v1 was 246.3 cp / 81.9%, v2 was
249.2 / 82.6%, and the fixed-mate retry was 250.1 / 82.6%. Fresh-only MAE
improved from v1 244.8 to v2 229.7 and fixed-mate 228.4, but mate MAE moved
from 812.2 to 833.7 and 843.9 cp. Fresh coverage improved without search safety.

## Export and integration

The separately named `weights/halfkp_v2.npz` is loaded only with
`CHESSATHON_HALFKP_V2=1`; production and `CHESSATHON_HALFKP` defaults are
unchanged. Independent review also made the load lazy, so an off v2 flag does
not read or retain the v2 weights. Primary export size is 18,277,625 bytes with median/p99 parity
0.25/0.57 cp. Fixed-mate export is 18,275,602 bytes with 0.26/0.55 cp. All
special-move, null-move, stack, incremental, and quantised tests pass; full
unittest is 46/46.

## Required screens

Equal-depth Stockfish-18 scoring of the exact 13 critical positions:

| Evaluator | Mean loss | Median loss | >=100 cp | >=200 cp | forced-mate failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| handcrafted control | 79.6 | 72 | 4 | 0 | 0 |
| v1 HalfKP | 59.2 | 34 | 4 | 0 | 0 |
| v2 HalfKP | 76.2 | 72 | 5 | 0 | 0 |

Exact 30-position screen:

| Evaluator | Mean loss | Median loss | >=100 cp | >=200 cp | forced-mate failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| handcrafted control | 20.7 | 0 | 3 | 1 | 0 |
| v1 HalfKP | 3355.5 | 2.5 | 3 | 2 | 1 |
| v2 HalfKP | 6656.4 | 18.5 | 5 | 3 | 2 |

V2 failed at R3 move 27 and R10 move 29. A separate timed replay tested the
fixed-mate retry; its internally consistent results were:

| Evaluator | Mean loss | Median loss | >=100 cp | >=200 cp | forced-mate failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| handcrafted control | 31.1 | 0 | 3 | 2 | 0 |
| v1 HalfKP | 6652.4 | 12 | 4 | 3 | 2 |
| fixed-mate retry | 3332.6 | 5 | 3 | 2 | 1 |

The timed shallow replay is not bit-reproducible at its deadline, which is why
v1 also hit R10 in the retry run. The fixed-mate candidate removed R3 but still
made the known R10 forced-mate error. Paired games were therefore deliberately
not run.

## Runtime and quality gates

At 20 fixed 250 ms searches: control 5,074 nodes/s and depth 2.10; v1 10,624
and 2.75; v2 11,235 and 2.95; fixed-mate 11,402 and 2.90. Throughput and depth
pass the runtime gate, but tail safety fails. Ruff passed on touched files,
strict mypy passed for `agent.py`, `engine_core.py`, and `engine_halfkp.py`, and
all 46 tests passed. The diagnostic v2 package is 38,015,899 bytes compressed,
41,430,946 bytes unzipped (39.51 MiB), and imports in 2.60 s opt-in; it is below
50 MB. It did not overwrite `submission.zip` and contains no Stockfish binary.

Raw JSON, histories, checkpoints, exports, and the artifact manifest are under
`results/halfkp_v2/`. Recommendation: keep production and v1 defaults exactly
as-is, do not run games, and use the corpus as a base for a future iteration
with stronger mate/forcing labels and more search-leaf coverage. Require zero
forced-mate regressions before any future game tournament.
