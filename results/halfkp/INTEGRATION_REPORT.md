# HalfKP integration report — 6 September 2026

## Decision

The genuinely incremental HalfKP evaluator is fully integrated behind
`CHESSATHON_HALFKP=1`, but it must remain disabled by default. It passes
quantisation, correctness, size, import, value-error, and minimum runtime gates;
it fails the paired game-strength and tactical-tail gates.

## Model and export

- Architecture: HalfKP-256x2-32-32-1, trained by this team.
- Selected checkpoint: epoch 6.
- Compact weights: 18,273,656 bytes.
- Float-versus-compact parity on 10,000 held-out rows: 0.25 cp median absolute
  error, 0.56 cp p99, and 1.28 cp maximum.
- Held-out 52,978-row value test: 246.3 cp MAE / 81.9% sign accuracy versus
  280.4 cp / 79.0% for the handcrafted evaluator.

## Incremental integration

Search now detects a stateful evaluator, builds both king-perspective
accumulators once at the root, and synchronises them with every recursive move,
null move, and pop. Ordinary moves use vector deltas; a king move rebuilds only
that king's perspective. A tracking evaluator test asserts exact board/stack
synchronisation through alpha-beta, and a 24-ply test compares shipped-model
incremental predictions with full rebuilds.

All 46 unit tests pass, Ruff passes, and strict mypy passes for the integration
files.

## Position tests

On 13 critical positions from rounds 36–37 at recorded clocks, HalfKP reached
mean depth 5.15 versus 4.15 for the handcrafted evaluator. Equal-depth
Stockfish-18 scoring gave mean loss 54.7 versus 62.2 cp and median loss 34 versus
60 cp. HalfKP selected the best scored candidate 4 times versus 1 for control.

On the broader fixed 30-position set, however, pure HalfKP selected a forced-mate
loss in round 10 move 29. Its median candidate loss was only 11 cp and it selected
the best candidate 14 times, but the mate error raised mean loss to 3,327.9 cp,
versus 29.5 cp and no mate loss for control. This is the decisive tail failure.

Classical/neural blends at 25%, 50%, and 75% neural weight were also rejected.
The added classical evaluation reduced completed depth and every blend produced
two forced-mate tail errors on the 30-position screen.

## Paired game gate

Ten games per evaluator used the same five opening FENs with colours reversed,
Stockfish 18 skill 5 at 20 ms/move, and the real 120 s + 0.5 s clock.

| Evaluator | W-D-L | Score | Mean depth | Mean time | Nodes + qnodes / move |
| --- | ---: | ---: | ---: | ---: | ---: |
| Handcrafted control | 7-2-1 | 80% | 5.5 | 2,419 ms | 15,014 |
| HalfKP | 1-4-5 | 30% | 5.1 | 2,640 ms | 14,398 |

HalfKP achieved about 88% of control's aggregate node throughput and lost 0.4
completed ply on average, narrowly passing the minimum runtime gate. It still
lost the game comparison by 50 percentage points. There were no crashes,
illegal moves, or flags in either arm.

## Package validation

The diagnostic candidate archive is 19,614,228 bytes compressed and 22,932,480
bytes unzipped. Import took 4.17 seconds against the 90-second allowance. The
archive was extracted and the opt-in HalfKP agent completed two smoke games.
This is not the shipping archive; the production default remains the handcrafted
evaluator.

## What the result means

Average value-label accuracy is not enough for a search evaluator. The training
set is dominated by correlated ordinary game positions, while rare forced lines
have enormous practical cost. Alpha-beta then amplifies a small number of badly
calibrated leaf values. The next neural attempt should use fresh fixed-budget
Stockfish labels, tactical and losing-position oversampling, mate-aware targets,
and training against search-produced leaf positions. It should be screened on
tail loss before any further game tournament.
