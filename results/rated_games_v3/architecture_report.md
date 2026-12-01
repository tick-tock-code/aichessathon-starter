# Rated-game architecture comparison

Stockfish depth 14. ACPL is restricted to positions with pre-move evaluation within ±300 cp and excludes mate/large-score discontinuities. This makes the comparison about decisions that could still affect the game.

| Side/segment | positions | ACPL | median | SF top-1 | ≥50cp | ≥100cp | ≥200cp | avg think | min clock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ours, all | 652 | 43.7 | 16.0 | 38.8% | 28.2% | 13.5% | 4.0% | 2.84s | 10.3s |
| Opponents, all | 629 | 39.3 | 12.0 | 44.0% | 23.8% | 11.1% | 3.3% | 2.56s | 3.7s |
| Ours, R1-30 | 583 | 43.0 | 17.0 | 38.4% | 29.0% | 13.4% | 3.6% | 2.83s | 12.4s |
| Opponents, R1-30 | 564 | 39.0 | 12.0 | 44.0% | 23.6% | 10.8% | 3.2% | 2.47s | 9.2s |
| Ours, R31-35 | 69 | 49.8 | 9.0 | 42.0% | 21.7% | 14.5% | 7.2% | 2.87s | 10.3s |
| Opponents, R31-35 | 65 | 42.0 | 12.0 | 44.6% | 26.2% | 13.8% | 4.6% | 3.09s | 3.7s |

## Recent games

| Round | Result | Opponent | our ACPL/top-1 | opponent ACPL/top-1 |
|---:|---|---|---:|---:|
| 35 | Loss | e=mc^2 | 55.6/38% | 15.7/57% |
| 34 | Win | Chessify | 17.2/50% | 39.8/25% |
| 33 | Loss | ACESOFSPADES | 63.2/44% | 40.5/53% |
| 32 | Win | MrGreedy | 47.2/54% | 70.7/54% |
| 31 | Loss | Cheeky | 58.0/30% | 34.1/39% |

## Position types

| Position type | our ACPL | opponent ACPL | our ≥100cp | opponent ≥100cp |
|---|---:|---:|---:|---:|
| Forcing move played | 27.2 | 30.3 | 9.5% | 6.5% |
| Quiet move played | 51.1 | 43.6 | 15.3% | 13.3% |
| High complexity (≥30 legal) | 45.7 | 39.6 | 14.6% | 11.8% |
| Low complexity (<20 legal) | 20.9 | 49.8 | 4.4% | 9.1% |
| Middlegame material (phase ≥12) | 46.3 | 37.7 | 14.3% | 11.6% |
| Reduced material (phase <12) | 23.0 | 51.5 | 6.8% | 8.0% |

## Largest avoidable tipping moves

These moved us from no worse than −1.00 to at least −3.00.

| Round | Move | Played | Stockfish | before → after | time |
|---:|---:|---|---|---:|---:|
| 33 | 23 | g7e8 | h2h4 | +2.73 → -5.27 | 1.88s |
| 6 | 8 | c3c4 | h2h4 | +0.60 → -3.38 | 5.74s |
| 35 | 18 | a2a4 | g5f4 | +0.20 → -3.48 | 4.22s |
| 14 | 36 | g7g8 | f5f6 | -0.02 → -3.36 | 3.73s |

## Evaluator isolation on rounds 31-35

All 69 still-competitive positions were replayed from fresh search state with
identical clocks. The pre-strategic evaluator matched Stockfish's top move on
25/69 positions (36.2%); the strategic evaluator matched 26/69 (37.7%). At an
equal Stockfish scoring depth, mean loss versus the best candidate was 53.8 cp
for the old evaluator and 47.3 cp for the strategic evaluator.

The strategic evaluator therefore adds signal, but it also reduced mean search
depth from 3.99 to 3.62 and visited about 30% fewer main-search and quiescence
nodes in the same wall time. The next architectural step is to preserve that
signal while making it incremental/cached, then add selective tactical
extensions. Reverting the entire evaluator is not supported by this sample.

## Architectural interpretation

- Opponents' advantage is concentrated in quiet, high-branching middlegames;
  our forcing-move and reduced-material decisions are already competitive.
- Recent typical move quality did not collapse: median loss improved and top-1
  agreement rose. The regression is a heavier catastrophic tail (>=200 cp),
  which doubled from 3.6% to 7.2% in a small 69-position sample.
- Stronger opponents spend a larger reserve selectively. In round 35, e=mc^2
  averaged 4.86 seconds and used up to 9.64 seconds, versus our 3.69-second
  average and 5.78-second maximum, while still retaining 54 seconds at mate.
- The current time manager chooses its hard allowance from cheap root features
  before search. It cannot fully react when iterative-deepening scores or the
  principal variation become unstable during the search.

Recommended order: fuse/cache evaluation to regain nodes; add score/PV-driven
dynamic time extensions; add SEE-based capture ordering and bounded check,
recapture, and singular extensions; then replace handcrafted evaluation with a
proper incrementally updated, quantised NNUE trained on a much larger labelled
set. Any policy network should initially affect move ordering only, never prune
moves.
