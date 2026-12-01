# Rounds 36-37: move quality and architecture implications

Stockfish was used offline at depth 16 for move-loss statistics and depth 20
for principal variations. These two rounds are reported separately from rounds
31-35 because they are the newest games.

| Round | Result | Our ACPL | Median loss | Exact SF moves | 100+ cp | 200+ cp |
|---|---|---:|---:|---:|---:|---:|
| 36, black vs Snake | win | 29.9 | 9 | 27/61 | 4 | 0 |
| 37, white vs The Italian | win | 19.1 | 0 | 10/16 | 2 | 0 |

The largest remaining misses were:

- R36 18...Nbd7: about 1.6-2.0 pawns worse than 18...Bd7. The passive
  development gave White time to coordinate; Stockfish preserved the large
  black advantage with active development.
- R36 25...Rd6: about 1.3-1.8 pawns worse than 25...Ne4. The engine preferred a
  passive rook placement over a central knight outpost with concrete follow-up.
- R36 46...gxf4: about one pawn worse than 46...Ne6. The immediate structural
  commitment allowed White to simplify the position.
- R37 12.Nf4: about 1.4 pawns worse than 12.h5 or 12.g4. The engine missed the
  value of preserving the direct kingside attack.
- R37 15.Ncd5: about 1.2 pawns worse than 15.Rxh5 or 15.Nxh5. This is a
  compensation/initiative choice: the forcing attack was stronger than the
  visually natural centralisation.

The common theme is not one missing hand-written rule. It is valuation of
initiative, king attack, and active piece placement over superficially safe or
positional moves. A learned value model can improve the leaf score, while a
learned policy can place forcing candidates earlier and buy effective depth.

## Critical-time A/B

The candidate keeps the existing soft/hard budget and unlocks a clock-safe
reserve only after forcing root signals, PV changes, 80+ cp iteration swings,
or aspiration failures. It is disabled by default and can be enabled locally
with `CHESSATHON_CRITICAL_TIME=1`.

| Cohort | Control SF loss | Candidate SF loss | Control time | Candidate time | Control depth | Candidate depth |
|---|---:|---:|---:|---:|---:|---:|
| All 77 R36-37 positions | 39.6 cp | 38.3 cp | 2.58 s | 3.54 s | 4.35 | 4.69 |
| 13 high-loss R36-37 positions (broad first screen) | 70.2 cp | 57.5 cp | 3.01 s | 4.01 s | 3.69 | 4.23 |
| Nine older high-loss positions | 308.9 cp | 290.9 cp | mixed | mixed | mixed | mixed |

The reserve improves some hard positions but does not repair the worst tactical
tail and costs close to a second per move when triggered. Keep it experimental
until it wins a paired multi-opening game test and passes clock-safety checks.
A stricter depth-four-only PV-change trigger scored 46.1 cp on the same cohort
and was rejected, so the tested 38.3 cp version remains the experimental candidate.

## Recommended architecture order

1. Build a properly incremental HalfKP-style value NNUE and train it on a much
   larger Stockfish-labelled dataset.
2. Build a compact root-only policy trained on Stockfish MultiPV soft targets;
   use it for ordering, never as an unchecked move selector.
3. Benchmark value-only, policy-only, and combined variants on the same held-out
   positions and paired opening games.
4. Re-test the critical-time reserve with the winning evaluator. Better leaf
   scores may make extra depth substantially more valuable than it is now.
