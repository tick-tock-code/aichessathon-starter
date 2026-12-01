# HalfKP v3 tactical guardian experiment

## Decision

**NO-SHIP.** Keep the handcrafted production evaluator. The guardian removed
the known forced-mate failure in the diagnostic position screen, but the
independent paired game gate failed 0-0-10.

## Design

The v3 scalar evaluator remains the primary search. Before search, the v3 mate
head and existing root-forcing signals decide whether the root is critical:

- forced-loss probability at least 0.40; or
- root urgency at least 4.

Ordinary roots receive the normal neural search. Critical roots reserve 35% of
the normal hard allocation for a handcrafted classical search, bounded to
800-1,500 ms. The neural search receives the remainder. The classical guardian
uses continuous iterative deepening (`legacy` stop mode), no tactical-fork
postprocessor, and may overrule only after completing depth three.

An initial 20% reserve failed under four-way replay contention: 669 ms completed
only depth two at R10 move 29, so it correctly refused to overrule and retained
the neural mate blunder. A 35% reserve returned `d3e4` in four of four concurrent
stress repetitions. Because this reserve was selected using the known R10
failure, the 30-position screen is diagnostic rather than untouched evidence.

## Position screens

All candidate moves were scored at equal Stockfish 18 depth 14 against the
Stockfish reference move.

| Cohort | Positions | Mean loss | Median | Maximum | >=100 | >=200 | >=500 | Mate failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact critical | 13 | 102.0 cp | 69 cp | 434 cp | 6 | 1 | 0 | 0 |
| Exact broad | 30 | 35.6 cp | 0 cp | 266 cp | 3 | 2 | 0 | 0 |

The guardian triggered on 4/13 and 9/30 positions and changed the neural move on
4 and 7 positions respectively. At R10 move 29 it changed `e2e4` to `d3e4`.
Raw v3 previously had one forced-mate failure and about 3,348 cp mean loss on
the 30-position cohort.

## Paired real-clock games

Ten games per evaluator used the same five opening FENs with colours reversed,
Stockfish 18 skill 5 at 20 ms/move, and the competition 120 s + 0.5 s clock.
The two arms ran concurrently on separate cores.

| Evaluator | W-D-L | Score | Mean depth | Mean move time |
| --- | ---: | ---: | ---: | ---: |
| Handcrafted control | 5-3-2 | 65% | 5.3 | 2,879 ms |
| V3 neural + guardian | 0-0-10 | 0% | 4.8 | 2,609 ms |

No agent crash, illegal move, or timeout occurred. All guardian losses were by
checkmate. The result shows that a mate-only hand-off cannot contain the v3
network's broader value and strategic errors: most roots stay neural, and the
guardian cannot repair the resulting game trajectory with occasional tactical
overrides.

## Verification

- Direct `agent.get_move` with the opt-in guardian returned `d3e4` at the known
  R10 failure.
- Ruff passed for the touched runtime and experiment files.
- Strict mypy passed for `agent.py`, `engine_core.py`, `engine_halfkp.py`,
  `engine_halfkp_v3.py`, and the replay tool.
- Full unit suite passed: 49/49.
- The arena helper retains four pre-existing strict-mypy errors unrelated to
  the v3 selector; it is Ruff-clean and executed both tournaments successfully.

The implementation remains available only with
`CHESSATHON_HALFKP_V3=1` and `CHESSATHON_HALFKP_V3_VARIANT=guardian`.
Production defaults are unchanged and no submission archive was replaced.
