# Next steps: search time, evaluation, and optional assets

This is a working research plan. It is intentionally untracked: do not add it to
Git or `.gitignore` until we decide what belongs in a submission archive.

## Current shipping candidate

The current source default is exactly one coherent setting:

- `long_aggressive` allocation profile;
- guarded completed-iteration time manager;
- LMR `3/2/2`, null-move `3/2`, futility/delta `75/85`; and
- quiescence depth `8`.

Pondering is on by default. It uses one background worker, continuously cycles
through up to three forcing/non-policy opponent replies, and only merges its
transposition/history data when the actual reply exactly matches a prediction.
The foreground search still chooses and verifies its own move. A direct
in-process smoke test confirmed one exact-reply reuse without a crash or stale
move return.

## Current evidence (not a final strength claim)

### Root tactical cross-check (implemented and enabled)

The search now reserves at most 25 ms of its existing hard allocation to compare
the final choice with up to two recent, distinct iterative-deepening choices. It
only vetoes the selected move for a concrete quiet major-piece fork that is at
least 150 cp worse than an alternative. Capturable forking pieces are discounted
by the material cost of exchanging them, preventing geometric false positives.

On the rated round-7 position, the normal 5 s and 12 s searches ended on
`16...Qd7`; the cross-check restored Stockfish's `16...Nd5`, avoiding `17.Nb6`
forking queen and rook. A six-position replay changed no other known diagnostic
choice. An initial broader detector made two false vetoes in a five-game A/B;
Stockfish analysis exposed them and the capturer/exchange test fixed both exact
positions. The final focused replays keep those original moves.

A real-clock 5+5 on/off smoke match against Stockfish skill 5 / 20 ms scored
`+1 =1 -3` in both arms, with no crashes, illegal moves, or flag falls. This is
a safety smoke test, not evidence of an Elo gain. The deeper round-5 `...gxf6`
mating failure remains outside this one-move verifier and still needs king-safety
evaluation or a separately validated threat search.

The small five-game-per-cell time/selectivity ablation was noisy, but its most
useful observation was structural: nearly every move ran to the hard deadline.
The provisional scores against Stockfish skill 5 were:

| Variant | Result | Score |
|---|---:|---:|
| Short / aggressive | 1-2-2 | 40% |
| Short / safe | 0-3-2 | 30% |
| Long / aggressive | 4-0-1 | 80% |
| Long / safe | 0-2-3 | 20% |

Do not select a new competition default from these 20 games. The two long cells
were run concurrently and every cell needs paired, repeated testing. The current
development hypothesis is that aggressive selectivity is useful because it lets
the engine reach tactically meaningful depths despite a coarse evaluator.

### Completed qdepth-8 futility/delta sweep

This was the only qdepth-8 sweep. All entries used the shipping-candidate time
manager and long/aggressive pruning; only the two margins changed. Ten games
per cell versus the same local Stockfish setting, with alternating colours:

| Futility / delta margin | Result | Score |
|---|---:|---:|
| 60 / 70 | 3-3-4 | 45% |
| **75 / 85 (current)** | **4-3-3** | **55%** |
| 90 / 100 | 1-3-6 | 25% |
| 105 / 115 | 3-2-5 | 40% |
| 120 / 130 | 2-5-3 | 45% |
| 135 / 145 | 0-2-8 | 10% |

Interpretation: smaller margins prune more. At the normal depth-1 futility
test, a move is skipped when `static score + margin <= alpha`; increasing the
margin makes skipping harder. Delta margin is the analogous capture filter in
quiescence: increasing it searches more apparently-unpromising captures.
`75/85` won this small screen and is the appropriate current choice, but the
uncertainty of ten-game cells is large.

## First: repair and measure the time manager

### What the current 35cp rule means

At the soft deadline, the current stop condition asks for both:

1. the same best move in at least two completed iterative-deepening depths; and
2. `best_score - second_score >= 35` centipawns (0.35 pawn).

The purpose is sensible: do not stop early when two root moves are effectively
tied. However, normal principal-variation search only gives an exact value for
the best line. Many alternative root moves have a narrow-window *bound*, not an
exact score. The engine now marks that comparison unverified and treats its gap
as zero for early stopping. Exact-root diagnostics also found many real ties,
which points to low evaluator resolution. Result: the current manager almost
always begins another depth and reaches the hard limit before it completes.

### Implementation plan

1. Record, for every iteration: depth, elapsed time, iteration duration,
   completed/aborted status, best move, best score, and root candidate bounds.
   Add focused tests for the accounting.
2. Before beginning depth `d + 1`, estimate its cost from depth `d` (start with a
   conservative growth multiplier calibrated from the telemetry). If the next
   full iteration cannot fit before the hard deadline, return depth `d` rather
   than knowingly start an iteration that will be discarded.
3. At the soft deadline, permit an early stop when the move is stable and no
   alternative has a bound close enough to challenge it. Do not require a fake
   exact second-best score.
4. If one or two alternatives remain plausible, use only a small reserved
   verification budget to re-search those challengers with a full window. This
   certifies a real gap without fully re-searching every legal root move.
5. Re-run the same time/selectivity matrix after the change. Report completed
   depth, aborted-depth rate, hard-limit rate, nodes, and match score. Do not
   change the default profile until this result is repeated on paired starts.

### Experiments to queue

- Fixed-position timing suite: quiet opening, forcing middlegame, tactical
  capture sequence, check/evasion, and pawn endgame. Compare returned move and
  completed depth before/after the manager repair.
- Paired match test: each side plays the same curated FENs with old versus new
  manager, identical selectivity and clock.
- Time allocation sweep before shipping: hold *all* selectivity knobs fixed at
  `3/2/2`, `3/2`, `75/85`, qdepth 8, and vary only time scale.

  1. Screen `0.65x`, `0.80x`, `1.00x`, `1.15x`, `1.30x`: ten games each,
     alternating colours, guarded manager and pondering disabled.
  2. Take the best two scales into a 20-game confirmation each, ideally from
     a fixed, balanced FEN suite when available.
  3. Compare score *and* completed depth, aborted-depth rate, hard-limit rate,
     and clock safety. Choose the lowest scale that is not meaningfully weaker:
     spending surplus time is not a goal in itself.

The 50-game screen should take roughly 45-90 minutes on this machine when run
in a few independent games in parallel; confirmation is a separate overnight
run. The screen is enough to choose a conservative upload candidate, not to
claim a precise Elo gain.

### Follow-up evidence, 4 September

A six-FEN deterministic suite compared 1.0x with 1.6x at a supplied 120 s
clock, with fresh search state and pondering disabled. 1.6x raised the nominal
soft budget to the 5 s cap for five positions, but it did **not** improve a
single completed depth or change a move: start 6, quiet/open centre 5,
forcing mate 8, and rook endgame 11. The guarded search skipped the next
iteration on every nontrivial case, returning useful completed work rather
than spending the extra allocation on an unfinished depth. This explains why
the earlier broad sweep was insensitive to scale.

A very small paired check from two fixed FENs (four games per scale, colours
swapped) was 2-1-1 / 62.5% at 1.0x versus 2-2-0 / 75% at 1.6x. It is
directionally interesting but far too small to select 1.6x. Keep 1.0x as the
shipping default until a proper paired confirmation shows a repeatable gain.

### Seven rated-game timing diagnosis

The first seven downloaded rated games show that blanket instability-based
time extension is unsafe with the current search. Six representative errors
were replayed at 1, 2, 3, 5, 8 and 12 seconds:

- Round 6's `8.c4` corrected to Stockfish's `8.h4` only at 12 seconds.
- Round 7's `16...Qd7` did the opposite: 1-3 seconds chose Stockfish's
  `16...Nd5`, while depth 3+ switched to the fork blunder and kept it through
  12 seconds. At 20-30 seconds it changed again to a rook move, not `...Nd5`.
- Round 5's fatal `34...gxf6` remained unchanged through depth 12 and a
  30-second search.
- Several other positions likewise moved away from Stockfish as depth rose.

Full-window scoring of every root move did not repair round 7, and the safe
pruning profile did not repair rounds 5 or 7. A limited checking-move
quiescence experiment expanded the tree, reduced completed depth and still did
not change either error, so it was reverted.

Conclusion: retain the current 1.0x allocation and low-clock recovery plan, but
do not enable a generic "unstable means longer" rule yet. First add a cheap
material-threat/fork safety check and improve king-safety/threat evaluation.
Then use instability to spend a bounded reserve on cross-checking the current
and previous-depth root choices, rather than blindly trusting the deeper move.

## Re-investigate aggressiveness (after the time-manager repair)

"Aggressive" currently means earlier and stronger late-move reductions, earlier
null-move pruning, smaller futility/delta margins, and quiescence limited to six
plies. "Safe" searches more alternatives, reduces less, delays null pruning,
uses larger pruning margins, and searches quiescence to ten plies.

The long/aggressive result is promising, but five games is not proof. Tune these
knobs independently, rather than retaining one coarse aggressive/safe switch:

1. late-move reduction start depth, move number, and maximum reduction;
2. null-move minimum depth and reduction;
3. futility and delta margins;
4. quiescence depth limit.

Use a staged factorial experiment: first vary one family at a time on the fixed
position suite, then confirm only the best two settings in paired matches. Track
blunders against offline Stockfish analysis, not just win/loss.

## Idea 6: trained NNUE-style evaluator

Status: the inference and incremental-accumulator path exists, but it is
inactive until we create and ship `weights/nnue.npz`.

**Paused 4 September.** The first quick outcome-only candidate trained on
47,018 Lichess positions and loaded correctly (including exact incremental
updates), but failed basic chess sanity checks: it evaluated the initial
position at +169 cp for White and valued a simple extra-white-pawn ending
negatively. It is not a shipping candidate. A colour-mirror augmentation is
the first corrective experiment, but it is deliberately deferred rather than
partially committed while Option 6 is paused.

Required next work before resuming:

1. Finish the mirrored outcome-model ablation and require mirror anti-symmetry,
   material-ordering, and incremental-equality checks before games.
2. Prefer offline engine-evaluated centipawn labels over game outcomes. Keep
   positions and labels split by game for honest validation.
3. Test the model first as a modest blend with the hand evaluator, then as a
   replacement only if it wins a paired A/B without reducing search depth.
4. Copy a model to `weights/nnue.npz` only after passing the above; current
   files under `training_data/` are development artifacts and stay untracked.

#### Proper offline-label experiment, 4 September

An offline-only Stockfish depth-10 pass labelled 9,498 sampled Lichess
positions. Colour/rank mirroring produced 18,996 centipawn-labelled rows; the
compact 128-hidden-unit model trained for 20 epochs and exported to an 89 KB
candidate. It should **not** be shipped: although its start score is close to
zero and incremental updates equal a full rebuild, it fails material ordering
(a lone white rook and an extra-white-pawn test both scored negatively).

Likely repair path: add the existing hand evaluation as an explicit residual
or blend, include material-imbalanced/endgame positions in the labelled data,
and add side-to-move/castling/en-passant features before retraining. Require
the material suite and held-out Stockfish correlation before any engine A/B.

### Option 6 repair plan (before any further A/B)

Do not train the network to replace basic chess knowledge. Train a bounded
residual instead:

`final score = trusted hand evaluation + clamp(neural residual, -200, +200 cp)`.

The supervised target is therefore `offline Stockfish score - hand-evaluator
score`, not Stockfish's total score. This preserves material ordering even in
positions outside the training distribution. Add side to move, castling rights,
en-passant and coarse phase features; sample material-imbalanced/endgame as
well as middlegame positions; split validation by whole game; and use colour
mirrors with negated labels. Gates are: material and mirror sanity, incremental
equals full evaluation, held-out Stockfish correlation, candidate-move ranking,
and no completed-depth regression. Only then carry NNUE accumulators through
alpha-beta recursion and A/B residual caps of 100 cp and 200 cp.

Plan:

1. Build a legal-position dataset from public Lichess standard games; deduplicate
   by FEN and hold out players/games for validation.
2. Generate offline targets with local Stockfish (permitted for training and
   analysis, never shipped or invoked by the submitted agent). Include a mix of
   shallow and deeper annotations and a bounded centipawn target.
3. Train a small feature-based NNUE-compatible model matching the shipped
   `feature_weights[768, hidden]` format. Begin small enough to keep import,
   inference, and archive size safe.
4. Validate correlation with holdout Stockfish scores, move-ranking accuracy on
   tactical positions, and incremental-vs-full evaluator equivalence.
5. Run an A/B match with identical search/time/selectivity. Keep the model only
   if it improves paired score and does not reduce completed depth excessively.

Priority: high. Exact-root diagnostics found frequent tied scores in quiet
positions; a learned evaluator is the direct remedy.

## Idea 8: learned policy for move ordering

Status: ONNX inference is implemented but inactive until we create and ship
`weights/policy.onnx`.

Plan:

1. Reuse legal positions, with policy labels from strong offline analysis
   (top moves and/or search visit-like targets).
2. Train a compact CPU ONNX policy using the repository's documented 20,480
   move-index convention. Verify exported model input/output shapes locally.
3. Use it only to order root/early moves, never as an unquestioned move chooser.
4. Measure time spent in inference, nodes-to-depth, first-move cutoffs, and
   paired match score against the same evaluator.

Priority: medium, after idea 6. It helps alpha-beta find good moves sooner, but
it cannot correct a position evaluator that calls different moves equal.

## Idea 7: opening book and tablebase assets

Status:

- The compact `weights/endgames.pgn` Syzygy-derived three-piece data is shipped
  and active.
- Native Syzygy lookup is implemented but inactive: no `weights/syzygy/` files
  have been added.
- Polyglot opening-book lookup is implemented but inactive: no
  `weights/opening.bin` has been created.

Plan:

1. Validate that the current three-piece export contains only legal, correctly
   keyed moves; add representative regression positions.
2. Evaluate archive size and practical coverage before adding selected native
   Syzygy files. Do not add a broad tablebase bundle blindly.
3. Build a small team-created opening book from permitted public game data;
   test it against the competition's curated-opening start positions only after
   we can simulate comparable starts locally.

## Idea 9: pondering

Status: implemented but **off by default** after the frozen 5 September rules.
The competition process is suspended while the opponent thinks, so no ponder
portfolio can make progress. Starting a worker only creates brief contention
when the process resumes. The old implementation remains available for local
experiments with `CHESSATHON_PONDER=1`, but it must not be enabled in the next
submission.

Plan:

No competition experiment remains: keep it disabled unless the rules change.

## Frozen-rule and 28-game update, 5 September

The canonical documentation now gives a 90-second init budget, ten uploads per
day, a 600-ply draw, and suspends the agent during the opponent's move. The
120s+0.5s clock, one active core, 2 GB memory, no network and 50 MB expanded zip
limit remain.

All 28 public PGNs were downloaded and every one of our 966 moves was compared
with an equal-root Stockfish depth-12 analysis. Day-one versus day-two capped
average centipawn loss was 45.6 versus 47.9; exact-best agreement was 47.4%
versus 41.0%. The later results are worse, but move quality did not collapse
after the tactical-verifier upload. The verifier did not reject a move in any
of eleven pivotal fresh replays, so it does not explain the losing streak.

Losses average 67.0 capped cp per move, versus 31.2 in wins and 32.5 in draws.
Six losses threw away positions that had been roughly equal or clearly better:
round 10 (`Qb4`, `Ne7+`), round 12 (`Re4`, then `Re3` into mate), round 13
(several errors from about +5), round 14 (`Kg8`), round 22 (`gxf4`), and round
25 (`f4`, `Qf3`). Recent additional failures include round 16's weakening
`...g5`, round 27's `...Bc8`/`...Bd7`, and round 28's `d4`/`Nxd4`/`e5`.

A 3/5/8/12-second replay of seven pivotal positions fixed none of the persistent
errors. More time retained `gxf4`, `f4`, `Qf3`, `Nxd4` and `e5`; extra depth
changed round 16 from a better queen move back to `...g5`. Do not increase the
default time scale to address these blunders.

The primary strength project is evaluation, not time management. The current
hand evaluator knows material, piece-square tables, bishop pair and passed
pawns, but has no king safety, pawn shield/open-file danger, mobility, piece
safety or coordinated threats. Prioritise a bounded Stockfish-labelled residual
NNUE over the trusted hand score, using the 28 rated games only as holdout tests.
In parallel, test narrowly bounded horizon protection for quiet checks and
major threats; do not broadly add all checks to quiescence because the earlier
experiment reduced completed depth. Require lower blunder loss on this fixed
suite, preserved material/mirror tests, and a paired match gain before shipping.

### Rejected: clearing history every move

A persistent-state replay isolated round 27's reproduced `...Bd7` error to the
cross-move history heuristic: clearing history prevented that particular move,
while clearing only the transposition table or killers did not. The tempting
fix was implemented and tested, but it failed the broader match gate. In a
paired two-game confirmation against Stockfish skill 5, history-reset-on lost
both colours while the unchanged persistent-history engine won both colours.
The earlier five-game telemetry also showed no clock-safety problem. Therefore
retain cross-move history: the local cure overfits one failure and removes
useful ordering knowledge elsewhere. Revisit only as bounded ageing/decay, and
only after the evaluator is improved; do not ship a full per-move reset.

### 5 September evaluator experiment and next upload

Implemented a Numba-compiled strategic layer adding king shelter, doubled and
isolated pawn penalties, rook open-file bonuses, and bounded pseudo-mobility.
The candidate preserves colour symmetry and adds effectively no measured
per-evaluation cost after sharing the existing board encoding.

Five-game real-clock Stockfish skill-5 arms produced: control 0-3-2 (30%),
quiet checks 1-1-3 (30%), 90% history ageing 1-1-3 (30%), combined 2-0-3
(40%), and strategic evaluator only 3-0-2 (60%). Quiet checks reduced mean
completed depth from 5.2 to 4.5 and increased deadline aborts, so they are not
shipping. History ageing showed no gain and is also excluded.

On eleven selected rated-game failures, equal-depth Stockfish scoring reduced
mean loss from 164.6 cp for control to 88.6 cp for evaluator-only. The combined
candidate reached 56.2 cp but failed its broader match gate. On thirty evenly
sampled ordinary rated positions, evaluator-only improved mean loss modestly
from 27.9 to 25.1 cp. This is enough for a cautious upload, not enough to treat
the weights as fully tuned. Component ablations showed king shelter was the
strongest isolated term on ordinary positions (18.0 cp), but king-only then
scored 0-2-3 (20%) in its real-clock match. All four terms are complementary
over complete games and remain the selected configuration. Commits `1b37fbe`
and `facf25f` together reproduce the suggested next submission.

The residual NNUE pipeline was corrected to train on Stockfish-minus-hand-score
targets with paired mirror rows kept in the same split. Held-out MAE improved
from 157.6 to 152.0 cp and sign agreement from 74.0% to 76.4%, but runtime was
3.6 times slower and the candidate selected a forced-mate blunder in round 27.
Do not ship `nnue_residual_candidate.npz`. Future neural work requires true
incremental accumulator integration and a materially larger, deeper-labelled
dataset before another game test.

## Recommended order

1. Time-manager instrumentation and completed-iteration guard.
2. Paired repeat of the time/selectivity experiment, including aggression tuning.
3. Train and test idea 6 (NNUE evaluator).
4. Add/test idea 8 (policy ordering).
5. Expand idea 7 assets deliberately.
6. Keep idea 9 disabled under the frozen suspended-process rule.

## Background benchmark schedule (two-hour budget)

All games use the same local Stockfish 18 skill-5 / 20ms setting, the real
120s+0.5s agent clock, and no opening suite. Each setting runs ten games with
alternating colours. Local games are independent processes; run at most eight
at once, never add threads to the submitted agent.

### Gate A: time-manager A/B (20 games, about 20-30 minutes wall time)

Run these two settings concurrently, ten games each. Keep the long time scale
and aggressive selectivity fixed.

| Label | Manager | Time scale | Selectivity |
|---|---|---:|---|
| `legacy-long-aggressive` | current manager | 1.0 | aggressive |
| `guarded-long-aggressive` | iteration guard + bound verification | 1.0 | aggressive |

Pass criteria: no illegal/crashed/flagged game; a materially lower aborted-depth
rate; and no meaningful paired-score regression. If guarded loses clearly or
has clock-safety faults, revert it and do not run the later tuning grid with it.

### Gate B: aggressiveness exploration (80 games, about 25-40 minutes)

Only if Gate A passes. Run the eight settings below concurrently, ten games per
setting, all using the winning manager and time scale 1.0.

| Label | Single family being changed from aggressive baseline |
|---|---|
| `baseline` | LMR 3/2/2, null 3/2, futility/delta 75/85, qdepth 6 |
| `lmr-later` | start late-move reduction at move 4 instead of move 2 |
| `lmr-earlier` | start late-move reduction at move 1 instead of move 2 |
| `null-later` | null move starts at depth 4 instead of depth 3 |
| `null-stronger` | null-move reduction 3 instead of 2 |
| `futility-tighter` | futility/delta 55/65 (more pruning) |
| `futility-looser` | futility/delta 100/110 (less pruning) |
| `qdepth-8` | quiescence limit 8 instead of 6 |

This needs per-knob local overrides in the arena runner; do not merge any
winner into the default merely from this screening pass.

### Gate C: confirmation (30 games, about 20-30 minutes)

Run the baseline and the two strongest Gate-B candidates concurrently, ten games
each. Prefer matched FEN pairs when an opening suite is available. Choose a new
development setting only when the same candidate has both a score advantage and
no adverse clock/aborted-depth behaviour.

### Time accounting

Expected total is roughly 65-100 minutes of game time, plus 15-30 minutes for
startup, log aggregation, and any rerun after a failure. That fits a two-hour
background window on eight physical cores. Results from only ten games per
setting are triage, not an Elo claim; retain raw metrics and repeat finalists
later with curated paired openings.

## Strategic evaluator coefficient screen (6 September 2026)

The submitted evaluator was screened against isolated and combined coefficient
changes on 11 known blunder positions plus 30 evenly sampled ordinary rated
positions, using Stockfish depth-14 loss as the offline measure. Preserve the
mobility terms: removing them produced a catastrophic forced-mate miss. The only
combination that improved both position sets used half-strength doubled/isolated
pawn penalties, stronger king shelter, and material-phase tapering.

That finalist was then tested for ten real-clock games against the same Stockfish
18 skill-5 / 20 ms reference alongside ten games from the submitted evaluator.
Both scored exactly 40%. Submitted: +2 =4 -4, mean depth 5.2 and 2253 ms/move.
Candidate: +3 =2 -5, mean depth 5.4 and 2513 ms/move. Because the candidate spent
more time and searched slightly deeper without improving the match score, it was
rejected. Keep the submitted strategic weights. The raw files are
`results/tuning_final_current_*` and `results/tuning_final_candidate_*`.

If evaluator tuning is revisited, use paired curated opening positions and at
least 50-100 games per finalist. Prefer adding missing chess knowledge with a
clear hypothesis over further hand-tuning this small, correlated coefficient
set from noisy ten-game matches.

## Rounds 36-37 and critical-time experiment (6 September 2026)

Treat rounds 36-37 as a separate newest cohort. At Stockfish depth 16 our ACPL
was 29.9 in round 36 and 19.1 in round 37, with no move at or above 200 cp loss.
The main remaining inaccuracies were 18...Nbd7 (199 cp), 25...Rd6 (129 cp),
46...gxf4 (106 cp), 12.Nf4 (140 cp), and 15.Nd5 (118 cp). Both games were wins,
but their clean median play still contains a tactical tail worth addressing.

An A/B-gated critical-time reserve is implemented behind
`CHESSATHON_CRITICAL_TIME=1`. The normal hard budget is unchanged. Forcing root
positions, principal-variation changes, 80+ cp iteration swings, and aspiration
failures may unlock a clock-safe ceiling of 2.4 times the soft budget. A close
root score only counts when all root scores were explicitly verified, because
ordinary PVS challenger values are bounds rather than comparable exact scores.

On all 77 positions from rounds 36-37, the refined candidate changed average
Stockfish loss from 39.6 to 38.3 cp, mean completed depth from 4.35 to 4.69, and
mean time from 2.58 to 3.54 seconds. On nine older high-loss positions it changed
mean loss from 308.9 to 290.9 cp, but did not eliminate the worst tactical misses.
This is weak positive evidence, not enough to enable it in the default submission.
Next test: paired games from multiple curated opening FENs, then activate only if
the tactical tail improves without materially reducing end-of-game clock safety.
A stricter variant that counted PV changes only at depth four or later regressed
to 46.1 cp on the same cohort and was reverted; shallow PV churn contained useful
warning information despite triggering frequently.

## Proper NNUE and policy work

The current submission does not contain `weights/nnue.npz` or
`weights/policy.onnx`; therefore neither learned component is active. The current
NNUE class is only a 768-piece-square -> 128 accumulator -> scalar prototype.
Its previously trained residual candidate was rejected and was never packaged.

Replace it with a genuinely incrementally updated HalfKP-style evaluator:

1. Use perspective-king x piece-type/colour x piece-square sparse features
   (40,960 inputs) into a shared 256-wide int16 feature transformer (~21 MB).
2. Maintain white-king and black-king accumulators through every search push/pop;
   rebuild only after a king move. Never reconstruct NumPy accumulators at leaves.
3. Concatenate the side-to-move and opponent 256-vectors, then use small
   512->32->32->1 quantised layers. Fuse inference in Numba.
4. Train on far more than the current 18,996 mirrored rows: sample hundreds of
   thousands to millions of positions, label offline with fixed-node Stockfish,
   split by source game, include WDL plus bounded centipawn targets, and keep
   mirrored pairs in the same split.
5. Gate on held-out calibration, fixed-position move quality, nodes/second,
   tactical tail, and finally paired games. More parameters alone do not help.

A policy should be a separate move-ordering model, not the final move chooser.
Encode side-to-move-oriented piece planes plus castling and en-passant state; the
current 12-plane prototype omits that state. A compact 6-10 block residual CNN
with 64 channels and a 4,672-logit AlphaZero-style move head is sufficient. Train
with Stockfish MultiPV soft targets and/or strong-game moves. Call it at the root
and perhaps ply one only, cache its logits, and use them to order moves; alpha-beta
must remain free to override the policy. This can increase effective depth by
causing earlier cutoffs, while a value NNUE improves leaf scoring. Benchmark each
alone before testing the combination.
