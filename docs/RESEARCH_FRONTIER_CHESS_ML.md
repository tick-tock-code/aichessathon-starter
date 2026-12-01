# Chess-engine ML research frontier

## Bottom line

There is no untouched broad architecture class waiting to be applied to chess.
Policy/value CNNs, NNUE, transformers, graph neural networks, action-value
models, latent planning, and discrete diffusion have all been studied. The
interesting gap is **learned counterfactual selection**: a compact model that
scores legal moves *and the opponent's most dangerous replies*, and tells an
exact chess search where additional calculation is worth paying for.

For a serious research project, the best bet is a **relational,
move-conditioned recurrent evaluator**. It is not a claim of a wholly novel
primitive; it is a specific, testable combination for which there is no clear
published, established chess-engine recipe.

## What has already been tried

| Family | Core idea | What the evidence says | Research implication |
|---|---|---|---|
| AlphaZero / Lc0 | Policy and value network guide PUCT/MCTS, improved through self-play. | This is the canonical strong neural-engine family. | A useful baseline, not a novel research contribution. |
| NNUE + alpha-beta | A cheaply incrementally updated sparse evaluator sits inside conventional search. | It is the practical CPU design used by modern classical engines. | The right comparison point for any CPU-oriented evaluator. |
| Large transformer policy / action values | Distil engine calculation into a transformer; choose moves without explicit search. | ChessBench reports strong generalisation and high human blitz performance at very large scale. | Demonstrates that planning can be amortised into weights, but is data- and compute-hungry. |
| Transformer with internal/external planning | Train a sequence model on game trajectories, then generate a tree internally or guide MCTS. | Both forms improved chess performance in the reported experiments. | The transition model and planning protocol matter as much as the backbone. |
| Diffusion planning | Denoise a representation of future trajectories rather than predict one move left-to-right. | DiffuSearch reports improved action accuracy and puzzle performance over its baselines. | “Use diffusion for chess” is already taken; a new proposal needs a materially different target. |
| Graph neural network | Treat pieces/squares/relations as a graph rather than an image. | Published chess experiments report better sample efficiency at similar parameter count. | Promising inductive bias, but no longer novel by itself. |
| Human-style models | Predict moves conditional on player skill or style. | Maia-2 models behaviour across skill levels. | Useful for opponent modelling and data diversity, not maximum-strength play alone. |

The caution is important: reported Elo numbers from separate papers are not
directly comparable. They differ in opponent pool, time control, hardware,
training labels and search budget. Treat them as evidence that a direction is
viable, not as a ranking.

## Recommended research hypothesis: a counterfactual relational planner

### The model

Use a sparse relational network with two kinds of learned tokens:

1. **Board tokens**: 64 squares plus state tokens for side to move, castling,
   en-passant and repetition/history.
2. **Move-query tokens**: one token for every *legal* candidate move. It reads
   the origin, destination, moved piece, captured piece, promotion choice, and
   the affected attack/defence rays.

Attention is not unrestricted image-style attention. Give the model explicit
learned relation edges: knight jumps, pawn attacks, slider rays, same file,
same diagonal, king zone, defenders and attackers. The engine still generates
legal moves exactly; the model never has to invent a move.

Run the same small block recurrently for 2–8 "thought steps" (weight tying),
with an adaptive halt head. Early passes produce cheap intuition. Later passes
are reserved for positions where the model predicts a close contest, tactical
instability, or a large predicted regret if it acts immediately.

The output is deliberately richer than policy + scalar value:

| Head | Target | Why it matters |
|---|---|---|
| `Q(s, move)` | Move-conditioned value / multi-PV score | Directly compares legal alternatives instead of inferring their difference from one position value. |
| Reply distribution | Opponent's strongest replies | Makes the evaluator counterfactual: “if I do this, what hurts me?” |
| Multi-horizon value | 0, 1, 2, 4, 8 ply targets | Encourages tactical foresight without demanding that a single value absorb every horizon. |
| Tactical-risk / regret | Difference between shallow choice and strong-search choice | Routes compute to positions likely to contain a cheap-looking blunder. |
| WDL / mate-distance | Win-draw-loss and bounded mate target | Avoids treating all large centipawn scores as equally informative. |
| Halt / compute head | Expected value of another recurrent step or deeper search | Learns allocation, rather than using only hand-tuned time rules. |

### Why this is a real research angle

The individual ingredients have precedent, but their combination attacks the
actual chess failure mode: a position evaluator may say a move is attractive
while failing to represent the opponent's forcing reply. A move-conditioned,
multi-horizon critic makes that reply an explicit prediction target. Recurrence
then gives the network a limited, inspectable form of iterative inference;
the exact alpha-beta or proof-oriented verifier remains the safety net.

This should be described honestly as a **hypothesis**, not as a model family
that nobody has ever considered. Its novelty would have to be established by a
careful literature search at publication time and, more importantly, by an
ablation showing that each part contributes.

## Other frontier bets, ranked

### 1. Recurrent counterfactual relational planner — best overall bet

The proposal above. It has a clean scientific question: *does recurrent,
action-conditioned representation learning improve tactical regret at a fixed
compute budget?* It is also compatible with a conventional engine, so a weak
model does not make the system unusable.

### 2. Neural search controller — best low-risk research project

Keep a conventional evaluator and exact search. Train a small controller to
allocate nodes across root moves, choose extension/reduction strength, and
decide when to invoke a tactical verifier. The label is not “best move”; it is
the realised regret from denying a line more search. This is more likely to
produce an incremental strength gain than replacing evaluation outright.

The difficult part is avoiding a feedback loop where the controller only
imitates the existing search. Train against a much stronger offline oracle and
evaluate on held-out positions with fixed total node budgets.

### 3. Diffusion over *reply sets*, not whole games — high-upside, high-risk

DiffuSearch already establishes diffusion-style implicit chess planning. A
meaningfully different version would denoise a set of plausible opponent
replies plus their tactical continuations, conditioned on a candidate move.
That is a better fit for adversarial chess than generating an entire PV token
by token. It is novel enough to investigate, but much harder to make fast or
to train stably.

### 4. Tablebase-to-midgame compositional curriculum — strongest scientific
baseline for endgames

Train a model first on exact Syzygy WDL/DTZ positions, then progressively add
pieces and longer horizons. Force consistency under legal moves: a winning
state should normally have at least one move to a losing state for the
opponent; a forced draw must preserve a drawing reply. This offers very clean
ground truth and tests whether exact small-game reasoning transfers to normal
chess. It is unlikely to be sufficient alone, but it is excellent pretraining
for a value/verification head.

### 5. Mixture of specialised experts with *learned disagreement* — useful,
but not automatically original

Use tactical, strategic, endgame and opening experts, but make the router
predict both a mixture and disagreement. Search more when expert predictions
conflict. The key experiment is whether disagreement predicts genuine
strong-search regret better than simple score volatility. This is practical;
the novelty rests in the calibration and allocation objective, not MoE itself.

### 6. Pure learned world model / MuZero — intellectually clean, poor first bet

Chess already has an exact and cheap transition function. Learning it throws
away a major advantage unless the latent dynamics supports radically cheaper
planning than legal move generation plus evaluation. MuZero is important
history, but a pure latent-world-model chess project should be framed as basic
research, not the most efficient route to strength.

## What not to call novel

- “A bigger HalfKP NNUE.” It can be valuable engineering, but it remains NNUE.
- “A transformer policy/value network.” Leela and recent transformer work make
  this established.
- “MCTS with a learned policy.” This is AlphaZero.
- “A graph neural chess engine.” Published GNN chess work already exists.
- “Diffusion chess.” DiffuSearch is direct prior art.
- “An LLM that outputs chess moves.” Sequence models have been tested; legality
  and reliable state tracking remain central weaknesses without explicit state.

## A credible experimental programme

### Stage 0 — build the measurement apparatus

Create a fixed corpus of positions split by source and motif: quiet middlegame,
forcing tactical, king attack, endgame, promotions, and positions where a
shallow engine and a strong offline search disagree. Store the legal moves,
offline multi-PV scores, WDL, best reply and a bounded principal variation.

Measure more than top-1 accuracy:

- best-move regret in centipawns and WDL error;
- probability assigned to the strong engine’s top-k moves;
- error specifically on the opponent’s strongest reply;
- calibration of predicted uncertainty versus realised regret;
- strength at equal wall-clock/node budgets;
- compute spent per solved tactical position.

### Stage 1 — cheap architecture ablations

Train equal-size models: flat board transformer, graph/relational transformer,
and relational transformer with move queries. Keep data and labels constant.
If move-conditioned `Q(s,a)` cannot lower tactical regret at fixed parameter
count, stop before adding recurrence or self-play.

### Stage 2 — multi-horizon and recurrence

Add 1/2/4/8-ply and reply targets, then compare 1, 2, 4 and adaptive recurrent
passes at matched inference cost. Check whether more thought steps improve
*hard positions* rather than merely making easy positions more confident.

### Stage 3 — hybrid search

Use the model only for root ordering, extensions, and critical-position
selection inside exact search. Compare against the same search with conventional
ordering. This isolates the model’s value from any unrelated evaluator change.

### Stage 4 — self-play or offline improvement

Only once the supervised version beats its baselines should self-play be used.
Start with policy distillation from the hybrid search, retain a diverse replay
buffer, and regularly test against frozen historical checkpoints to detect
collapse or stylistic overfitting.

## The sharpest first project

Build a **12–30M parameter move-query relational transformer** with a
two-pass, weight-tied core. Train it on multi-PV positions from strong offline
analysis plus exact tablebase positions. First deploy it as a *critic and
compute allocator*, not the sole evaluator.

That project has three good outcomes:

1. It improves search allocation and tactical safety.
2. It shows that move-conditioned multi-horizon learning is not worth its
   compute cost, which is still a decisive result.
3. It becomes the foundation for a search-light engine if its first-pass policy
   and values become strong enough.

## Sources

1. Silver et al., [A general reinforcement learning algorithm that masters
   chess, shogi, and Go through self-play](https://www.science.org/doi/10.1126/science.aar6404), *Science*, 2018.
2. Schrittwieser et al., [Mastering Atari, Go, chess and shogi by planning with
   a learned model](https://www.nature.com/articles/s41586-020-03051-4),
   *Nature*, 2020.
3. Ruoss et al., [Amortized Planning with Large-Scale Transformers: A Case
   Study on Chess](https://arxiv.org/abs/2402.04494), NeurIPS 2024.
4. Schultz et al., [Mastering Board Games by External and Internal Planning
   with Language Models](https://arxiv.org/abs/2412.12119), ICLR 2025.
5. Ye et al., [Implicit Search via Discrete Diffusion: A Study on
   Chess](https://arxiv.org/abs/2502.19805), 2025.
6. Rigaux and Kashima, [Enhancing Chess Reinforcement Learning with Graph
   Representation](https://arxiv.org/abs/2410.23753), 2024.
7. Tang et al., [Maia-2: A Unified Model for Human-AI Alignment in
   Chess](https://arxiv.org/abs/2409.20553), 2024.
8. Chalmers et al., [Evidence of Learned Look-Ahead in a Chess-Playing Neural
   Network](https://arxiv.org/abs/2406.00877), 2024.
9. Carroll and Beel, [Finite Group Equivariant Neural Networks for
   Games](https://arxiv.org/abs/2009.05027), 2020.
