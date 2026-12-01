# Genuine incremental HalfKP NNUE: approval plan

## Verified inputs and machine

- Local Lichess source: 2,621,861 rated games in a 2.686 GB PGN.
- Existing labelled pilot: only 18,996 mirrored positions; too small for this model.
- Extracted Kaggle CSV: 1,091,078 rows from 16,643 Lichess games. It contains
  981,566 centipawn rows and 109,512 mate rows from Stockfish 15.1.
- Machine: 16 logical processors, RTX 3060 Laptop GPU (6 GB), about 112 GB free.
- The default Pixi PyTorch remains CPU-only. A separate `train-cuda` environment
  now has PyTorch 2.13.0+cu130 and sees the RTX 3060 correctly; it cannot enter
  the submission archive.

## Architecture now scaffolded

The model is `HalfKP-256x2-32-32-1` with 10,503,777 trainable parameters.

- 40,960 king-relative sparse inputs: 64 oriented king squares x 10 relative
  non-king piece planes x 64 oriented piece squares.
- One shared 256-wide feature transformer.
- Separate White-king and Black-king accumulators.
- Side-to-move ordered concatenation: 256 + 256 -> 32 -> 32 -> centipawn value.
- Clipped activations chosen for later deterministic integer quantisation.
- Expected quantised feature table size: about 21 MB as int16.

`engine_halfkp.py` is the single source of truth for training and runtime feature
indices. Its incremental transformer handles ordinary moves, captures, en
passant, promotions, and castling by vector deltas. Only the perspective whose
king moves is rebuilt. Tests compare every incremental update with a full rebuild.

The training loop in `tools/train_halfkp.py` supports NPZ shards, game-level
train/validation/test splits, sparse optimiser updates, combined Stockfish-value
and optional game-result loss, per-epoch checkpoints, resume, validation MAE,
sign accuracy, and a final untouched test split. It deliberately does not export
submission weights until quantised inference parity exists.

## Proposed data strategy

### Stage 0: audit the Kaggle CSV

The archive is extracted in the untracked training-data directory. Its audit found:

1. Scores are from the side-to-move perspective; mates have a separate distance.
2. Depth 245 is a mate sentinel and depth 0 occurs at terminal leaves. Terminal
   positions are excluded because search handles them exactly.
3. Median ordinary analysis depth is 23 (10th percentile 21, 90th percentile 37).
4. Game identifiers permit leakage-free splits. A game has 61 positions at the
   median and 110 at the 90th percentile, so rows are strongly correlated.
5. On 199 random non-terminal score rows, fresh Stockfish 18 depth-16 analysis
   agreed in sign 99.0%; absolute disagreement was 15 cp median, 55.7 cp mean,
   and 133 cp at the 90th percentile. This is suitable pretraining data.

Reject malformed rows. Canonicalise FENs. If no game identifier exists, group
nearby/duplicate records and reserve a separate test set sourced from our PGN.

### Stage 1: small end-to-end pilot

- 50,000 audited Kaggle positions.
- Three epochs, initially on CPU.
- Build HalfKP shards, train, checkpoint, and verify learning curves.

This training-pipeline gate completed successfully. Conversion took about 34 seconds. The
three-epoch normalized CPU run improved validation MAE from 347 to 329 cp and
sign accuracy from 71.1% to 74.5%. Its untouched test result was 359 cp / 68.6%,
still below the handcrafted evaluator's 255 cp / 75.3% on the same split. This
is a learning-curve and plumbing result, not a strength failure: 45.5k training
rows are sparse coverage for 10.5M king-relative parameters.

Quantised export and the live search accumulator stack remain later gates. The
shared feature code already supports exact incremental updates, but the current
agent does not call it during alpha-beta search and no neural weights ship yet.

### Stage 2: trustworthy calibration set

- Sample 25,000 positions from distinct local PGN games, stratified across
  opening/middlegame/endgame and evaluation difficulty.
- Label with the installed Stockfish using a fixed node budget and eight workers.
- Keep this dataset independent of Kaggle for calibration and testing.
- Measure Kaggle-label bias against fresh Stockfish labels before full training.

### Stage 3: full value training

- Pretrain on the audited ~1.09M Kaggle rows after terminal filtering.
- Fine-tune on 100,000-250,000 consistently fixed-node Stockfish labels sampled
  from the local 2.62M-game PGN.
- Use game-level 90/5/5 splits; never place positions from one source game in
  multiple splits.
- Compare direct Stockfish targets with a residual-over-hand-evaluator target.
  Do not assume residual is better merely because the earlier prototype used it.

## Required gates before game testing

1. Incremental feature updates exactly match rebuilds across long random legal
   walks and special-move fixtures.
2. Quantised versus float evaluation: median absolute difference <= 5 cp and
   99th percentile <= 25 cp on the untouched set.
3. Better held-out MAE and sign accuracy than the current handcrafted evaluator.
4. No material regression on mate/tactical fixtures or the rated-game blunder set.
5. Runtime nodes/second at least 70% of the current evaluator and no more than
   0.5 average completed-depth loss at the same clock.
6. Better Stockfish move loss on the unbiased rated-position suite, including
   fewer 100+ and 200+ cp tail errors—not merely a better mean.

## Game-testing ladder

1. Ten paired games from five opening FENs as a crash/clock screen.
2. Twenty paired games: current evaluator versus value NNUE against the same
   Stockfish setting.
3. If positive, at least 50 paired games over a broader opening suite.
4. Test critical-time reserve off and on only after selecting the evaluator.

No trained model becomes the default from validation loss alone. The existing
hand evaluator remains the fallback, and the submission archive is rebuilt only
after the full gate passes.

## Estimated resource envelope

- Full Kaggle conversion: roughly 10-15 minutes and well below 0.3 GB processed data.
- 25k fresh labels: roughly 20-60 minutes, depending on the chosen node budget.
- 100k-250k fine-tune labels: roughly 1-4 hours.
- GPU batch 4,096 uses only 406 MB allocated VRAM and completed 50k pilot epochs
  in 3.8-4.5 seconds. Projected full epochs are roughly two minutes, so allow
  20-30 minutes for the initial ten-epoch pretrain including validation/startup.
  CPU remains a deterministic fallback.
- Float checkpoints may be 100+ MB because optimizer state is included; only the
  approximately 21 MB quantised inference weights would ship.

## Approval boundary

The download, audit, conversion pilot, and 50k training pilot were completed
before approval. The approved scope covered full conversion and a ten-epoch GPU
pretrain at batch 4,096 and learning rate 0.004, followed by review of its
learning curve and untouched-game split. Quantised search integration and the
25k fixed-node calibration set remain outside that approval.

## Approved full-pretraining result (6 September 2026)

- Converted 1,086,145 usable positions into 11 compressed shards (15,147,521
  bytes); 4,933 terminal or invalid rows were excluded.
- Leakage-free split: 981,916 train, 51,251 validation, and 52,978 test rows.
- Trained ten CUDA epochs at batch 4,096 and initial learning rate 0.004 with
  cosine decay. Peak allocated GPU memory was 533 MB.
- Validation MAE improved from 261.6 cp at epoch 1 to 243.1 cp at the selected
  epoch-6 checkpoint; its validation sign accuracy was 82.7%.
- Selected checkpoint on the untouched test split: 246.3 cp MAE and 81.9% sign
  accuracy.
- Handcrafted evaluator on the identical 52,978-row test split: 280.4 cp MAE,
  119.0 cp median absolute error, and 79.0% sign accuracy.
- Therefore the selected float NNUE improves mean absolute error by 34.1 cp
  (12.2%) and sign accuracy by 2.9 percentage points. This passes the first
  value-quality gate, but it is not yet quantised or connected to live search.

The approved run stops here. Quantisation parity, incremental search-stack
integration, runtime/NPS tests, Stockfish move-loss tests, and paired games still
require a separate implementation and test decision.

## Integration outcome (6 September 2026)

The subsequent integration was completed and tested. Compact parity, search
stack correctness, package size, import time, held-out value accuracy, and the
minimum runtime threshold passed. The game-strength gate failed: handcrafted
control scored 80% and HalfKP scored 30% in matched ten-game arms against
Stockfish 18 skill 5. A separate 30-position screen exposed a forced-mate tail
error despite good median loss. Neural/classical blends reduced depth and were
also rejected. Keep `CHESSATHON_HALFKP` disabled and use
`results/halfkp/INTEGRATION_REPORT.md` for the complete evidence and next steps.

## V2 experiment outcome (6 September 2026)

The v2 experiment generated 57,063 fresh fixed-2,500-node Stockfish-18 labels
from 30,000 PGN games, including 7,233 search-produced leaves and explicit
forcing/tactical strata. Weighted smooth-L1 + sign + mate-margin fine-tuning
from v1 improved fresh-test MAE from 244.8 to 229.7 cp and preserved compact
parity (0.25 cp median / 0.57 cp p99), but worsened the untouched Kaggle test
to 249.2 cp and produced two forced-mate failures on the exact 30-position
screen (v1 had one). A fixed-extreme-mate retry reduced that to one but still
failed the gate. Do not run paired games or enable v2 by default. Full evidence
and raw artifacts are in `results/halfkp_v2/EXPERIMENT_REPORT.md`.
