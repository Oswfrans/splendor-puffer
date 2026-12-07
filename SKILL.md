# Splendor-Puffer Autoresearch Skill (Git Ratchet)

Use this procedure to run disciplined autoresearch trials on 2-player **Splendor-Standard-Lite** in `/home/oswin/Projects/makotec/splendor-puffer/`.

## Mutable vs. Immutable Boundary

- **MUTABLE (only files you may edit during trials):**
  - `policy.py` — network architecture (`build_policy`, encoders, residual blocks, entity attention, value/policy heads). Must remain deterministic between `forward_eval` and `forward` (no Dropout/BatchNorm mismatch).
  - `train.py` — PPO hyperparameters, batch/minibatch sizing, LR/entropy schedules, advantage/shaping recipe (start with pure terminal win/loss).
- **IMMUTABLE (never edit during autoresearch):**
  - `env/` (`splendor_cards.h`, `splendor.h`, `binding.c`, `splendor_env.py`, `test_rules.py`)
  - `wrapper.py` (shared action masking + PPO ratio==1 check)
  - `eval.py` (paired seat-swapped dev & holdout evaluator)
  - `runner.py` (hard wall-clock timeout, fresh init, SHA-256 checkpoint hashing, `results.tsv` ledger)

## Rules & Promotion Discipline

1. **Fresh init every trial:** `runner.py` enforces fresh random initialization from `--seed` and hashes both init and end checkpoints into `results.tsv`. Never resume weights across trials.
2. **Baseline variance calibration first:** Run the unchanged baseline across at least 2 training seeds (`--seed 101`, `--seed 202`) to establish baseline winrate and run-to-run variance before mutating anything.
3. **One hypothesis per trial:** Make a focused change to `policy.py` or `train.py`, state the hypothesis, and run `runner.py`.
4. **Paired seat-swapped dev evaluation:** Every deal `d` is played twice (Seat 0 and Seat 1), draws = `0.5`. Track:
   - `wr_greedy` (primary optimization target on dev deals)
   - `paired_delta_vs_base` and `ci_95` (clustered by deal)
   - `wr_random` (sanity floor — must stay high)
   - `cap_rate` (100-round cap rate — reject stalling policies even if winrate inches up)
5. **Git ratchet:**
   - **Keep** if `ci_95_low > 0.0` vs baseline on `GreedyBot`, `wr_random >= max(0.50, baseline_wr_random - 0.05)`, and `cap_rate <= 0.15` (enforced automatically by `runner.py`). Commit the diff to the working branch and update `--baseline-eval`.
   - **Revert** otherwise (`git checkout -- policy.py train.py`) and log `status=revert` in `results.tsv`.
6. **Holdout verdict (finalists only):** Never tune on holdout deals. Once development trials finish, evaluate the frozen baseline and nominated finalist(s) together on untouched holdout deals via `eval.py --split holdout`.

## Commands

```bash
PY=/home/oswin/Projects/makotec/splendor-puffer/.venv/bin/python

# 1. Baseline calibration (repeat with >=2 seeds)
$PY runner.py --trial-id base_s101 --seed 101 --budget-sec 120 --dev-deals 256 --set-baseline

# 2. Challenger trial (after editing policy.py and/or train.py)
$PY runner.py --trial-id cand_entity_s101 --seed 101 --budget-sec 120 --dev-deals 256 \
  --baseline-eval runs/base_s101/eval_dev.json

# 3. Untouched holdout comparison (finalists only)
$PY eval.py --ckpt runs/cand_entity_s101/final.pt \
  --baseline-ckpt runs/base_s101/final.pt \
  --split holdout --num-deals 512 --out runs/holdout_verdict.json
```
