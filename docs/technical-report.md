# Mastering 2-Player Splendor on CPU with PufferLib Ocean and AlphaZero Expert Iteration

**Official Space Cowboys 2-Player Rules (`337` obs / `76` actions, `PAY_GOLD` + `PICK_NOBLE`) · 100% CPU (AMD Ryzen AI Max+ 395, 8 PyTorch threads) · Commit `85d83e5`**

| **90.62%** | **88.67%** | **4.82M / s** |
| :--- | :--- | :--- |
| `G10 + Neural-PUCT(128)` vs `MctsBot(512)` (draws = 0.5) | `G10 + Neural-PUCT(128)` vs `MctsBot(1024)` (draws = 0.5) | Raw C99 PufferLib Ocean transitions/s |
| `95% CI [85.33%, 95.92%]` · 64 deals (128 games) | `95% CI [82.90%, 94.44%]` · 64 deals (128 games) | `4.91M` games/min vs `GreedyBot` (`0` gcc warnings) |

> **Rule-Variant Separation:** All headline numbers above—and all Section 1, 2, and 6 results unless explicitly labeled otherwise—are measured strictly on **Official Space Cowboys 2-Player Splendor (`337` obs / `76` actions)** with explicit `PAY_GOLD` and `PICK_NOBLE` sub-steps (`0.00%` turn-cap rate across all 3,584 `G10` holdout games). Earlier development experiments on **Splendor-Standard-Lite (`320` obs / `67` actions)** are isolated and labeled `Lite (320/67)` wherever cited.

---

## Executive Summary: A 27.4-Round Balanced Hybrid Overturns the Heuristic Noble Meta

We built a native C99 PufferLib 3.0.0 Ocean environment for 2-player Splendor and trained a `1,147,064`-parameter Entity-Attention policy-value network (`r4_official_g10`) entirely on a single CPU. On the **Official Space Cowboys (`337/76`)** ruleset (all win rates count draws as `0.5`), the final `G10` checkpoint scores **75.20%** (`95% CI [72.68%, 77.72%]`, 512 paired deals) against our pure self-play `r3_official` baseline in a **single raw forward pass (zero search)**, **96.29%** (`[94.68%, 97.90%]`) vs `NobleBot`, **94.14%** (`[92.17%, 96.11%]`) vs `GreedyBot`, and **78.12%** (`[70.60%, 85.65%]`) raw vs `MctsBot(1024)`. Paired with 128 batched neural-guided SO-ISMCTS PUCT simulations, `G10 + PUCT(128)` scores **90.62%** against `MctsBot(512)` and **88.67%** against `MctsBot(1024)`, while scoring **68.75%** (`[63.34%, 74.16%]`, 128 deals) against the earlier `G03 + PUCT(128)` checkpoint.

Play-style telemetry across 128 games against `MctsBot(256)` reveals how `G10 + PUCT(128)` actually plays:
- **Tempo over engine sprawl:** Wins average **27.4 rounds per win**, while overall games average **11.45 cards per game** (`5.67` Tier 1, `4.20` Tier 2, `1.57` Tier 3), keeping discards low (**6.1%** of turns) and using face-up reserves (**11.0%**) and blind reserves (**2.5%**) as tactical tempo and denial tools.
- **Overturning the 332M-game heuristic Noble meta:** `@PerfectPlaySim`'s 332-million-game study showed that among low-reserve heuristics, doubling Noble priority gains `+3` to `+8` wins per 100 games while prioritizing Tier 2 or Tier 3 loses. On `Lite (320/67)`, we replicated that #1 2-player finding (`NobleBot` beats `GreedyBot` at **54.47%** and `MidRowBot` loses at **47.14%**; our `TopRowBot` edged 1-ply `GreedyBot` at `51.88%` while losing to `NobleBot`). Against tree search and RL, however, the Noble-heavy heuristic collapses (`NobleBot` scores **16.41%** vs `MctsBot(256)` on `Lite`, buying `17.72` cards/game and `14.88` Tier 1s). On Official rules vs `MctsBot(256)`, `G10 + PUCT(128)` claims a Noble in only **18.8%** of games (`0.20` nobles/game), closing **82%** of wins via high-value card purchases (`29%` Tier 3, `27%` reserved cards, `26%` Tier 2) and only `16%` via Noble triggers.
- **Zero discretionary gold substitutions (`0 / 392`, preserving gold wildcards):** Official Space Cowboys rules allow a player to pay extra gold tokens instead of colored gems during `PAY_GOLD`. Across 256 games vs `MctsBot(256)` (`G10` raw `0 / 187` + `G10 + PUCT(128)` `0 / 205`), `G10` triggered `PAY_GOLD` **392 times** and chose **0 discretionary gold substitutions (`0.0%`)**, confirming minimal-gold payment `100.0%` of the time—while `MctsBot(256)` made `37` discretionary gold substitutions across `248` confirms in the same 256 games.

---

## What We Built and Why: Native C99 Throughput with Immutable Evaluation Gates

Splendor's branching factor (up to 76 legal actions including gem-taking combinations, reservations, discards, gold payments, and noble selection) and hidden information (unseen deck order and opponent blind reserves) make pure-Python RL rollouts bottlenecked by environment stepping.

1. **Native C99 PufferLib 3.0.0 Ocean Environment:** Written in strict C99 (`gcc -O3 -std=c99 -Wall -Wextra`, `0` warnings) with Cython bindings. On the full Official `337/76` ruleset, raw C stepping reaches **4,818,330 transitions/s** (`4.91M` games/min) against `GreedyBot` and **4,956,310 transitions/s** against `Random`; 64-lane vectorized Python stepping sustains **1,729,232 decisions/s** (`2.17M` games/min).
2. **Immutable Shared Action Masking & Verification Gates:** Action legality is computed identically in C and exposed inside the observation tensor for policy masking, PPO log-prob recomputation, and PUCT expansion. Every phase passed automated verification:
   - Exact match to the official Space Cowboys 90-card deck (`40` T1 / `30` T2 / `20` T3; `5 / 55 / 80` total points; `[117]*5` gem costs) and 10 nobles (`[17]*5` requirements).
   - 90-card bijection conserved on every step across 100 full games (`4,807` steps); gem conservation (`bank[c] + p0[c] + p1[c] == 4`, `5` gold, `sum(gems) <= 10` on non-discard turns) verified across **10,001 rollouts** (`490,112` steps).
   - **9 golden rule fixtures** (including Take-1 legality, zero-gold reservation, 3-reserve cap, discard retention, equal-turns endgame + card-count tiebreak, `PAY_GOLD`, and `PICK_NOBLE`).
   - **PPO ratio unity** (`max|r - 1.0| = 2.38e-7` vs Greedy, `0.00e+00` in `SelfPlayVecEnv`), **64-position hidden-card invariance** (`100%` exact action match under opponent blind-reserve swaps and deck reshuffles), and **exact 50.00% mirror symmetry**.
3. **Paired Seat-Swapped Evaluation:** Every deal seed is played twice—once as Seat 0 and once as Seat 1—sharply reducing deal-luck variance and isolating seat advantage. Dev gating used `100_000..`, ExIt self-play used `50_000_000..`, and benchmark holdout used `1_000_000..`.
4. **Lite (`320/67`) to Official (`337/76`) Upgrade:** We iterated rapidly on `Splendor-Standard-Lite (320/67)` (minimal-gold auto-payment, deterministic lowest-index noble) to discover the training recipe, then upgraded the C99 engine and trained a clean **Official Space Cowboys (`337/76`)** lineage from scratch in `runs_official/`.

---

## Techniques and Progression: From Stalling PPO to 10-Generation AlphaZero ExIt

### 1. Masked PPO + Autoresearch Git-Ratchet (`Lite 320/67`)
Using a `game-autoresearch`-style outer loop (fixed wall-clock CPU trials, paired dev CI gates, revert on regression), we moved from a stalling baseline to a strong 1-pass heuristic killer on `Lite (320/67)`:
- `base_s1` (`166,468` params, pure terminal `gamma=0.995`, 93s): **25.10%** dev WR vs `GreedyBot` (**58.98%** turn-cap stalling).
- `cand2_shaping_ppo` (93s): Adding non-terminal progress shaping + `-0.002` step cost eliminated stalling (`0.00%` cap) and jumped to **47.27%** (`+22.17 pp`).
- `cand3_fast_entity` (`166,107` params, 94s): Per-card entity encoding jumped to **58.98%** (`+11.72 pp`).
- `r2_t2_gem_heads` (243s): Factored gem-action heads pushed dev WR to **92.09%** (`+19.24 pp` over 240s annealed baseline).
- `r2_final_600s` (`181,105` params, 603s): Reached **98.05%** holdout WR vs `GreedyBot`, **100.00%** vs `Random`, **98.44%** vs `NobleBot`, and **78.52%** vs `MctsBot(64)`.

### 2. Pure-Terminal PFSP Self-Play (`R3`)
Dropping reward shaping cleanly back to `0.0` and training via Prioritized Fictitious Self-Play (PFSP) against a pool of past snapshots broke heuristic overfitting. On `Lite (320/67)`, `r3_selfplay` (`181,105` params) defeated `r2_final_600s` at **80.32%** (`[77.87%, 82.78%]`) and jumped to **74.61%** against `MctsBot(256)` by discovering a sharp **Reserve-Blitz** style (`27.4` win rounds, `9.86` cards, `46%` of wins closing from reserved cards, only `6.2%` nobles).

### 3. Batched Neural-Guided SO-ISMCTS PUCT
To look ahead under hidden information without leaking unseen cards, we implemented Single-Observer Information-Set MCTS (SO-ISMCTS) with PUCT (`c_puct = 1.5`), determinizing unseen deck and opponent blind reserves per root simulation and batching leaf evaluations on 8 CPU threads. On `Lite (320/67)`, adding `PUCT(128)` to `r3_selfplay` beat raw `r3_selfplay` at **77.73%** (`[72.93%, 82.54%]`) and lifted winrate vs `MctsBot(512)` from **61.72%** to **84.38%** (`+22.66 pp`).

### 4. AlphaZero Expert Iteration Flywheel (`R4`, Official `337/76`)
Using the `1,147,064`-parameter 2-layer 4-head Entity-Attention + Residual network discovered during Lite ExIt, we ran 10 generations of AlphaZero Expert Iteration (`G01..G10`) directly on **Official Space Cowboys (`337/76`)**:
- **Data:** `36,000` PUCT self-play games (`64 → 96 → 128` sims) generating `~2.40M` training positions into an `800,000`-position sliding replay buffer.
- **Gating:** `8` of `10` generations promoted strictly on dev (`G07` and `G09` rejected).
- **Monotonic Distillation:** Policy cross-entropy fell steadily from **0.9093** (`G01`) to **0.7449** (`G10`), while raw 1-pass dev WR climbed from **53.52%** to **77.15%** vs `r3_official` and from **65.62%** to **85.55%** vs `MctsBot(256)`.

---

## Official Space Cowboys (`337/76`) Holdout Results

All evaluations below use paired seat-swapped deals on the shared benchmark holdout (`1_000_000..`) with **0.00% turn-cap rate** across all 3,584 `G10` games. Winrate is scored with draws counted as `0.5`.

| Agent (Official `337/76`) | Opponent | Deals (Games) | Winrate (`draws=0.5`) | 95% CI | Seat 0 / Seat 1 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `G10` (Raw 1-pass, 0 search) | `r3_official` (Raw) | 512 (1,024) | **75.20%** | `[72.68%, 77.72%]` | `75.00% / 75.39%` |
| `G10` (Raw 1-pass, 0 search) | `G03` (Raw) | 256 (512) | **66.21%** | `[62.23%, 70.19%]` | `65.82% / 66.60%` |
| `G10` (Raw 1-pass, 0 search) | `NobleBot` | 256 (512) | **96.29%** | `[94.68%, 97.90%]` | `96.09% / 96.48%` |
| `G10` (Raw 1-pass, 0 search) | `GreedyBot` | 256 (512) | **94.14%** | `[92.17%, 96.11%]` | `91.02% / 97.27%` |
| `G10` (Raw 1-pass, 0 search) | `MctsBot(256)` | 64 (128) | **83.59%** | `[77.40%, 89.79%]` | `79.69% / 87.50%` |
| `G10` (Raw 1-pass, 0 search) | `MctsBot(512)` | 64 (128) | **73.05%** | `[65.08%, 81.01%]` | `71.09% / 75.00%` |
| `G10` (Raw 1-pass, 0 search) | `MctsBot(1024)` | 64 (128) | **78.12%** | `[70.60%, 85.65%]` | `79.69% / 76.56%` |
| **`G10 + PUCT(128)`** | `G03 + PUCT(128)` | 128 (256) | **68.75%** | `[63.34%, 74.16%]` | `73.44% / 64.06%` |
| **`G10 + PUCT(128)`** | `MctsBot(256)` | 64 (128) | **87.50%** | `[81.33%, 93.67%]` | `92.19% / 82.81%` |
| **`G10 + PUCT(128)`** | `MctsBot(512)` | 64 (128) | **90.62%** | `[85.33%, 95.92%]` | `87.50% / 93.75%` |
| **`G10 + PUCT(128)`** | `MctsBot(1024)` | 64 (128) | **88.67%** | `[82.90%, 94.44%]` | `88.28% / 89.06%` |

---

## What Did Not Help

- **Pure-terminal sparse reward with `gamma=0.995` from cold start:** Against `GreedyBot` on `Lite (320/67)`, unshaped PPO stalled to the 100-round cap in **55–60%** of games (`base_s1` `58.98%`, `base_s2` `54.88%`). Non-terminal progress shaping + `-0.002` step cost fixed stalling immediately (`0.00%` cap) and was dropped cleanly back to `0.0` in `R3` self-play.
- **Doubling PPO batch size in a fixed CPU wall-clock budget:** Moving from `4,096` to `8,192` batch across 128 lanes in a 240s budget halved optimizer updates (`1,112 → 611`) and regressed dev WR by **−5.96 pp** (`r2_t3_ent_anneal`, reverted).
- **Heavier cross-card self-attention during 240s CPU PPO:** Slowed updates by ~30% with no significant gain (**+0.29 pp** n.s., `r2_t4_noble_self_attn`, reverted).
- **181K-param network during ExIt Wave 1 (`Lite 320/67`):** From `G01` through `G04`, policy cross-entropy climbed from `1.3518` to `1.4719` (rejecting `G02..G04` on dev) as the `181,105`-param net hit a distillation capacity ceiling. Upgrading mid-flywheel at `G05` to the `1,119,697`-param 2-layer 4-head Entity-Attention + Residual net broke the plateau immediately (`1.4533 → 0.9733` by `G10`).
- **Pure self-play (`R3`) heuristic tradeoff:** On `Lite (320/67)`, `r3_selfplay` traded **−8.20 pp** against `GreedyBot` (`98.05% → 89.84%`) and **−7.42 pp** against `NobleBot` (`98.44% → 91.02%`) while climbing vs `R2` and `MCTS`. AlphaZero ExIt (`R4`) recovered heuristic winrates back to **94–96%** (both Lite and Official) while continuing to climb against `MctsBot(1024)`.

---

## FiveThirtyEight-Style Chart Specifications

### Chart 1 — Official ExIt Flywheel Trajectory
- **Title:** Ten generations of CPU Expert Iteration lifted raw 1-pass play by +23.6 pp vs self-play
- **Subtitle:** Official Space Cowboys (`337/76`) dev winrate (%) and policy cross-entropy loss across `G01..G10` (`36,000` PUCT games)
- **Geometry:** Dual-panel or stacked minimal line chart on `#0c0e0c` (Dark Mako) / white (Light paper), zero top/right spines, `tabular-nums` axes.
- **Series & Highlight:** Gray (`#7d8679`) for `dev_wr_vs_mcts256` (`65.62% → 85.55%`) and `policy_loss` (`0.9093 → 0.7449`); highlight **one series** (`dev_wr_vs_r3`: `53.52% → 77.15%`) in `#b8cc52` (or `#1D4ED8` on light) with open hollow markers on rejected generations (`G07`, `G09`). Direct endpoint labels—no detached legend.
- **Caption:** Raw 1-pass (zero-search) dev winrate of `r4_official` checkpoints against `r3_official` and `MctsBot(256)` on Official Space Cowboys (`337/76`). Monotonic policy-loss decline confirms the `1.15M`-param Entity-Attention net avoids the `181K` capacity ceiling.

### Chart 2 — Official Holdout Scoreboard vs MCTS & Heuristics
- **Title:** `G10 + PUCT(128)` scores 88.7% vs `MctsBot(1024)` and raw `G10` scores 78.1% with zero search
- **Subtitle:** Paired seat-swapped holdout winrate (`draws = 0.5`) with 95% CIs on Official Space Cowboys (`337/76`, `1_000_000..`, `0.00%` cap)
- **Geometry:** Zero-based (`0%–100%`) horizontal bar chart with thin 95% CI whiskers and direct end-of-bar value labels.
- **Series & Highlight:** Muted gray bars (`#5c6358`) for `G03` and `G10 (Raw 1-pass)`; highlight **`G10 + PUCT(128)`** bars (`90.62%` vs `MctsBot(512)`, `88.67%` vs `MctsBot(1024)`, `87.50%` vs `MctsBot(256)`, `68.75%` vs `G03 + PUCT(128)`) in `#b8cc52`. Vertical `50%` dashed parity hairline.
- **Caption:** Paired benchmark holdout winrates on Official Space Cowboys (`337/76`). Adding 128 batched neural-guided PUCT simulations adds `+10.5 pp` to `+17.6 pp` over raw 1-pass `G10` against `MctsBot(512/1024)`.

### Chart 3 — Strategy Evolution: Noble-Heavy Heuristic vs Balanced ExIt Grandmaster
- **Title:** Winning Splendor abandons Noble farming for a 27.4-round balanced card engine
- **Subtitle:** Cards purchased per game by tier (`T1 / T2 / T3`) and Noble claim rate (`%` of games) vs `MctsBot(256)`
- **Geometry:** Horizontal stacked bar (`T1 / T2 / T3` card counts) paired with direct inline callouts for winrate and Noble rate.
- **Series & Highlight:** Gray out `NobleBot` (`Lite`: `17.72` cards, `14.88` T1, `1.20` nobles/game, `16.41%` WR), `R2` (`Lite`: `13.51` cards, `32.8%` nobles, `63.67%` WR), and `R3` (`Lite`: `9.86` cards, `6.2%` nobles, `74.61%` WR); highlight **Official `G10 + PUCT(128)`** (`11.45` cards: `5.67` T1 / `4.20` T2 / `1.57` T3, `18.8%` nobles, `27.4` win rounds, `87.50%` WR) in `#b8cc52`. Explicit inline variant tags (`LITE 320/67` vs `OFFICIAL 337/76`) on every bar.
- **Caption:** Comparison of play-style telemetry against `MctsBot(256)` (64 deals / 128 games each). `Lite (320/67)` rows are tagged inline to separate rule variants from `Official (337/76)`.

---

## Limitations

- **Safety turn cap:** A 100-round (200 half-turn) cap is enforced beyond publisher rules; `0` of `3,584` Official `G10` benchmark holdout games reached it.
- **Shared benchmark holdout:** Holdout seeds `1_000_000..1_000_255` were evaluated for Official `G03` before commissioning `G04..G10`. All `G04..G10` training and promotion decisions were gated strictly on `dev` (`100_000..`), never on holdout.
- **CPU-only compute:** All training, self-play, and evaluation ran 100% on CPU (AMD Ryzen AI Max+ 395, 8 PyTorch threads); no GPU acceleration was available on host.
- **2-player scope:** All results apply strictly to 2-player Splendor; 3-player and 4-player dynamics are out of scope.

---

## Credits & Reproducibility

- **PufferLib 3.0.0** (Ocean native C environment & PuffeRL vectorized PPO trainer).
- **`game-autoresearch`** (immutable outer git-ratchet & paired-eval autoresearch methodology).
- **`@PerfectPlaySim`** (*"The Splendor Tip That Lost the Most (332 Million Games)"*, `https://youtu.be/ZEG56_NpgGs`) for the 2-player heuristic Noble-meta benchmark hypothesis.
- **Independent Audit:** Codex Astra 6.2 (`codex exec`) audited every phase with `0` P0 findings and `240/240` live game reproduction on Official `G10`.
- **Interactive Play & Replay:** Local browser UI (`play_ui.py`) and sample `19–15` replay (`replays/r4_official_vs_mcts1024.html`, `deal_seed=1000000`) included in `splendor-puffer/`.
