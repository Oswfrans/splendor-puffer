# Long Explainer Video Voiceover Script — Training an AlphaZero-Style AI for 2-Player Splendor on CPU

**Target Runtime:** ~6 minutes (`964` spoken words at ~160 words/minute natural conversational cadence).  
**Voice:** Oswin (direct, grounded, engineering-first, zero hype fluff).  
**Provenance:** Every number below traces verbatim to `deliverables/splendor-claim-manifest.json` (commit `85d83e5`). Win rates count draws as `0.5`. `Splendor-Standard-Lite (320/67)` development results are explicitly called out whenever contrasted with **Official Space Cowboys (`337/76`)** results.

---

## Section 1: Executive Summary & How It Actually Plays (`0:00 – 1:05`)

[VISUAL CUE: Dark-mode browser UI (`play_ui.py`) playing a live turn of `G10 + PUCT(128)` against `MctsBot(1024)` from the `19–15` replay (`deal_seed=1000000`), with the "Show Bot Brain" win-probability bar and top-3 PUCT moves toggled on.]

We trained an AlphaZero-style AI for 100% official Space Cowboys two-player Splendor—including manual gold substitution and manual noble selection—entirely on a single CPU. No GPU, no cluster, just one Ryzen AI Max+ 395 running PyTorch on eight threads.

On the official ruleset, where win rates count draws as half a point, our tenth-generation model paired with 128 neural-guided PUCT simulations scores **90.6 percent** against a 512-simulation Monte Carlo Tree Search bot, and **88.7 percent** against a 1,024-simulation MCTS bot on paired seat-swapped holdout games. Even with zero search—just a single raw forward pass—it scores **78.1 percent** against 1,024-sim MCTS, **96.3 percent** against a Noble-focused heuristic, and **75.2 percent** against our pure self-play baseline.

[VISUAL CUE: Telemetry card for `G10 + PUCT(128)` vs `MctsBot(256)` (128 games): `27.4` rounds/win, `11.45` cards/game (`5.67 T1 / 4.20 T2 / 1.57 T3`), `18.8%` games with a noble, `0 / 205` discretionary gold subs (`0 / 392` combined across 256 raw + PUCT games).]

What’s most interesting is how the agent actually plays against 256-sim MCTS. Its wins average **27.4 rounds per win**, buying **11.45 cards per game** overall—roughly five-and-a-half Tier 1s, four Tier 2s, and one-and-a-half Tier 3s. It keeps discards to **6.1 percent** of turns, claims a Noble in just **18.8 percent** of games, and across 205 gold-payment checks—392 combined across raw and PUCT in 256 games—it chose **zero discretionary gold substitutions**, preserving gold wildcards every single time.

---

## Section 2: What We Built and Why (`1:05 – 2:00`)

[VISUAL CUE: Terminal split showing `gcc -O3 -std=c99 -Wall -Wextra` compiling with `0` warnings, then `bench.py` printing `4,818,330 transitions/s` and `4,910,378 games/min`.]

Splendor is deceptively annoying for RL. You have up to 76 legal actions—gem combinations, reservations, discards, gold payments, and noble picks—plus hidden information in the decks and opponent blind reserves. In pure Python, your CPU spends all its time stepping the simulator instead of learning.

So we built a native C99 PufferLib 3.0.0 Ocean environment. On the full official 337-observation, 76-action ruleset, raw C stepping hits **4.82 million transitions per second**—almost five million games per minute against `GreedyBot`—and 64 vectorized Python lanes still sustain **1.73 million decisions per second**.

[VISUAL CUE: Verification checklist: `90 cards / 10 nobles exact`, `10,001 rollouts gem conservation`, `9 golden fixtures`, `64-pos hidden-card invariance`, `PPO ratio max|r-1| = 2.38e-7`, `50.00% mirror symmetry`.]

Before trusting any training curve, we locked down the engine and eval harness: exact 90-card deck and 10 nobles, gem conservation across **10,001 rollouts**, **9 golden rule fixtures**, **PPO ratio unity** down to `2.38e-7`, and **64 hidden-card-swap test positions** verifying 100% action invariance. Every evaluation uses **paired seat-swapped deals**—each seed played once as Seat 0 and once as Seat 1—to sharply reduce deal-luck variance.

---

## Section 3: The Techniques That Actually Moved the Needle (`2:00 – 3:55`)

[VISUAL CUE: 5-stage pipeline diagram: `1. Masked PPO + Autoresearch` → `2. PFSP Self-Play` → `3. Batched SO-ISMCTS PUCT` → `4. AlphaZero ExIt Flywheel` → `5. Official 337/76 Parity`.]

We built this in five stages, iterating first on a simplified "Splendor-Standard-Lite" ruleset—320 observations, 67 actions—to discover the recipe, then training a clean official 337-by-76 lineage from scratch.

**Stage one: Masked PPO with a `game-autoresearch`-style git ratchet.** On Lite, every change got a fixed wall-clock CPU trial against a paired dev gate—keep on a clear CI win, revert on regression. Moving from an MLP to per-card entity encoding and factored gem-action heads pushed our 1-pass Lite policy from **25 percent** to **97.5 percent** on dev—and **98 percent** on holdout vs `GreedyBot`—in ten minutes of CPU training.

[VISUAL CUE: Bar chart contrasting Lite `R2` vs `R3` self-play (`80.3%` head-to-head, `74.6%` vs `MctsBot(256)`, `46%` winning moves from reserved cards).]

**Stage two: pure-terminal PFSP self-play.** Dropping reward shaping back to zero and training against a prioritized snapshot pool broke heuristic overfitting. On Lite, `R3` beat heuristic-trained `R2` at **80.3 percent** and jumped to **74.6 percent** vs 256-sim MCTS by discovering a sharp **Reserve-Blitz** style—closing **46 percent** of its wins directly from reserved cards.

**Stage three: batched neural-guided SO-ISMCTS PUCT.** Because Splendor has hidden decks and blind reserves, we sample fresh determinizations of unseen cards at the root and run PUCT with batched neural leaf evaluations on CPU. Adding 128 PUCT sims on top of Lite `R3` immediately beat raw `R3` at **77.7 percent**.

[VISUAL CUE: Official `G01 → G10` ExIt curve: raw dev WR vs `r3_official` climbing `53.5% → 77.2%`, policy cross-entropy dropping monotonically `0.909 → 0.745`, open circles on rejected `G07` and `G09`.]

**Stages four and five: official Space Cowboys rules and AlphaZero Expert Iteration.** Over ten generations on official rules—**36,000 PUCT self-play games** and roughly **2.4 million positions**—we distilled search targets into a **1.15-million-parameter** 2-layer Entity-Attention network. Eight of ten generations passed dev gating, and policy cross-entropy dropped monotonically from **0.909** to **0.745**.

---

## Section 4: Three Surprising Findings & What Failed (`3:55 – 5:15`)

[VISUAL CUE: Compact "What Did Not Help" card: `1. Pure-terminal gamma=0.995 stalling (59% cap)`, `2. 181K-param ExIt ceiling (loss 1.35 → 1.47)`, `3. Doubled batch / heavier self-attn regressions`.]

Three surprises stood out.

**First: the stalling bug and capacity wall.** Cold-start PPO with pure terminal rewards and `gamma=0.995` stalled to the 100-round cap in **55 to 60 percent** of Lite games. Lightweight progress shaping plus a `-0.002` step cost dropped stalling to **0.00 percent**, and we removed shaping cleanly for self-play. Later, in early Lite ExIt, our **181K-parameter** net hit a capacity ceiling—policy loss climbed from `1.35` to `1.47` across generations 1 through 4—until upgrading to the **1.12M-parameter** Entity-Attention net broke the plateau immediately. Meanwhile, doubling PPO batch size or adding heavier self-attention in a fixed 240-second CPU budget both hurt by cutting optimizer updates.

[VISUAL CUE: Side-by-side: Lite `NobleBot` vs `GreedyBot` (`54.5%`) vs Lite `NobleBot` vs `MctsBot(256)` (`16.4%`) vs Official `G10` raw vs `NobleBot` (`96.3%`).]

**Second: overturning the 332-million-game Noble meta.** `@PerfectPlaySim` showed that among low-reserve heuristics, doubling Noble priority gains three to eight wins per hundred games while Tier 2 loses. We reproduced that #1 two-player finding locally on Lite—our `NobleBot` beat `GreedyBot` at **54.5 percent** while `MidRowBot` lost at **47.1 percent**. Against tree search, though, `NobleBot` collapses to **16.4 percent** vs 256-sim MCTS on Lite, buying nearly 18 cards and 15 Tier 1s while faster agents close in 27 rounds. On official rules, raw `G10` beats `NobleBot` at **96.3 percent**.

**Third: zero discretionary gold substitutions.** Across 256 official games vs `MctsBot(256)`, MCTS made 37 discretionary gold substitutions, while `G10`—combined across raw and PUCT—triggered `PAY_GOLD` **392 times** and chose discretionary gold **zero times**, always preserving gold wildcards.

---

## Section 5: Results, Caveats & Takeaways (`5:15 – 6:05`)

[VISUAL CUE: Official Space Cowboys (`337/76`) holdout scoreboard (`draws = 0.5`) + `play_ui.py` launch command.]

To recap on 100% official Space Cowboys rules, with zero turn-cap hits across all 3,584 `G10` holdout games: `G10 + PUCT(128)` scores **90.62 percent** against `MctsBot(512)` and **88.67 percent** against `MctsBot(1024)`. Raw `G10`, with zero search, scores **78.12 percent** vs `MctsBot(1024)`, **75.20 percent** vs `r3_official`, **94.14 percent** vs `GreedyBot`, and **96.29 percent** vs `NobleBot`.

Two quick caveats: everything here is strictly two-player Splendor—three- and four-player dynamics are a different game—and holdout seeds `1_000_000` through `1_000_255` were shared across our `G03` and `G10` benchmark runs, though all training and promotion stayed strictly on `dev`.

The bigger takeaway is how far board-game RL goes on one CPU when the systems stack is tight: C99 simulation, strict verification, paired evaluation, and AlphaZero Expert Iteration. You can read the technical report and play `G10 + PUCT(128)` locally in your browser via the link below. Thanks for watching.
