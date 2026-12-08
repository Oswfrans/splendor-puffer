# Splendor-Puffer: Native C99 Ocean Env + AlphaZero Expert Iteration

A native C99 **PufferLib 3.0.0 Ocean** environment and AlphaZero-style **Expert Iteration (ExIt)** training & search stack for **100% official Space Cowboys 2-Player Splendor** (`PAY_GOLD` discretionary gold substitution + `PICK_NOBLE` multi-noble choice, `OBS_DIM = 337`, `NUM_ACTIONS = 76`), trained end-to-end on a single AMD Ryzen AI Max+ 395 CPU.

Includes a **4.5 MB pre-trained `G10` champion checkpoint** (`checkpoints/r4_official_g10.pt`) and a zero-dependency **local dark-mode Web UI** (`play_ui.py`) so you can play against **`G10 + Neural-PUCT(128)`** right out of the box.

## Headline Results — Official Space Cowboys 2P Splendor (`337/76`)

All evaluations use **paired seat-swapped deals** on benchmark holdout deals `1_000_000..` (`draws = 0.5`, 95% CIs clustered by deal, **0.00% 100-round cap rate across all 3,584 games**). Full provenance and CIs are frozen in [`docs/claim-manifest.json`](docs/claim-manifest.json).

| Agent (`1.15M`-param Entity-Attention `G10`) | Opponent | Holdout Deals (Games) | Win Rate (draws = 0.5) | 95% CI | Seat 0 / Seat 1 | Cap Rate |
|---|---|---:|---:|---:|---:|---:|
| **`G10 + Neural-PUCT(128)`** | `MctsBot(1024)` | 64 (128) | **88.67%** | `[82.90%, 94.44%]` | `88.28% / 89.06%` | `0.00%` |
| **`G10 + Neural-PUCT(128)`** | `MctsBot(512)` | 64 (128) | **90.62%** | `[85.33%, 95.92%]` | `87.50% / 93.75%` | `0.00%` |
| **`G10 + Neural-PUCT(128)`** | `MctsBot(256)` | 64 (128) | **87.50%** | `[81.33%, 93.67%]` | `92.19% / 82.81%` | `0.00%` |
| **`G10 + Neural-PUCT(128)`** | `G03 + Neural-PUCT(128)` | 128 (256) | **68.75%** | `[63.34%, 74.16%]` | `73.44% / 64.06%` | `0.00%` |
| **`G10` (Raw 1-Pass, 0 search)** | `MctsBot(1024)` | 64 (128) | **78.12%** | `[70.48%, 85.77%]` | `79.69% / 76.56%` | `0.00%` |
| **`G10` (Raw 1-Pass, 0 search)** | `MctsBot(256)` | 64 (128) | **83.59%** | `[76.96%, 90.23%]` | `79.69% / 87.50%` | `0.00%` |
| **`G10` (Raw 1-Pass, 0 search)** | `r3_official` (PFSP) | 512 (1,024) | **75.20%** | `[72.68%, 77.72%]` | `75.00% / 75.39%` | `0.00%` |
| **`G10` (Raw 1-Pass, 0 search)** | `NobleBot` | 256 (512) | **96.29%** | `[94.68%, 97.90%]` | `96.09% / 96.48%` | `0.00%` |
| **`G10` (Raw 1-Pass, 0 search)** | `GreedyBot` | 256 (512) | **94.14%** | `[91.96%, 96.32%]` | `91.02% / 97.27%` | `0.00%` |

- **Raw C99 engine throughput:** `4,818,330` raw C transitions/s (**`4.91M` completed games/min** vs `GreedyBot`, 0 gcc warnings).
- **Emergent strategy (`G10` vs `MctsBot(256)`):** Closes wins in **`27.4` rounds** (`11.45` cards/game, `18.8%` games with a noble, `6.1%` discards) and chooses **`0 / 392` (`0.0%`) discretionary gold substitutions** across 256 games (raw `0/187` + PUCT `0/205`), conserving gold wildcards rather than spending them to hoard colored gems.

## Quickstart (3 Commands to Play in Your Browser)

```bash
pip install -r requirements.txt
python env/build.py
python play_ui.py --port 8765
```

Open **`http://127.0.0.1:8765`** to play 100% official 2-player Splendor against `G10 + Neural-PUCT(128)` (default, loads `checkpoints/r4_official_g10.pt`), `G10 (Raw 1-pass)`, `MctsBot(512)`, `NobleBot`, or `GreedyBot` — with an optional **Show Bot Brain** toggle displaying live PUCT win probability and top candidate moves.

You can also open the standalone interactive game replay [`docs/replay-g10-vs-mcts1024.html`](docs/replay-g10-vs-mcts1024.html) directly in any browser (`19–15` win over `MctsBot(1024)` on Deal `#1000000`, Seat 0).

## Verification Gate & Benchmarks

```bash
python env/test_rules.py        # 90-card bijection, 10,001 gem-conservation rollouts, 9 golden fixtures (incl. PAY_GOLD & PICK_NOBLE), scalar==vector parity, PPO ratio == 1.0
python env/test_mcts.py         # 64-pos hidden-card-swap invariance, RNG isolation, 512-game MctsBot(64) vs GreedyBot
python env/test_selfplay.py     # 64-lane single-learner-seat contract, mirror symmetry (50.00%), PPO ratio == 1.0
python env/test_neural_puct.py  # 64-pos hidden-card-swap invariance, RNG isolation, mirror symmetry, puct_root_policy/values, ExIt smoke test
python bench.py                 # Raw C + Vec64 Python+C throughput benchmark
```

## Repo Layout

```text
splendor-puffer/
├── env/                        # Native C99 PufferLib 3.0.0 Ocean engine & verification suites
│   ├── splendor_cards.h        # Exact official 90 Space Cowboys cards + 10 nobles
│   ├── splendor.h              # Pure C99 rules (PAY_GOLD, PICK_NOBLE, DISCARD), 6 C bots, SO-ISMCTS PUCT
│   ├── binding.c               # Zero-copy PufferLib Ocean + batched PUCT C extension
│   ├── splendor_env.py         # Python PufferEnv wrapper (OBS_DIM=337, NUM_ACTIONS=76)
│   ├── build.py                # Atomic gcc -O3 -std=c99 -Wall -Wextra builder
│   └── test_{rules,mcts,selfplay,neural_puct}.py
├── wrapper.py                  # Immutable shared action-masking wrapper + PPO ratio==1 check
├── policy.py                   # Structured entity-encoder policy (193K params)
├── policy_exit_big.py          # 2-layer 4-head Entity-Attention + Residual policy (1.15M params)
├── train.py                    # Masked-PPO trainer via PuffeRL 3.0.0
├── eval.py                     # Paired seat-swapped dev & holdout evaluator + deal-clustered 95% CI
├── runner.py                   # Immutable outer autoresearch ratchet (hard timeout, SHA-256 ledger)
├── selfplay.py                 # Vectorized single-learner-seat PFSP SelfPlayVecEnv + H2H eval
├── train_selfplay.py           # Pure-terminal PFSP self-play trainer
├── neural_puct.py              # Batched C99 Neural-Guided SO-ISMCTS PUCT agent & evaluator
├── train_exit.py               # AlphaZero / Expert Iteration flywheel (Dirichlet + rolling buffer)
├── play_ui.py                  # Zero-dependency local dark-mode Web UI
├── replay.py                   # Standalone HTML/SVG interactive replay generator
├── checkpoints/
│   └── r4_official_g10.pt      # Pre-trained Official G10 Entity-Attention champion (4.5 MB)
├── docs/                       # Technical report, claim manifest, launch scripts, HTML replay
└── {results,exit_results,official_results,official_exit_results}.tsv
```

## Documentation & Launch Artifacts

- [`docs/technical-report.md`](docs/technical-report.md) — Full paper-style technical report (architecture, progression, negative results, limitations)
- [`docs/claim-manifest.json`](docs/claim-manifest.json) — Frozen claim manifest with exact hashes, CIs, and source paths
- [`docs/replay-g10-vs-mcts1024.html`](docs/replay-g10-vs-mcts1024.html) — Standalone interactive replay (`G10 + PUCT(128)` vs `MctsBot(1024)`)
- [`SKILL.md`](SKILL.md) — Autoresearch git-ratchet procedure

## Credits

- Built on **[PufferLib 3.0.0](https://github.com/PufferAI/PufferLib)** (Ocean C environment architecture & `PuffeRL` trainer).
- Outer autoresearch ratchet inspired by **`game-autoresearch`**.
- Heuristic archetype benchmarks (`NobleBot`, `MidRowBot`, `TopRowBot`) inspired by **`@PerfectPlaySim`**'s 332M-game 2-player Splendor study (*"The Splendor Tip That Lost the Most"*).
