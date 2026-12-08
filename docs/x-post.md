We trained an AlphaZero-style AI for **100% official Space Cowboys 2-player Splendor** (`PAY_GOLD` + `PICK_NOBLE`) — entirely on a single CPU.

First we wrote a native C99 PufferLib 3.0.0 Ocean engine hitting **4.82M transitions/sec** (4.91M games/min), then ran 10 generations of batched SO-ISMCTS PUCT Expert Iteration (36,000 games, 1.15M-param Entity-Attention net).

Verified paired-holdout win rates (`draws = 0.5`, `0%` turn cap across 3,584 official-rules games):
- **G10 + Neural-PUCT(128):** **90.6%** vs `MctsBot(512)` · **88.7%** vs `MctsBot(1024)`
- **G10 raw (zero search):** **78.1%** vs `MctsBot(1024)` · **96.3%** vs `NobleBot` · **94.1%** vs `GreedyBot` · **75.2%** vs our pure self-play baseline

The strategy twist: `@PerfectPlaySim`'s 332M-game study showed Noble-heavy heuristics dominate low-reserve play. Against RL and search, Noble farming collapses. Our Lite self-play agent discovered a sharp Reserve-Blitz, and official-rules Expert Iteration refined it into a balanced hybrid (vs `MctsBot(256)`): **27.4 rounds/win**, **11.45 cards/game**, nobles in just **18.8%** of games, and **0 / 392** discretionary gold substitutions across 256 games (raw + PUCT, preserving gold wildcards).

Built with PufferLib 3.0.0 and `game-autoresearch`, inspired by `@PerfectPlaySim`.

[Link: technical report + local play UI]
