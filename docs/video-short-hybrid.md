# Short Explainer Video Beat Sheet — Splendor PufferLib + AlphaZero ExIt (Hybrid Style)

**Format:** `1080×1080` Square (`30 fps`, `1,650` frames = `55.0s`) — built for X, Instagram, and LinkedIn feeds.  
**Visual System:** `Makoserve Lab-Instrument` (`DESIGN_LANGUAGE.md` §1–3 & §5).  
- **Canvas:** Pure `#000000` (zero background grid, zero gradients, zero shadows, zero glows, zero top/bottom header or footer bars).  
- **Surfaces & Hairlines:** `#151715` panel wells, `#1b1e1b` raised rows, `#343832` 1px hairlines, `#4a5047` axis baselines, crisp `2–4px` radii only.  
- **Ink & Single Signal:** `#dce2d8` primary sage-paper ink, `#9aa396` secondary, `#7d8679` muted, `#5c6358` baseline bars, **`#b8cc52` chartreuse reserved strictly for the tracked `G10` model / key win**, `#e06c58` danger/failure states only.  
- **Typography:** `Instrument Sans` (600, tight tracking `-0.03em`, line-height `0.98`) for headlines; `IBM Plex Mono` (`400/500/600`, `tabular-nums`, `"tnum" 1, "zero" 1`) for every number, kicker (`0.08em` uppercase `#b8cc52`), label, and axis. Minimum `18–20px` for all tags/labels on `1080²` so every frame reads cleanly at `360px` phone width.  
- **VO & Audio Spec:**  
  - **Voiceover:** `fal-ai/elevenlabs/tts/multilingual-v2`, `speed: 0.88`, **zero `ffmpeg atempo` speedup**, natural phrase pauses locked via `ffmpeg silencedetect` to hard-cut boundaries (`113` spoken words total across 55s = ~123 wpm average, leaving clean breath pockets on visual locks).  
  - **Score & Micro-SFX:** Warm analog pad (`D-min-9 → Bb-maj-9 → F-maj-7 → D-min-9`) at `~−18 dB` RMS + restrained `120 BPM` felt-marimba pulse (`15f/beat`). Frame-exact damped mechanical ticks, taut sub-thumps, and glass-marimba chimes on exact hit frames.  
  - **Mastering & Closer Duck:** 2-pass linear EBU R128 `loudnorm=I=-16:TP=-1.5:LRA=9`, `48 kHz` stereo, verified `max_volume <= -1.0 dB` (zero clipping). On Beat 6 (Closer), retire pulse and duck pad smoothly (`~−6 dB`) across the full closing card, cosine-fading to digital silence only in the final `0.5s` (`1635–1650f`).  
- **Data Provenance:** All headline numbers trace strictly to `deliverables/splendor-claim-manifest.json` (`official_space_cowboys_337_76`, commit `85d83e5`). Win rates count draws as `0.5`. Where `Lite (320/67)` data appears in Beats 2–3, it is tagged inline (`LITE 320/67`).

---

## Scene-by-Scene Beat Sheet (`0.0s – 55.0s`)

### Beat 1 — Hook: Live Contrast Race (`0.0s – 6.5s` | `0–195f`)
- **Kicker (`20px` mono `#b8cc52`):** `OFFICIAL 2P SPLENDOR · 100% CPU`
- **Headline (`68px` Instrument Sans `#dce2d8`):** `4.82 million steps a second.`
- **Visual (`RaceBeat` split stage on `#000000`):**
  - Two horizontal instrument lanes (`#151715` fill, `1px #343832` border, `2px` radius).
  - Top lane (`#5c6358`, tagged `TYPICAL PYTHON LOOP · ILLUSTRATIVE`): creeps across 12% of the track.
  - Bottom lane (`#b8cc52`, tagged `C99 PUFFERLIB OCEAN · MEASURED`): slams to `100%` at `f=38` (`1.27s`) via `punch(frame, 30, 38, 1.10)` and locks `DONE · 4.91M GAMES/MIN`.
  - Clean 1px-ruled spec line underneath (`22px` mono `#9aa396`): `337 OBS · 76 ACTIONS · PAY_GOLD + PICK_NOBLE · 0 GCC WARNINGS`.
- **VO (`0.2s – 5.6s`, 14 words):**  
  > *"We built a C99 Splendor engine running four-point-eight million transitions a second—on one CPU."*
- **Audio / SFX:** Taut sub-thump at `f=0`; rapid damped mechanical ticks `f=8..36`; crisp glass-marimba lock chime at `f=38`; warm `D-min-9` pad enters underneath.

---

### Beat 2 — The Stalling Bug & Autoresearch Fix (`6.5s – 15.0s` | `195–450f`)
- **Kicker (`20px` mono `#b8cc52`):** `DISCOVERY 01 · SPARSE REWARD STALL`
- **Headline (`58px` Instrument Sans `#dce2d8`):** `Naive PPO stalled 59% of games.`
- **Visual (Geometric Step-Chart on `#000000`, `1px #4a5047` baseline, inline tag `LITE 320/67 · GAME-AUTORESEARCH`):**
  - Left side (`f=205`): Red `#e06c58` bar locked at **`58.98%` CAP RATE** (`base_s1`, `gamma=0.995` pure terminal). Static snap—never counts from `0`.
  - At `f=285`: Vertical `#b8cc52` hairline slices the canvas (`SHAPING + -0.002 STEP COST`). Cap rate snaps to **`0.00%`** in `#b8cc52`, and a crisp step-line climbs across the `game-autoresearch` ratchet (`25.1% → 47.3% → 59.0% → 92.1% → 97.5%` dev WR vs `GreedyBot`).
  - Direct endpoint labels (`22px` mono)—no detached legend.
- **VO (`6.8s – 14.1s`, 18 words):**  
  > *"With pure terminal rewards, PPO stalled fifty-nine percent of games. Progress shaping and autoresearch cut stalling to zero."*
- **Audio / SFX:** Hard cut at `f=195`; low muted warning tick at `f=205`; hairline slice SFX at `f=285` + ascending 4-note pentatonic marimba steps synced to ratchet checkpoints (`f=315, 345, 375, 405`).

---

### Beat 3 — Overturning the 332M-Game Noble Meta (`15.0s – 25.0s` | `450–750f`)
- **Kicker (`20px` mono `#b8cc52`):** `DISCOVERY 02 · VS @PERFECTPLAYSIM HEURISTIC META`
- **Headline (`56px` Instrument Sans `#dce2d8`):** `Noble farming loses to tempo.`
- **Visual (2-Row Horizontal Stacked Tier-Bar Comparison vs `MctsBot(256)`, zero-based `0–20` cards/game):**
  - **Row 1 (`#5c6358`, inline tag `NOBLEBOT · LITE 320/67`):** `17.72` cards/game (`14.88` T1) · `1.20` nobles/game · **`16.4%` WR** (`#e06c58` badge).
  - **Row 2 (`#b8cc52`, inline tag `G10 + PUCT(128) · OFFICIAL 337/76`):** `11.45` cards/game (`5.67` T1 / `4.20` T2 / `1.57` T3) · `18.8%` games with noble · **`87.5%` WR**.
  - At `f=630`: Crisp 3-cell 1px-ruled telemetry strip slams in below (`G10 + PUCT(128)` vs `MctsBot(256)`): `27.4 ROUNDS/WIN │ 11.45 CARDS/GAME │ 0 / 205 GOLD SUBS`.
- **VO (`15.3s – 24.0s`, 21 words):**  
  > *"Among simple heuristics, Noble farming wins. Against search and RL, it collapses. Our hybrid wins in twenty-seven-point-four rounds, preserving gold wildcards."*
- **Audio / SFX:** Pad shifts to `Bb-maj-9` at `f=450`; subtle pulse ducks `−3 dB` during `f=580–660`; mechanical lock tick on `0 / 205` at `f=630`.

---

### Beat 4 — Mechanism: 10-Gen AlphaZero Expert Iteration (`25.0s – 35.0s` | `750–1050f`)
- **Kicker (`20px` mono `#b8cc52`):** `ALPHAZERO EXIT · OFFICIAL 337/76`
- **Headline (`54px` Instrument Sans `#dce2d8`):** `10 generations. Monotonic loss drop.`
- **Visual (Continuous SVG Flywheel Curve + Lockstep Strip, `G01 → G10`):**
  - Clean `[G01..G10]` x-axis on `#000000`.
  - `#b8cc52` primary curve traces raw 1-pass dev WR vs `r3_official`: **`53.5% → 77.2%`** (`+23.6 pp`), with open hollow markers on rejected `G07` and `G09` (honest dev gating).
  - Muted `#7d8679` secondary curve traces policy cross-entropy declining monotonically **`0.909 → 0.745`** (`1.15M`-param Entity-Attention net).
  - Bottom 1px-ruled lockstep counter (`24px` mono): `36,000 PUCT GAMES │ ~2.40M POSITIONS │ 8 / 10 PROMOTED`.
- **VO (`25.3s – 33.9s`, 22 words):**  
  > *"Ten generations of AlphaZero Expert Iteration—thirty-six thousand PUCT games distilling into a one-point-one-five million parameter network. Policy loss dropped every single generation."*
- **Audio / SFX:** Pad shifts to `F-maj-7` at `f=750`; rising harmonic shimmer tracks curve sweep `f=780–990`; crisp tick on `G10` endpoint lock at `f=990`.

---

### Beat 5 — Proof: `Scoreboard.` Bar Race (`35.0s – 46.5s` | `1050–1395f`)
- **Kicker (`20px` mono `#b8cc52`):** `OFFICIAL SPACE COWBOYS 337/76 · HOLDOUT (DRAWS = 0.5)`
- **Headline (`64px` Instrument Sans `#dce2d8`):** `Scoreboard.`
- **Visual (`ScoreboardBeat`, zero-based `0%–100%` horizontal bar race, `50%` dashed parity hairline, steady end-of-bar value labels—never counting from `0.0`):**
  1. `G10 + PUCT(128) vs MctsBot(512)` — **`90.62%`** (`#b8cc52` solid, `CI [85.3, 95.9]`)
  2. `G10 + PUCT(128) vs MctsBot(1024)` — **`88.67%`** (`#b8cc52` solid, `CI [82.9, 94.4]`)
  3. `G10 (Raw 0-search) vs MctsBot(1024)` — **`78.12%`** (`#9aa396` solid, `CI [70.6, 85.6]`)
  4. `G10 (Raw 0-search) vs r3_official` — **`75.20%`** (`#9aa396` solid, `CI [72.7, 77.7]`)
  5. `G10 (Raw 0-search) vs NobleBot` — **`96.29%`** (`#5c6358` solid, `CI [94.7, 97.9]`)
  - Honest scope line (`18px` mono `#7d8679`): `PAIRED SEAT-SWAPPED HOLDOUT 1_000_000.. · DRAWS = 0.5 · 0.00% TURN CAP (3,584 GAMES)`.
- **VO (`35.3s – 45.6s`, 25 words):**  
  > *"On official Space Cowboys rules, G10 with PUCT scores ninety-point-six percent against five-twelve MCTS, and eighty-eight-point-seven against one-thousand-sim MCTS. Even raw, it scores seventy-eight percent."*
- **Audio / SFX:** Hard cut at `f=1050`; 5 staggered damped bar-lock ticks (`f=1075, 1110, 1145, 1180, 1215`); bright `#b8cc52` chime on `90.62%` top bar.

---

### Beat 6 — Closer: Grounded 3-Piece Overview (`46.5s – 55.0s` | `1395–1650f`)
- **Headline (`54px` Instrument Sans `#dce2d8`):** `Three techniques, running on one CPU.`
- **Visual (3 equal-height mini-glyph cards in `#151715` / `1px #343832`, connected by `→`):**
  1. `01 C99 OCEAN` — `4.82M steps/s`
  2. `02 PFSP + PUCT` — `SO-ISMCTS`
  3. `03 ALPHAZERO EXIT` — `1.15M Entity-Attn`
- **4-Column 1px-Ruled Receipt Strip (`46px` mono, hero stat in `#b8cc52`):**  
  `90.6% vs MCTS-512 │ 88.7% vs MCTS-1024 │ 0 / 392 GOLD SUBS (256G) │ 100% CPU`
- **Technical Spec / Credits Line (`18px` mono `#7d8679`):**  
  `RYZEN AI MAX+ 395 (PYTORCH 8 THREADS) · PUFFERLIB 3.0 · GAME-AUTORESEARCH · @PERFECTPLAYSIM`
- **VO (`46.8s – 52.8s`, 13 words):**  
  > *"A native C engine, neural-guided search, and ten generations of Expert Iteration—on CPU."*
- **Audio / SFX:** Felt-marimba pulse retires completely at `f=1395`; warm `D-min-9` open chord ducks smoothly (`−6 dB`) across `f=1395–1635`, then cosine-fades gently to true digital silence (`−inf dB`) over `f=1635–1650` (`0.5s`).
