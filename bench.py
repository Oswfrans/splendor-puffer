"""Throughput benchmark for Splendor PufferLib Ocean environment.

Measures and reports separately:
  (a) Raw C transitions/s (via binding.bench_c)
  (b) Learner decisions/s with GreedyBot enabled (C and vectorized Python)
  (c) Completed games/minute (with GreedyBot and RandomBot)

Usage:
    /home/oswin/Projects/makotec/splendor-puffer/.venv/bin/python bench.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def bench_raw_c(binding, num_steps: int = 200_000, seed: int = 42) -> dict:
    """Measure pure C throughput via binding.bench_c(num_steps, opponent_id, seed)."""
    results = {}
    for opp_name, opp_id in (("random", 0), ("greedy", 1)):
        t0 = time.perf_counter()
        out = binding.bench_c(num_steps, opp_id, seed)
        dt = time.perf_counter() - t0
        if isinstance(out, dict):
            steps = int(out.get("learner_decisions", out.get("steps", num_steps)))
            games = int(out.get("completed_games", out.get("games", out.get("episodes", 0))))
            elapsed = float(out.get("elapsed_sec", out.get("elapsed", out.get("seconds", dt))))
            if elapsed <= 0:
                elapsed = dt
            c_transitions = int(out.get("transitions", out.get("c_transitions", out.get("half_turns", steps))))
        elif isinstance(out, (tuple, list)):
            # Fallback if bench_c returns a tuple (steps, games, elapsed) or similar
            steps = num_steps
            games = int(out[0]) if len(out) > 0 else 0
            elapsed = dt
            c_transitions = steps
        else:
            steps = num_steps
            games = int(out) if isinstance(out, (int, float)) else 0
            elapsed = dt
            c_transitions = steps

        decisions_per_sec = steps / max(elapsed, 1e-9)
        transitions_per_sec = c_transitions / max(elapsed, 1e-9)
        games_per_min = (games / max(elapsed, 1e-9)) * 60.0
        results[opp_name] = {
            "learner_decisions": steps,
            "c_transitions": c_transitions,
            "completed_games": games,
            "elapsed_sec": elapsed,
            "decisions_per_sec": decisions_per_sec,
            "transitions_per_sec": transitions_per_sec,
            "games_per_min": games_per_min,
            "raw_return": out,
        }
    return results


def bench_vector_env(
    SplendorEnv,
    opponent: str = "greedy",
    num_envs: int = 64,
    num_iters: int = 2000,
    seed: int = 123,
) -> dict:
    """Measure vectorized Python+C SplendorEnv throughput with legal random actions."""
    from env.splendor_env import MASK_SLICE, NUM_ACTIONS, SplendorEnv

    env = SplendorEnv(
        num_envs=num_envs,
        opponent=opponent,
        seat_mode="balanced",
        log_interval=100_000,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    completed_games = 0
    cap_hits = 0
    wins = 0
    draws = 0
    losses = 0

    # Warmup
    for _ in range(10):
        mask = obs[:, MASK_SLICE]
        scores = rng.random(mask.shape, dtype=np.float32) * mask - (1.0 - mask) * 1e9
        actions = scores.argmax(axis=-1).astype(np.int32)
        obs, rewards, terminals, truncations, infos = env.step(actions)

    t0 = time.perf_counter()
    for _ in range(num_iters):
        mask = obs[:, MASK_SLICE]
        # Fast vectorized uniform legal action sampling
        scores = rng.random(mask.shape, dtype=np.float32) * mask - (1.0 - mask)
        actions = scores.argmax(axis=-1).astype(np.int32)
        obs, rewards, terminals, truncations, infos = env.step(actions)
        done_ids = np.flatnonzero(terminals)
        if done_ids.size > 0:
            completed_games += int(done_ids.size)
            r_done = rewards[done_ids]
            wins += int(np.sum(r_done > 0.5))
            draws += int(np.sum(np.abs(r_done) <= 0.5))
            losses += int(np.sum(r_done < -0.5))
            for lane in done_ids:
                ep = env.get_last_episode_info(int(lane))
                if ep.get("cap_hit", 0):
                    cap_hits += 1
    dt = time.perf_counter() - t0
    env.close()

    total_decisions = num_envs * num_iters
    decisions_per_sec = total_decisions / max(dt, 1e-9)
    games_per_min = (completed_games / max(dt, 1e-9)) * 60.0
    cap_rate = cap_hits / max(completed_games, 1)

    return {
        "opponent": opponent,
        "num_envs": num_envs,
        "num_iters": num_iters,
        "learner_decisions": total_decisions,
        "completed_games": completed_games,
        "elapsed_sec": dt,
        "decisions_per_sec": decisions_per_sec,
        "games_per_min": games_per_min,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "cap_rate": cap_rate,
    }


def main() -> None:
    from env import binding
    from env.splendor_env import SplendorEnv

    print("=== Splendor PufferLib Ocean Throughput Benchmark ===")
    raw = bench_raw_c(binding, num_steps=200_000, seed=42)
    for opp in ("random", "greedy"):
        r = raw[opp]
        print(
            f"[RAW C | opp={opp:6s}] "
            f"decisions/s={r['decisions_per_sec']:10,.0f} | "
            f"c_transitions/s={r['transitions_per_sec']:10,.0f} | "
            f"games/min={r['games_per_min']:10,.0f} "
            f"(games={r['completed_games']}, t={r['elapsed_sec']:.3f}s)"
        )

    vec_random = bench_vector_env(SplendorEnv, opponent="random", num_envs=64, num_iters=2000, seed=101)
    vec_greedy = bench_vector_env(SplendorEnv, opponent="greedy", num_envs=64, num_iters=2000, seed=202)
    for v in (vec_random, vec_greedy):
        print(
            f"[VEC64 | opp={v['opponent']:6s}] "
            f"learner_decisions/s={v['decisions_per_sec']:10,.0f} | "
            f"games/min={v['games_per_min']:10,.0f} | "
            f"cap_rate={v['cap_rate']:.3%} "
            f"(games={v['completed_games']}, W/D/L={v['wins']}/{v['draws']}/{v['losses']}, t={v['elapsed_sec']:.3f}s)"
        )

    summary = {
        "raw_c": {
            k: {kk: vv for kk, vv in v.items() if kk != "raw_return"}
            for k, v in raw.items()
        },
        "vec64_random": vec_random,
        "vec64_greedy": vec_greedy,
    }
    print("\nJSON_SUMMARY=" + json.dumps(summary))


if __name__ == "__main__":
    main()
