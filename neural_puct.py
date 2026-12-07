"""Neural-Guided SO-ISMCTS PUCT (AlphaZero-style test-time search) over C batched trees.

Reuses the audited C99 SO-ISMCTS PUCT stepper (`env/binding.c`) so `B` parallel games
advance 1 simulation per single batched `(B, 320)` PyTorch forward pass.

Invariants:
  - Zero hidden-info leakage: determinization happens strictly inside C via
    `splendor_determinize_for_player` using a dedicated `puct_rng`.
  - RNG isolation: `master_rng`, `bot_rng`, and `mcts_rng` are never mutated.
  - Exact mirror symmetry: per-move search seeds depend only on
    `(deal_seed, move_index, current_player)`, never on which player is labeled A vs B.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env import binding
from env.splendor_env import SplendorEnv
from eval import (
    DEV_SEED_BASE,
    HOLDOUT_SEED_BASE,
    compute_paired_comparison,
    get_deal_seeds,
    load_wrapped_policy,
    t_crit_95,
)
from wrapper import NUM_ACTIONS, MaskedPolicyWrapper

OBS_DIM: int = 320


def _make_move_seed(deal_seed: int, move_idx: int, player: int) -> int:
    """Deterministic uint64 seed depending only on (deal_seed, move_idx, player)."""
    x = (
        (int(deal_seed) * 0x9E3779B97F4A7C15)
        ^ (int(move_idx) * 0xBF58476D1CE4E5B9)
        ^ ((int(player) + 1) * 0x94D049BB133111EB)
    ) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return x


class NeuralPUCTAgent:
    """Batched Neural-Guided SO-ISMCTS PUCT search wrapper around MaskedPolicyWrapper."""

    def __init__(
        self,
        policy: MaskedPolicyWrapper,
        num_envs: int,
        max_sims: int = 256,
        c_puct: float = 1.5,
        device: str = "cpu",
    ) -> None:
        self.policy = policy.to(device).eval()
        self.num_envs = int(num_envs)
        self.max_sims = int(max(1, max_sims))
        self.c_puct = float(c_puct)
        self.device = str(device)
        self._puct_h: int | None = binding.puct_create(self.num_envs, self.max_sims)

        self._obs_buf = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        self._need_eval = np.zeros(self.num_envs, dtype=np.uint8)
        self._priors_buf = np.zeros((self.num_envs, NUM_ACTIONS), dtype=np.float32)
        self._values_buf = np.zeros(self.num_envs, dtype=np.float32)
        self._actions_buf = np.zeros(self.num_envs, dtype=np.int32)

    def close(self) -> None:
        if self._puct_h is not None:
            binding.puct_destroy(self._puct_h)
            self._puct_h = None

    def __enter__(self) -> NeuralPUCTAgent:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @torch.no_grad()
    def select_actions(
        self,
        env: SplendorEnv,
        active_mask: np.ndarray,
        sims: int,
        seeds_u64: np.ndarray,
        c_puct: float | None = None,
    ) -> np.ndarray:
        """Run batched Neural-Guided PUCT on all active lanes and return int32 actions."""
        if self._puct_h is None:
            raise RuntimeError("NeuralPUCTAgent has been closed.")
        active_u8 = np.ascontiguousarray(active_mask, dtype=np.uint8).reshape(self.num_envs)
        if not active_u8.any():
            return np.zeros(self.num_envs, dtype=np.int32)

        if sims <= 0:
            idx = np.flatnonzero(active_u8)
            obs_t = torch.as_tensor(env.observations[idx], dtype=torch.float32, device=self.device)
            self._actions_buf.fill(0)
            self._actions_buf[idx] = self.policy.act_greedy(obs_t).cpu().numpy().astype(np.int32)
            return self._actions_buf.copy()

        if sims > self.max_sims:
            raise ValueError(f"sims={sims} exceeds max_sims={self.max_sims}")

        cp = self.c_puct if c_puct is None else float(c_puct)
        seeds = np.ascontiguousarray(seeds_u64, dtype=np.uint64).reshape(self.num_envs)

        binding.puct_begin(self._puct_h, env.c_envs, active_u8, int(sims), cp, seeds)

        # sims + 1 calls: call 0 evaluates root, calls 1..sims run determinized simulations
        for _ in range(int(sims) + 1):
            eval_cnt = binding.puct_select_leaves(
                self._puct_h, env.c_envs, self._obs_buf, self._need_eval
            )
            if eval_cnt > 0:
                idx = np.flatnonzero(self._need_eval)
                obs_t = torch.as_tensor(
                    self._obs_buf[idx], dtype=torch.float32, device=self.device
                )
                masked_logits, values = self.policy.forward_eval(obs_t)
                priors = torch.softmax(masked_logits, dim=-1)
                vals = values.reshape(-1).clamp(-1.0, 1.0)
                self._priors_buf[idx] = priors.cpu().numpy().astype(np.float32)
                self._values_buf[idx] = vals.cpu().numpy().astype(np.float32)
                binding.puct_backup(self._puct_h, self._priors_buf, self._values_buf)

        binding.puct_best_actions(self._puct_h, self._actions_buf)
        return self._actions_buf.copy()


def _summarize_paired_deals(
    deal_seeds: list[int],
    per_job: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    per_deal: list[dict[str, Any]] = []
    s0_scores: list[float] = []
    s1_scores: list[float] = []
    s0_caps: list[int] = []
    s1_caps: list[int] = []
    ep_lens: list[int] = []
    half_turns: list[int] = []
    wins = draws = losses = 0

    for d in deal_seeds:
        e0 = per_job[(d, 0)]
        e1 = per_job[(d, 1)]
        sc0 = 1.0 if e0.get("win", 0) else (0.5 if e0.get("draw", 0) else 0.0)
        sc1 = 1.0 if e1.get("win", 0) else (0.5 if e1.get("draw", 0) else 0.0)
        c0 = int(bool(e0.get("cap_hit", 0)))
        c1 = int(bool(e1.get("cap_hit", 0)))
        for e in (e0, e1):
            wins += int(bool(e.get("win", 0)))
            draws += int(bool(e.get("draw", 0)))
            losses += int(bool(e.get("loss", 0)))
            ep_lens.append(int(e.get("episode_length", 0)))
            half_turns.append(int(e.get("half_turns", 0)))
        s0_scores.append(sc0)
        s1_scores.append(sc1)
        s0_caps.append(c0)
        s1_caps.append(c1)
        per_deal.append(
            {
                "deal_seed": int(d),
                "seat0_score": sc0,
                "seat1_score": sc1,
                "deal_score": 0.5 * (sc0 + sc1),
                "seat0_cap_hit": c0,
                "seat1_cap_hit": c1,
            }
        )

    deal_scores = np.array([r["deal_score"] for r in per_deal], dtype=np.float64)
    n = len(deal_scores)
    wr = float(deal_scores.mean())
    se = float(deal_scores.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    half = float(t_crit_95(n - 1) * se) if n > 1 else 0.0

    return {
        "num_deals": n,
        "num_games": 2 * n,
        "winrate": wr,
        "seat0_winrate": float(np.mean(s0_scores)),
        "seat1_winrate": float(np.mean(s1_scores)),
        "se": se,
        "ci_95_half": half,
        "ci_95_low": wr - half,
        "ci_95_high": wr + half,
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "cap_rate": float(np.mean(s0_caps + s1_caps)),
        "seat0_cap_rate": float(np.mean(s0_caps)),
        "seat1_cap_rate": float(np.mean(s1_caps)),
        "mean_episode_length": float(np.mean(ep_lens)),
        "mean_half_turns": float(np.mean(half_turns)),
        "per_deal": per_deal,
    }


def eval_neural_puct_vs_bot(
    ckpt: Path,
    opponent: str = "mcts",
    mcts_sims: int = 256,
    puct_sims: int = 64,
    c_puct: float = 1.5,
    split: str = "holdout",
    num_deals: int = 64,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    """Paired seat-swapped evaluation of NeuralPUCTAgent vs any C built-in bot."""
    torch.set_num_threads(8)
    t0 = time.monotonic()
    deal_seeds = get_deal_seeds(split, num_deals)
    pol, sha = load_wrapped_policy(ckpt, obs_dim=OBS_DIM, device=device)

    jobs: list[tuple[int, int]] = []
    for d in deal_seeds:
        jobs.append((d, 0))
        jobs.append((d, 1))

    n_lanes = min(batch_size, len(jobs))
    env_kwargs: dict[str, Any] = dict(
        num_envs=n_lanes,
        opponent=opponent,
        seat_mode="balanced",
        log_interval=100_000,
        auto_reset=False,
    )
    if opponent == "mcts":
        env_kwargs["mcts_sims"] = int(mcts_sims)
    env = SplendorEnv(**env_kwargs)

    per_job: dict[tuple[int, int], dict[str, Any]] = {}
    try:
        with NeuralPUCTAgent(pol, num_envs=n_lanes, max_sims=max(1, puct_sims), c_puct=c_puct, device=device) as agent:
            for start in range(0, len(jobs), n_lanes):
                chunk = jobs[start : start + n_lanes]
                k = len(chunk)
                pad_deals = [c[0] for c in chunk] + [chunk[-1][0]] * (n_lanes - k)
                pad_seats = [c[1] for c in chunk] + [chunk[-1][1]] * (n_lanes - k)

                env.reset_deals(pad_deals, seats=pad_seats)
                active = np.array([i < k for i in range(n_lanes)], dtype=bool)
                move_counts = np.zeros(n_lanes, dtype=np.int64)

                while active.any():
                    curr, _seats, dones = env.get_turn_info()
                    alive = active & (dones == 0)
                    if not alive.any():
                        break
                    seeds = np.array(
                        [_make_move_seed(pad_deals[i], int(move_counts[i]), int(curr[i])) for i in range(n_lanes)],
                        dtype=np.uint64,
                    )
                    actions = agent.select_actions(env, alive, sims=puct_sims, seeds_u64=seeds)
                    # Inactive/done lanes get pass=66 (no-op)
                    actions[~alive] = 66
                    env.step(actions)
                    move_counts[alive] += 1

                    _, _, dones_after = env.get_turn_info()
                    newly_done = active & (dones_after != 0)
                    for i in np.flatnonzero(newly_done):
                        per_job[chunk[int(i)]] = env.get_last_episode_info(int(i))
                        active[int(i)] = False
    finally:
        env.close()

    elapsed = time.monotonic() - t0
    stats = _summarize_paired_deals(deal_seeds, per_job)
    return {
        "ckpt": str(ckpt),
        "state_sha256": sha,
        "opponent": opponent,
        "mcts_sims": int(mcts_sims) if opponent == "mcts" else None,
        "puct_sims": int(puct_sims),
        "c_puct": float(c_puct),
        "split": split,
        "seed_base": DEV_SEED_BASE if split == "dev" else HOLDOUT_SEED_BASE,
        "eval_sec": round(elapsed, 4),
        "games_per_sec": round(stats["num_games"] / max(elapsed, 1e-6), 2),
        **stats,
    }


def eval_neural_puct_vs_policy(
    ckpt_a: Path,
    ckpt_b: Path,
    puct_sims_a: int = 64,
    puct_sims_b: int = 0,
    c_puct: float = 1.5,
    split: str = "holdout",
    num_deals: int = 128,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    """Paired seat-swapped H2H between two policies, each with configurable PUCT sims."""
    torch.set_num_threads(8)
    t0 = time.monotonic()
    deal_seeds = get_deal_seeds(split, num_deals)
    pol_a, sha_a = load_wrapped_policy(ckpt_a, obs_dim=OBS_DIM, device=device)
    pol_b, sha_b = load_wrapped_policy(ckpt_b, obs_dim=OBS_DIM, device=device)

    jobs: list[tuple[int, int]] = []
    for d in deal_seeds:
        jobs.append((d, 0))
        jobs.append((d, 1))

    n_lanes = min(batch_size, len(jobs))
    env = SplendorEnv(
        num_envs=n_lanes,
        opponent="external",
        seat_mode="balanced",
        log_interval=100_000,
        auto_reset=False,
    )

    per_job: dict[tuple[int, int], dict[str, Any]] = {}
    actions = np.zeros(n_lanes, dtype=np.int32)
    try:
        with (
            NeuralPUCTAgent(pol_a, num_envs=n_lanes, max_sims=max(1, puct_sims_a), c_puct=c_puct, device=device) as agent_a,
            NeuralPUCTAgent(pol_b, num_envs=n_lanes, max_sims=max(1, puct_sims_b), c_puct=c_puct, device=device) as agent_b,
        ):
            for start in range(0, len(jobs), n_lanes):
                chunk = jobs[start : start + n_lanes]
                k = len(chunk)
                pad_deals = [c[0] for c in chunk] + [chunk[-1][0]] * (n_lanes - k)
                pad_seats = [c[1] for c in chunk] + [chunk[-1][1]] * (n_lanes - k)

                env.reset_deals(pad_deals, seats=pad_seats)
                active = np.array([i < k for i in range(n_lanes)], dtype=bool)
                move_counts = np.zeros(n_lanes, dtype=np.int64)

                while active.any():
                    curr, seats_a, dones = env.get_turn_info()
                    alive = active & (dones == 0)
                    if not alive.any():
                        break
                    mask_a = alive & (curr == seats_a)
                    mask_b = alive & (curr != seats_a)
                    seeds = np.array(
                        [_make_move_seed(pad_deals[i], int(move_counts[i]), int(curr[i])) for i in range(n_lanes)],
                        dtype=np.uint64,
                    )
                    if mask_a.any():
                        act_a = agent_a.select_actions(env, mask_a, sims=puct_sims_a, seeds_u64=seeds)
                        actions[mask_a] = act_a[mask_a]
                    if mask_b.any():
                        act_b = agent_b.select_actions(env, mask_b, sims=puct_sims_b, seeds_u64=seeds)
                        actions[mask_b] = act_b[mask_b]

                    env.step_masked(actions, alive.astype(np.uint8))
                    move_counts[alive] += 1

                    _, _, dones_after = env.get_turn_info()
                    newly_done = active & (dones_after != 0)
                    for i in np.flatnonzero(newly_done):
                        per_job[chunk[int(i)]] = env.get_last_episode_info(int(i))
                        active[int(i)] = False
    finally:
        env.close()

    elapsed = time.monotonic() - t0
    stats = _summarize_paired_deals(deal_seeds, per_job)
    return {
        "ckpt_a": str(ckpt_a),
        "ckpt_b": str(ckpt_b),
        "sha_a": sha_a,
        "sha_b": sha_b,
        "puct_sims_a": int(puct_sims_a),
        "puct_sims_b": int(puct_sims_b),
        "c_puct": float(c_puct),
        "split": split,
        "seed_base": DEV_SEED_BASE if split == "dev" else HOLDOUT_SEED_BASE,
        "eval_sec": round(elapsed, 4),
        "games_per_sec": round(stats["num_games"] / max(elapsed, 1e-6), 2),
        **stats,
    }


def record_puct_replay(
    ckpt: Path,
    opponent: str,
    mcts_sims: int,
    puct_sims: int,
    c_puct: float,
    deal_seed: int,
    seat: int,
    out_html: Path,
    label: str = "R3+PUCT",
) -> dict[str, Any]:
    """Record a seeded match of NeuralPUCTAgent vs C bot and render standalone HTML."""
    from replay import decode_obs, format_action, render_html

    pol, _ = load_wrapped_policy(ckpt, obs_dim=OBS_DIM, device="cpu")
    env_kwargs: dict[str, Any] = dict(
        num_envs=1, opponent=opponent, seat_mode="balanced", auto_reset=False
    )
    if opponent == "mcts":
        env_kwargs["mcts_sims"] = int(mcts_sims)
    env = SplendorEnv(**env_kwargs)

    frames: list[dict[str, Any]] = []
    try:
        env.set_trace(True, 0)
        env.reset_deals([deal_seed], seats=[seat])
        with NeuralPUCTAgent(pol, num_envs=1, max_sims=max(1, puct_sims), c_puct=c_puct) as agent:
            step_idx = 0
            while step_idx < 1024:
                curr, _seats, dones = env.get_turn_info()
                if dones[0]:
                    break
                obs0 = env.observations[0].copy()
                with torch.no_grad():
                    _, val = pol.forward_eval(torch.as_tensor(env.observations, dtype=torch.float32))
                    value_est = float(val.item())
                seed_arr = np.array([_make_move_seed(deal_seed, step_idx, int(curr[0]))], dtype=np.uint64)
                act = int(agent.select_actions(env, np.array([1], dtype=np.uint8), sims=puct_sims, seeds_u64=seed_arr)[0])

                frame = decode_obs(obs0)
                frame["step"] = step_idx
                frame["action"] = act
                frame["action_text"] = format_action(act)
                frame["value_est"] = round(value_est, 4)
                frames.append(frame)

                env.step(np.array([act], dtype=np.int32))
                step_idx += 1

            ep_info = env.get_last_episode_info(0)
            trace = env.get_trace(0)
            final_frame = decode_obs(env.observations[0].copy())
            final_frame["step"] = step_idx
            final_frame["action"] = None
            final_frame["action_text"] = "Game Over"
            final_frame["value_est"] = None
            frames.append(final_frame)
    finally:
        env.close()

    formatted_trace = [
        {**tr, "action_text": format_action(int(tr["action"]))}
        if isinstance(tr, dict) and "action" in tr
        else tr
        for tr in (trace if isinstance(trace, list) else [])
    ]
    opp_label = f"MCTS({mcts_sims})" if opponent == "mcts" else opponent.title()
    data = {
        "title": f"Splendor Replay — {label} (Seat {seat}) vs {opp_label}Bot (Deal #{deal_seed})",
        "label": label,
        "opponent": opp_label,
        "deal_seed": int(deal_seed),
        "seat": int(seat),
        "outcome": ep_info,
        "trace_len": len(formatted_trace),
        "trace": formatted_trace,
        "frames": frames,
    }
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_html(data), encoding="utf-8")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Neural-Guided SO-ISMCTS PUCT evaluator.")
    parser.add_argument("--mode", choices=["vs-bot", "vs-policy", "replay"], default="vs-bot")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--ckpt-b", type=Path, default=None)
    parser.add_argument("--opponent", choices=["random", "greedy", "mcts", "noble", "midrow", "toprow"], default="mcts")
    parser.add_argument("--mcts-sims", type=int, default=256)
    parser.add_argument("--puct-sims", type=int, default=64)
    parser.add_argument("--puct-sims-b", type=int, default=0)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--split", choices=["dev", "holdout"], default="holdout")
    parser.add_argument("--num-deals", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--baseline-eval", type=Path, default=None)
    parser.add_argument("--deal-seed", type=int, default=1_000_000)
    parser.add_argument("--seat", type=int, choices=[0, 1], default=0)
    parser.add_argument("--label", type=str, default="R3+PUCT")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "replay":
        assert args.out is not None, "--out required for replay mode"
        d = record_puct_replay(
            ckpt=args.ckpt,
            opponent=args.opponent,
            mcts_sims=args.mcts_sims,
            puct_sims=args.puct_sims,
            c_puct=args.c_puct,
            deal_seed=args.deal_seed,
            seat=args.seat,
            out_html=args.out,
            label=args.label,
        )
        o = d["outcome"]
        print(
            f"[PUCT REPLAY OK] out={args.out} frames={len(d['frames'])} "
            f"win={o.get('win')} draw={o.get('draw')} pts={o.get('points_self')}-{o.get('points_opp')}"
        )
        return

    if args.mode == "vs-policy":
        assert args.ckpt_b is not None, "--ckpt-b required for vs-policy mode"
        res = eval_neural_puct_vs_policy(
            ckpt_a=args.ckpt,
            ckpt_b=args.ckpt_b,
            puct_sims_a=args.puct_sims,
            puct_sims_b=args.puct_sims_b,
            c_puct=args.c_puct,
            split=args.split,
            num_deals=args.num_deals,
            batch_size=args.batch_size,
        )
    else:
        res = eval_neural_puct_vs_bot(
            ckpt=args.ckpt,
            opponent=args.opponent,
            mcts_sims=args.mcts_sims,
            puct_sims=args.puct_sims,
            c_puct=args.c_puct,
            split=args.split,
            num_deals=args.num_deals,
            batch_size=args.batch_size,
        )
        if args.baseline_eval is not None:
            base = json.loads(args.baseline_eval.read_text(encoding="utf-8"))
            base_opp = base["opponents"][args.opponent] if "opponents" in base else base
            res["paired_vs_baseline"] = compute_paired_comparison(res, base_opp)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    msg = (
        f"[PUCT {args.mode} {args.split}] sims={args.puct_sims} c={args.c_puct} "
        f"deals={res['num_deals']} sec={res['eval_sec']:.2f} ({res['games_per_sec']:.1f} g/s) | "
        f"wr={res['winrate']:.4f} ± {res['ci_95_half']:.4f} [{res['ci_95_low']:.4f}, {res['ci_95_high']:.4f}] "
        f"(s0={res['seat0_winrate']:.4f}, s1={res['seat1_winrate']:.4f}, cap={res['cap_rate']:.4f})"
    )
    if "paired_vs_baseline" in res:
        p = res["paired_vs_baseline"]
        msg += f" | delta={p['paired_delta']:+.4f} ± {p['ci_95_half']:.4f} [{p['ci_95_low']:+.4f}, {p['ci_95_high']:+.4f}]"
    print(msg)


if __name__ == "__main__":
    main()
