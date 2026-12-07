"""Vectorized single-learner-seat PFSP SelfPlayVecEnv and paired head-to-head evaluator.

Contract:
  - Uses `SplendorEnv(..., opponent="external", auto_reset=False)`.
  - `SelfPlayVecEnv` presents a pure single-learner-seat trajectory to PuffeRL:
      * Every returned observation has `current_player == learner_seat` and `done == 0`.
      * Opponent turns (including opponent discards and Seat-1 opening moves) run
        synchronously inside `reset()` / `step()` via batched `torch.no_grad()`
        inference + `vec_step_masked`.
      * Terminal reward (`+1.0 / 0.0 / -1.0`) and `terminal=1` are emitted from
        `learner_seat`'s perspective EXACTLY ONCE per completed game (whether the
        learner or the opponent made the final move).
  - `eval_head_to_head(ckpt_a, ckpt_b, ...)` runs exact paired seat-swapped
    policy-vs-policy evaluation with deal-clustered 95% CI.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import pufferlib
import torch

from env.splendor_env import SplendorEnv
from eval import (
    DEV_SEED_BASE,
    HOLDOUT_SEED_BASE,
    get_deal_seeds,
    load_wrapped_policy,
    t_crit_95,
)
from wrapper import NUM_ACTIONS, MaskedPolicyWrapper, state_dict_sha256

OBS_DIM: int = 320


@dataclass
class OpponentEntry:
    name: str
    policy: MaskedPolicyWrapper
    sha256: str
    is_anchor: bool = False
    games: int = 0
    ema_wr: float = 0.5


class OpponentPool:
    """PFSP opponent pool with permanent anchor(s) and bounded rolling snapshots."""

    def __init__(
        self,
        max_snapshots: int = 8,
        pfsp_power: float = 2.0,
        anchor_prob: float = 0.20,
        ema_alpha: float = 0.02,
    ) -> None:
        self.entries: list[OpponentEntry] = []
        self.max_snapshots = int(max_snapshots)
        self.pfsp_power = float(pfsp_power)
        self.anchor_prob = float(anchor_prob)
        self.ema_alpha = float(ema_alpha)

    def add_policy(
        self,
        name: str,
        wrapped_policy: MaskedPolicyWrapper,
        is_anchor: bool = False,
    ) -> int:
        frozen = copy.deepcopy(wrapped_policy).to("cpu").eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
        entry = OpponentEntry(
            name=name,
            policy=frozen,
            sha256=state_dict_sha256(frozen),
            is_anchor=bool(is_anchor),
        )
        self.entries.append(entry)

        # Evict oldest non-anchor snapshot if over capacity
        non_anchors = [i for i, e in enumerate(self.entries) if not e.is_anchor]
        while len(non_anchors) > self.max_snapshots:
            drop_idx = non_anchors.pop(0)
            self.entries.pop(drop_idx)
            non_anchors = [i for i, e in enumerate(self.entries) if not e.is_anchor]

        return len(self.entries) - 1

    def add_checkpoint(self, name: str, ckpt_path: Path, is_anchor: bool = False) -> int:
        wrapped, _ = load_wrapped_policy(ckpt_path, obs_dim=OBS_DIM, device="cpu")
        return self.add_policy(name=name, wrapped_policy=wrapped, is_anchor=is_anchor)

    def record_result(self, entry: OpponentEntry, learner_reward: float) -> None:
        score = 1.0 if learner_reward > 0.5 else (0.5 if learner_reward > -0.5 else 0.0)
        entry.games += 1
        if entry.games == 1:
            entry.ema_wr = score
        else:
            entry.ema_wr = (1.0 - self.ema_alpha) * entry.ema_wr + self.ema_alpha * score

    def sample_entry(self, rng: np.random.Generator) -> OpponentEntry:
        n = len(self.entries)
        if n == 0:
            raise RuntimeError("OpponentPool is empty.")
        if n == 1:
            return self.entries[0]
        anchors = [e for e in self.entries if e.is_anchor]
        if anchors and rng.random() < self.anchor_prob:
            return anchors[int(rng.integers(0, len(anchors)))]

        # PFSP: higher weight on opponents where learner winrate is lower
        weights = np.array(
            [(max(0.0, 1.0 - e.ema_wr) ** self.pfsp_power) + 0.05 for e in self.entries],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        return self.entries[int(rng.choice(n, p=probs))]

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": e.name,
                "sha256": e.sha256[:12],
                "is_anchor": e.is_anchor,
                "games": e.games,
                "learner_ema_wr": round(e.ema_wr, 4),
            }
            for e in self.entries
        ]


class SelfPlayVecEnv(pufferlib.PufferEnv):
    """Single-learner-seat vectorized self-play environment for PuffeRL 3.0.0."""

    def __init__(
        self,
        pool: OpponentPool,
        num_envs: int = 64,
        seat_mode: str = "balanced",
        log_interval: int = 128,
        opp_temperature: float = 0.5,
        opp_stochastic_frac: float = 0.5,
        device: str = "cpu",
        buf: Any = None,
        seed: int = 0,
    ) -> None:
        self.single_observation_space = gymnasium.spaces.Box(
            low=0.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.single_action_space = gymnasium.spaces.Discrete(NUM_ACTIONS)
        self.num_agents = int(num_envs)
        self.render_mode = None
        super().__init__(buf=buf)

        self.pool = pool
        self.device = str(device)
        self.opp_temperature = float(opp_temperature)
        self.opp_stochastic_frac = float(opp_stochastic_frac)
        self.rng = np.random.default_rng(int(seed))
        self.torch_gen = torch.Generator(device=self.device).manual_seed(int(seed) + 1337)

        self.inner = SplendorEnv(
            num_envs=self.num_agents,
            opponent="external",
            seat_mode=seat_mode,
            log_interval=log_interval,
            auto_reset=False,
            seed=int(seed),
        )
        self.lane_opp: list[OpponentEntry | None] = [None] * self.num_agents
        self.lane_stochastic = np.zeros(self.num_agents, dtype=bool)
        for i in range(self.num_agents):
            # Use (i // 2) % 2 so both Seat 0 (even) and Seat 1 (odd) see balanced greedy/stochastic
            self.lane_stochastic[i] = ((i // 2) % 2 == 1) if opp_stochastic_frac == 0.5 else (
                self.rng.random() < opp_stochastic_frac
            )
        self.completed_games = 0
        self.cap_hits = 0
        self.step_counter = 0
        self.log_interval = int(log_interval)

    def _assign_opponents(self, mask: np.ndarray) -> None:
        for i in np.flatnonzero(mask):
            self.lane_opp[int(i)] = self.pool.sample_entry(self.rng)

    def _advance_opponents(self) -> None:
        """Step all alive opponent-turn lanes until every alive lane is on learner_seat."""
        opp_actions = np.zeros(self.num_agents, dtype=np.int32)
        for _ in range(16):  # opponent turn + at most ~5 discards
            curr, seats, dones = self.inner.get_turn_info()
            opp_mask = (dones == 0) & (curr != seats)
            if not opp_mask.any():
                return

            active_indices = np.flatnonzero(opp_mask)
            # Group by direct OpponentEntry object identity (immune to pool eviction shifts)
            by_opp: dict[int, tuple[OpponentEntry, list[int]]] = {}
            for idx in active_indices:
                i = int(idx)
                entry = self.lane_opp[i]
                if entry is None:
                    entry = self.pool.sample_entry(self.rng)
                    self.lane_opp[i] = entry
                key = id(entry)
                if key not in by_opp:
                    by_opp[key] = (entry, [])
                by_opp[key][1].append(i)

            with torch.no_grad():
                for entry, lane_ids in by_opp.values():
                    pol = entry.policy
                    obs_batch = torch.as_tensor(
                        self.inner.observations[lane_ids],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    logits, _ = pol.forward_eval(obs_batch)
                    legal_mask = pol.extract_legal_mask(obs_batch)
                    greedy_acts = logits.argmax(dim=-1)
                    if self.opp_temperature > 0.0 and any(self.lane_stochastic[i] for i in lane_ids):
                        scaled = (logits / self.opp_temperature).masked_fill(~legal_mask, -1e9)
                        probs = torch.softmax(scaled, dim=-1)
                        sampled_acts = torch.multinomial(
                            probs, 1, generator=self.torch_gen
                        ).squeeze(-1)
                        stoch_mask = torch.tensor(
                            [bool(self.lane_stochastic[i]) for i in lane_ids],
                            dtype=torch.bool,
                            device=self.device,
                        )
                        chosen = torch.where(stoch_mask, sampled_acts, greedy_acts)
                    else:
                        chosen = greedy_acts
                    opp_actions[lane_ids] = chosen.cpu().numpy().astype(np.int32)

            self.inner.step_masked(opp_actions, opp_mask.astype(np.uint8))

        curr, seats, dones = self.inner.get_turn_info()
        if ((dones == 0) & (curr != seats)).any():
            raise RuntimeError("Opponent turn did not complete within 16 sub-steps.")

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, list[dict[str, Any]]]:
        s = int(seed) if seed is not None else int(self.rng.integers(0, 2**31 - 1))
        self.rng = np.random.default_rng(s)
        self.torch_gen = torch.Generator(device=self.device).manual_seed(s + 1337)
        self.inner.reset(seed=s)
        self._assign_opponents(np.ones(self.num_agents, dtype=bool))
        self._advance_opponents()

        self.observations[:] = self.inner.observations
        self.rewards[:] = 0.0
        self.terminals[:] = False
        self.truncations[:] = False
        return self.observations, []

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        actions_i32 = np.asarray(actions, dtype=np.int32).reshape(self.num_agents)
        all_ones = np.ones(self.num_agents, dtype=np.uint8)

        # 1. Execute learner actions on all lanes
        self.inner.step_masked(actions_i32, all_ones)

        # 2. Synchronously execute opponent turns (if game didn't end and learner isn't discarding)
        self._advance_opponents()

        # 3. Capture learner-seat terminal rewards & flags BEFORE resetting finished lanes
        _curr, _seats, dones = self.inner.get_turn_info()
        done_mask = dones != 0
        rewards_out = np.where(done_mask, self.inner.rewards, 0.0).astype(np.float32)
        terminals_out = done_mask.astype(bool)

        if done_mask.any():
            for i in np.flatnonzero(done_mask):
                lane_entry = self.lane_opp[int(i)]
                if lane_entry is not None:
                    self.pool.record_result(lane_entry, float(rewards_out[i]))
                ep = self.inner.get_last_episode_info(int(i))
                self.completed_games += 1
                if ep.get("cap_hit", 0):
                    self.cap_hits += 1
            self._assign_opponents(done_mask)
            self.inner.reset_lanes(done_mask.astype(np.uint8))
            self._advance_opponents()

        self.observations[:] = self.inner.observations
        self.rewards[:] = rewards_out
        self.terminals[:] = terminals_out
        self.truncations[:] = False

        self.step_counter += 1
        infos: list[dict[str, Any]] = []
        if self.log_interval > 0 and self.step_counter % self.log_interval == 0:
            log = self.inner.flush_log()
            if log:
                infos.append(log)

        return self.observations, self.rewards, self.terminals, self.truncations, infos

    def close(self) -> None:
        self.inner.close()


def eval_head_to_head(
    ckpt_a: Path,
    ckpt_b: Path,
    split: str = "holdout",
    num_deals: int = 512,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    """Exact paired seat-swapped policy-vs-policy evaluation using opponent='external'."""
    t0 = time.monotonic()
    deal_seeds = get_deal_seeds(split, num_deals)

    pol_a, sha_a = load_wrapped_policy(ckpt_a, obs_dim=OBS_DIM, device=device)
    pol_b, sha_b = load_wrapped_policy(ckpt_b, obs_dim=OBS_DIM, device=device)

    jobs: list[tuple[int, int]] = []
    for d in deal_seeds:
        jobs.append((d, 0))  # A is seat 0, B is seat 1
        jobs.append((d, 1))  # A is seat 1, B is seat 0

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
        for start in range(0, len(jobs), n_lanes):
            chunk = jobs[start : start + n_lanes]
            k = len(chunk)
            pad_deals = [c[0] for c in chunk] + [chunk[-1][0]] * (n_lanes - k)
            pad_seats = [c[1] for c in chunk] + [chunk[-1][1]] * (n_lanes - k)

            env.reset_deals(pad_deals, seats=pad_seats)
            active = np.array([i < k for i in range(n_lanes)], dtype=bool)

            while active.any():
                curr, seats_a, dones = env.get_turn_info()
                alive = active & (dones == 0)
                if not alive.any():
                    break

                a_lanes = np.flatnonzero(alive & (curr == seats_a))
                b_lanes = np.flatnonzero(alive & (curr != seats_a))

                with torch.no_grad():
                    if len(a_lanes) > 0:
                        obs_a = torch.as_tensor(env.observations[a_lanes], dtype=torch.float32, device=device)
                        actions[a_lanes] = pol_a.act_greedy(obs_a).cpu().numpy().astype(np.int32)
                    if len(b_lanes) > 0:
                        obs_b = torch.as_tensor(env.observations[b_lanes], dtype=torch.float32, device=device)
                        actions[b_lanes] = pol_b.act_greedy(obs_b).cpu().numpy().astype(np.int32)

                env.step_masked(actions, alive.astype(np.uint8))

                _, _, dones_after = env.get_turn_info()
                newly_done = active & (dones_after != 0)
                for i in np.flatnonzero(newly_done):
                    per_job[chunk[int(i)]] = env.get_last_episode_info(int(i))
                    active[int(i)] = False
    finally:
        env.close()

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
        "ckpt_a": str(ckpt_a),
        "ckpt_b": str(ckpt_b),
        "sha_a": sha_a,
        "sha_b": sha_b,
        "split": split,
        "num_deals": n,
        "num_games": 2 * n,
        "seed_base": DEV_SEED_BASE if split == "dev" else HOLDOUT_SEED_BASE,
        "eval_sec": round(time.monotonic() - t0, 4),
        "winrate_a": wr,
        "seat0_winrate_a": float(np.mean(s0_scores)),
        "seat1_winrate_a": float(np.mean(s1_scores)),
        "se": se,
        "ci_95_half": half,
        "ci_95_low": wr - half,
        "ci_95_high": wr + half,
        "wins_a": int(wins),
        "draws": int(draws),
        "losses_a": int(losses),
        "cap_rate": float(np.mean(s0_caps + s1_caps)),
        "seat0_cap_rate": float(np.mean(s0_caps)),
        "seat1_cap_rate": float(np.mean(s1_caps)),
        "mean_episode_length": float(np.mean(ep_lens)),
        "mean_half_turns": float(np.mean(half_turns)),
        "per_deal": per_deal,
    }


def record_h2h_replay(
    ckpt_a: Path,
    ckpt_b: Path,
    deal_seed: int,
    seat_a: int,
    out_html: Path,
    label_a: str = "PolicyA",
    label_b: str = "PolicyB",
) -> dict[str, Any]:
    """Record a seeded head-to-head match between two checkpoints and render standalone HTML."""
    from replay import decode_obs, format_action, render_html

    pol_a, _ = load_wrapped_policy(ckpt_a, obs_dim=OBS_DIM, device="cpu")
    pol_b, _ = load_wrapped_policy(ckpt_b, obs_dim=OBS_DIM, device="cpu")

    env = SplendorEnv(num_envs=1, opponent="external", seat_mode="balanced", auto_reset=False)
    frames: list[dict[str, Any]] = []
    try:
        env.set_trace(True, 0)
        env.reset_deals([deal_seed], seats=[seat_a])
        step_idx = 0
        while True:
            curr, seats, dones = env.get_turn_info()
            if dones[0] or step_idx >= 1024:
                break
            obs0 = env.observations[0].copy()
            obs_t = torch.as_tensor(env.observations, dtype=torch.float32)
            is_a = int(curr[0]) == int(seats[0])
            pol = pol_a if is_a else pol_b
            with torch.no_grad():
                logits, val = pol.forward_eval(obs_t)
                action = int(logits.argmax(dim=-1).item())
                value_est = float(val.item())
            if is_a:
                frame = decode_obs(obs0)
                frame["step"] = len(frames)
                frame["action"] = action
                frame["action_text"] = format_action(action)
                frame["value_est"] = round(value_est, 4)
                frames.append(frame)
            env.step_masked(np.array([action], dtype=np.int32), np.array([1], dtype=np.uint8))
            step_idx += 1

        ep_info = env.get_last_episode_info(0)
        trace = env.get_trace(0)
        # Ensure terminal frame stays in seat_a's perspective even if opponent made final move
        term_obs = env.observations[0].copy()
        final_frame = decode_obs(term_obs)
        curr_end, seats_end, _ = env.get_turn_info()
        if int(curr_end[0]) != int(seats_end[0]):
            s_prev = final_frame["self"]
            o_prev = final_frame["opp"]
            final_frame["self"] = {
                "gems": o_prev["gems"],
                "bonuses": o_prev["bonuses"],
                "pts": int(ep_info.get("points_self", o_prev["pts"])),
                "purchased": int(ep_info.get("cards_self", o_prev["purchased"])),
                "reserved": [],
            }
            final_frame["opp"] = {
                "gems": s_prev["gems"],
                "bonuses": s_prev["bonuses"],
                "pts": int(ep_info.get("points_opp", s_prev["pts"])),
                "purchased": int(ep_info.get("cards_opp", s_prev["purchased"])),
                "num_reserved": len(s_prev["reserved"]),
            }
        final_frame["step"] = len(frames)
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
    data = {
        "title": f"Splendor H2H Replay — {label_a} (Seat {seat_a}) vs {label_b} (Deal #{deal_seed})",
        "label": label_a,
        "opponent": label_b.removesuffix("Bot"),
        "deal_seed": int(deal_seed),
        "seat": int(seat_a),
        "outcome": ep_info,
        "trace_len": len(formatted_trace),
        "trace": formatted_trace,
        "frames": frames,
    }
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_html(data), encoding="utf-8")
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired seat-swapped head-to-head policy evaluator.")
    parser.add_argument("--ckpt-a", type=Path, required=True)
    parser.add_argument("--ckpt-b", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "holdout"], default="holdout")
    parser.add_argument("--num-deals", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = eval_head_to_head(
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        split=args.split,
        num_deals=args.num_deals,
        batch_size=args.batch_size,
        device=args.device,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[H2H {args.split}] deals={res['num_deals']} sec={res['eval_sec']:.2f} | "
        f"wr_a={res['winrate_a']:.4f} ± {res['ci_95_half']:.4f} "
        f"[{res['ci_95_low']:.4f}, {res['ci_95_high']:.4f}] "
        f"(s0={res['seat0_winrate_a']:.4f}, s1={res['seat1_winrate_a']:.4f}, cap={res['cap_rate']:.4f})"
    )


if __name__ == "__main__":
    main()
