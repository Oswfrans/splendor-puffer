"""AlphaZero / Expert Iteration (ExIt) flywheel for 2-player Splendor.

Loops over generations:
  1. Generate self-play games with `champion + NeuralPUCT(sims)` using C99 batched
     SO-ISMCTS (`binding.puct_*`), root Dirichlet noise, and opening temperature.
  2. Store `(obs, pi_puct, z_outcome, q_root, q_valid)` in a rolling replay buffer
     (exact acting-player perspective on all turns including DISCARD).
  3. Distill `policy` (`MaskedPolicyWrapper`) with masked cross-entropy against
     `pi_puct` + Huber value loss against `0.7 * z + 0.3 * q_root` (or `z` when
     `q_valid == 0`).
  4. Gate strictly on `dev` deals (`100_000..`) — NEVER touches `holdout` (`1_000_000..`).
  5. Log every generation to `exit_results.tsv` and promote when `wr_vs_champ > 0.50`
     with `cap_rate <= 0.01`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from env import binding
from env.splendor_env import NUM_ACTIONS, OBS_DIM, OBS_META_START, SplendorEnv
from eval import (
    _load_policy_module_from_source,
    evaluate_checkpoint,
    load_wrapped_policy,
)
from neural_puct import NeuralPUCTAgent, _make_move_seed, eval_neural_puct_vs_policy
import selfplay
from wrapper import MaskedPolicyWrapper, file_sha256, state_dict_sha256

OBS_ROUND_IDX: int = OBS_META_START + 9
# Strictly disjoint from dev (100_000..999_999) and holdout (1_000_000..~10_000_000)
TRAIN_SEED_BASE: int = 50_000_000

EXIT_TSV_COLUMNS = [
    "gen",
    "ckpt",
    "ckpt_sha",
    "puct_sims",
    "games_gen",
    "positions_gen",
    "buffer_positions",
    "gen_sec",
    "train_sec",
    "policy_loss",
    "value_loss",
    "dev_wr_vs_champ",
    "dev_wr_vs_r3",
    "dev_wr_mcts256",
    "dev_puct64_vs_champ",
    "cap_rate",
    "promoted",
]


def save_exit_bundle(
    path: Path,
    wrapped_policy: MaskedPolicyWrapper,
    obs_dim: int,
    policy_config: dict[str, Any],
    policy_source: str,
    gen: int,
    seed: int,
) -> None:
    bundle = {
        "state_dict": wrapped_policy.state_dict(),
        "obs_dim": int(obs_dim),
        "num_actions": NUM_ACTIONS,
        "policy_config": dict(policy_config),
        "policy_source": policy_source,
        "exit_gen": int(gen),
        "seed": int(seed),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, path)


def generate_puct_games(
    ckpt_path: Path,
    num_games: int,
    puct_sims: int = 64,
    c_puct: float = 1.5,
    batch_size: int = 64,
    dirichlet_alpha: float = 0.3,
    dirichlet_eps: float = 0.20,
    pi_temp: float = 1.0,
    gen_seed: int = 50_000_000,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Generate `num_games` self-play games with `ckpt + NeuralPUCT` and return dataset arrays."""
    torch.set_num_threads(8)
    pol, _ = load_wrapped_policy(ckpt_path, obs_dim=OBS_DIM, device=device)

    n_lanes = min(int(batch_size), int(num_games))
    # seat_mode="seat0" => learner_seat == 0 on every lane, so terminal reward is ALWAYS Seat 0's (+1/0/-1)
    env = SplendorEnv(
        num_envs=n_lanes,
        opponent="external",
        seat_mode="seat0",
        log_interval=100_000,
        auto_reset=False,
    )

    rng = np.random.default_rng(int(gen_seed))
    next_deal = int(gen_seed)

    # Per-lane in-flight trajectories
    lane_trajs: list[list[tuple[np.ndarray, np.ndarray, int, float, int]]] = [
        [] for _ in range(n_lanes)
    ]
    lane_deals = np.zeros(n_lanes, dtype=np.int64)
    lane_moves = np.zeros(n_lanes, dtype=np.int64)

    all_obs: list[np.ndarray] = []
    all_pi: list[np.ndarray] = []
    all_z: list[np.ndarray] = []
    all_q: list[np.ndarray] = []
    all_qv: list[np.ndarray] = []

    puct_h = binding.puct_create(n_lanes, max(1, int(puct_sims)))
    obs_buf = np.zeros((n_lanes, OBS_DIM), dtype=np.float32)
    need_eval = np.zeros(n_lanes, dtype=np.uint8)
    priors_buf = np.zeros((n_lanes, NUM_ACTIONS), dtype=np.float32)
    values_buf = np.zeros(n_lanes, dtype=np.float32)
    pi_buf = np.zeros((n_lanes, NUM_ACTIONS), dtype=np.float32)
    q_buf = np.zeros(n_lanes, dtype=np.float32)
    visits_buf = np.zeros(n_lanes, dtype=np.int32)
    actions = np.zeros(n_lanes, dtype=np.int32)

    games_started = 0
    games_finished = 0
    cap_hits = 0

    try:
        init_deals = [next_deal + i for i in range(n_lanes)]
        next_deal += n_lanes
        lane_deals[:] = init_deals
        games_started = n_lanes
        env.reset_deals(init_deals, seats=[0] * n_lanes)
        active = np.ones(n_lanes, dtype=bool)

        while games_finished < num_games:
            curr, _seats, dones = env.get_turn_info()
            alive = active & (dones == 0)
            if not alive.any():
                break

            seeds = np.array(
                [
                    _make_move_seed(int(lane_deals[i]), int(lane_moves[i]), int(curr[i]))
                    for i in range(n_lanes)
                ],
                dtype=np.uint64,
            )
            alive_u8 = alive.astype(np.uint8)
            binding.puct_begin(puct_h, env.c_envs, alive_u8, int(puct_sims), float(c_puct), seeds)

            # sims + 1 calls: step 0 = root eval (with Dirichlet noise), steps 1..sims = leaves
            with torch.no_grad():
                for sim_step in range(int(puct_sims) + 1):
                    eval_cnt = binding.puct_select_leaves(puct_h, env.c_envs, obs_buf, need_eval)
                    if eval_cnt > 0:
                        idx = np.flatnonzero(need_eval)
                        obs_t = torch.as_tensor(obs_buf[idx], dtype=torch.float32, device=device)
                        masked_logits, vals = pol.forward_eval(obs_t)
                        priors_np = torch.softmax(masked_logits, dim=-1).cpu().numpy().astype(np.float32)
                        vals_np = vals.reshape(-1).clamp(-1.0, 1.0).cpu().numpy().astype(np.float32)

                        if sim_step == 0 and dirichlet_eps > 0.0:
                            for local_j, lane_i in enumerate(idx):
                                legal = obs_buf[lane_i, -NUM_ACTIONS:] > 0.5
                                k_leg = int(legal.sum())
                                if k_leg > 1:
                                    noise = rng.dirichlet(
                                        np.full(k_leg, dirichlet_alpha, dtype=np.float64)
                                    ).astype(np.float32)
                                    p_row = priors_np[local_j]
                                    p_row[legal] = (1.0 - dirichlet_eps) * p_row[legal] + dirichlet_eps * noise
                                    p_row[~legal] = 0.0
                                    s = float(p_row.sum())
                                    if s > 0.0:
                                        p_row /= s

                        priors_buf[idx] = priors_np
                        values_buf[idx] = vals_np
                        binding.puct_backup(puct_h, priors_buf, values_buf)

            # Extract visit proportions (temperature=pi_temp) as policy distillation target
            binding.puct_root_policy(puct_h, pi_buf, float(pi_temp))
            binding.puct_root_values(puct_h, q_buf, visits_buf)

            # Record decision + sample move using turn-based temperature schedule
            for i in np.flatnonzero(alive):
                obs_i = env.observations[i].copy()
                pi_i = pi_buf[i].copy()
                mover_i = int(curr[i])
                q_i = float(q_buf[i])
                qv_i = 1 if int(visits_buf[i]) > 0 else 0
                lane_trajs[i].append((obs_i, pi_i, mover_i, q_i, qv_i))

                # Play temperature: 1.0 on turns 0..11, 0.2 on 12..17, argmax 18+
                turn_num = int(round(float(obs_i[OBS_ROUND_IDX]) * 100.0))
                if turn_num <= 11:
                    probs = pi_i.astype(np.float64)
                    probs /= probs.sum()
                    act = int(rng.choice(NUM_ACTIONS, p=probs))
                elif turn_num <= 17:
                    nz = pi_i > 0.0
                    p_sub = np.power(pi_i[nz].astype(np.float64), 5.0)
                    p_sub /= p_sub.sum()
                    act = int(rng.choice(np.flatnonzero(nz), p=p_sub))
                else:
                    act = int(np.argmax(pi_i))
                actions[i] = act

            env.step_masked(actions, alive_u8)
            lane_moves[alive] += 1

            _, _, dones_after = env.get_turn_info()
            newly_done = active & (dones_after != 0)
            if newly_done.any():
                reset_mask = np.zeros(n_lanes, dtype=np.uint8)
                reset_deals_arr = np.zeros(n_lanes, dtype=np.int64)
                reset_seats_arr = np.zeros(n_lanes, dtype=np.int32)

                for i in np.flatnonzero(newly_done):
                    ep = env.get_last_episode_info(int(i))
                    seat0_rew = float(ep.get("reward", 0.0))
                    if ep.get("cap_hit", 0):
                        cap_hits += 1

                    traj = lane_trajs[i]
                    if traj:
                        obs_g = np.stack([t[0] for t in traj], axis=0)
                        pi_g = np.stack([t[1] for t in traj], axis=0)
                        # Exact acting-player perspective (immune to DISCARD & final-round parity)
                        z_g = np.array(
                            [seat0_rew if t[2] == 0 else -seat0_rew for t in traj],
                            dtype=np.float32,
                        )
                        q_g = np.array([t[3] for t in traj], dtype=np.float32)
                        qv_g = np.array([t[4] for t in traj], dtype=np.uint8)

                        all_obs.append(obs_g)
                        all_pi.append(pi_g)
                        all_z.append(z_g)
                        all_q.append(q_g)
                        all_qv.append(qv_g)

                    lane_trajs[i] = []
                    games_finished += 1

                    if games_started < num_games:
                        d_new = next_deal
                        next_deal += 1
                        lane_deals[i] = d_new
                        lane_moves[i] = 0
                        reset_mask[i] = 1
                        reset_deals_arr[i] = d_new
                        reset_seats_arr[i] = 0
                        games_started += 1
                    else:
                        active[i] = False

                if reset_mask.any():
                    env.reset_lanes(
                        reset_mask,
                        deal_seeds=reset_deals_arr.tolist(),
                        seats=reset_seats_arr.tolist(),
                    )
    finally:
        binding.puct_destroy(puct_h)
        env.close()

    return {
        "obs": np.concatenate(all_obs, axis=0),
        "pi": np.concatenate(all_pi, axis=0),
        "z": np.concatenate(all_z, axis=0),
        "q": np.concatenate(all_q, axis=0),
        "q_valid": np.concatenate(all_qv, axis=0),
        "games": np.array([games_finished], dtype=np.int64),
        "cap_hits": np.array([cap_hits], dtype=np.int64),
    }


def load_rolling_buffer(
    buffer_dir: Path,
    window_gens: int = 4,
    max_positions: int = 800_000,
    max_gen: int | None = None,
) -> dict[str, np.ndarray]:
    files = sorted(buffer_dir.glob("gen_*.npz"))
    if max_gen is not None:
        filtered = []
        for f in files:
            try:
                g_num = int(f.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            if g_num <= max_gen:
                filtered.append(f)
        files = filtered
    files = files[-int(window_gens) :]
    if not files:
        raise RuntimeError(f"No gen_*.npz files found in {buffer_dir}")
    obs_l, pi_l, z_l, q_l, qv_l = [], [], [], [], []
    for f in files:
        d = np.load(f)
        obs_l.append(d["obs"])
        pi_l.append(d["pi"])
        z_l.append(d["z"])
        q_l.append(d["q"])
        qv_l.append(d["q_valid"])
    obs = np.concatenate(obs_l, axis=0)
    pi = np.concatenate(pi_l, axis=0)
    z = np.concatenate(z_l, axis=0)
    q = np.concatenate(q_l, axis=0)
    qv = np.concatenate(qv_l, axis=0)
    if len(obs) > max_positions:
        obs = obs[-max_positions:]
        pi = pi[-max_positions:]
        z = z[-max_positions:]
        q = q[-max_positions:]
        qv = qv[-max_positions:]
    return {"obs": obs, "pi": pi, "z": z, "q": q, "q_valid": qv}


def distill_network(
    init_ckpt: Path | None,
    policy_file: Path | None,
    buffer: dict[str, np.ndarray],
    out_ckpt: Path,
    gen: int,
    seed: int = 42,
    epochs: int = 4,
    batch_size: int = 1024,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    value_coef: float = 0.5,
    q_blend: float = 0.3,
    device: str = "cpu",
) -> dict[str, float]:
    """Train policy + value heads on rolling PUCT buffer and save self-contained checkpoint."""
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if policy_file is not None:
        # Fresh architecture from policy_file (e.g., mid-flywheel capacity upgrade)
        policy_source = policy_file.read_text(encoding="utf-8")
        mod = _load_policy_module_from_source(policy_source, str(policy_file))
        policy_config = dict(getattr(mod, "POLICY_CONFIG", {}))
        base = mod.build_policy(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, **policy_config)
        wrapped = MaskedPolicyWrapper(base, num_actions=NUM_ACTIONS).to(device)
    else:
        assert init_ckpt is not None
        raw = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        policy_source = raw["policy_source"]
        policy_config = dict(raw.get("policy_config", {}))
        wrapped, _ = load_wrapped_policy(init_ckpt, obs_dim=OBS_DIM, device=device)

    wrapped.train()

    obs_t = torch.from_numpy(buffer["obs"])
    pi_t = torch.from_numpy(buffer["pi"])
    z_t = torch.from_numpy(buffer["z"])
    q_t = torch.from_numpy(buffer["q"])
    qv_t = torch.from_numpy(buffer["q_valid"])

    # Sanity check: zero probability mass on illegal actions in pi_t
    legal_mask = obs_t[:, -NUM_ACTIONS:] > 0.5
    illegal_mass = float((pi_t * (~legal_mask).float()).abs().max().item())
    if illegal_mass > 1e-6:
        raise AssertionError(f"Replay buffer pi_puct has illegal mass {illegal_mass:.3e}!")

    n = obs_t.shape[0]
    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch

    opt = torch.optim.AdamW(wrapped.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    rng = np.random.default_rng(seed + gen * 97)
    last_pl = 0.0
    last_vl = 0.0

    for _ep in range(epochs):
        perm = rng.permutation(n)
        ep_pl = 0.0
        ep_vl = 0.0
        ep_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            ob = obs_t[idx].to(device)
            pi = pi_t[idx].to(device)
            z = z_t[idx].to(device)
            q = q_t[idx].to(device)
            qv = qv_t[idx].to(device)

            masked_logits, vals = wrapped(ob)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            p_loss = -(pi * log_probs).sum(dim=-1).mean()

            target_v = torch.where(qv > 0, (1.0 - q_blend) * z + q_blend * q, z)
            v_loss = F.smooth_l1_loss(vals.reshape(-1), target_v)

            loss = p_loss + value_coef * v_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_pl += float(p_loss.item())
            ep_vl += float(v_loss.item())
            ep_batches += 1

        last_pl = ep_pl / max(1, ep_batches)
        last_vl = ep_vl / max(1, ep_batches)

    for name, param in wrapped.named_parameters():
        if not bool(torch.isfinite(param).all().item()):
            raise RuntimeError(f"Non-finite parameter after ExIt distillation: {name}")

    wrapped.eval()
    save_exit_bundle(
        path=out_ckpt,
        wrapped_policy=wrapped,
        obs_dim=OBS_DIM,
        policy_config=policy_config,
        policy_source=policy_source,
        gen=gen,
        seed=seed,
    )
    return {"policy_loss": last_pl, "value_loss": last_vl}


def append_exit_tsv(tsv_path: Path, row: dict[str, Any]) -> None:
    if not tsv_path.exists() or tsv_path.stat().st_size == 0:
        tsv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tsv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter="\t", lineterminator="\n").writerow(EXIT_TSV_COLUMNS)
    with open(tsv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerow(
            [row.get(c, "NA") for c in EXIT_TSV_COLUMNS]
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AlphaZero / Expert Iteration flywheel.")
    parser.add_argument("--init-ckpt", type=Path, required=True, help="Starting G0 champion checkpoint")
    parser.add_argument("--anchor-ckpt", type=Path, default=None, help="Fixed R3 anchor for dev tracking")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/exit_flywheel"))
    parser.add_argument("--tsv", type=Path, default=Path("exit_results.tsv"))
    parser.add_argument("--start-gen", type=int, default=1)
    parser.add_argument("--num-gens", type=int, default=1)
    parser.add_argument("--max-wall-sec", type=float, default=9000.0, help="Hard wall-clock stop for loop")
    parser.add_argument("--games", type=int, default=5000, help="Self-play games per generation")
    parser.add_argument("--puct-sims", type=int, default=64)
    parser.add_argument("--scale-sims-gen", type=int, default=4, help="Gen at which to bump puct_sims")
    parser.add_argument("--scale-sims-to", type=int, default=96)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--pi-temp", type=float, default=1.0, help="Root policy target temperature")
    parser.add_argument("--dirichlet-eps", type=float, default=0.20, help="Root Dirichlet noise epsilon")
    parser.add_argument("--window-gens", type=int, default=4)
    parser.add_argument("--max-buffer", type=int, default=800_000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--policy-file", type=Path, default=None, help="Optional fresh architecture file to distill")
    parser.add_argument("--dev-h2h-deals", type=int, default=128)
    parser.add_argument("--dev-mcts-deals", type=int, default=64)
    parser.add_argument("--dev-puct-deals", type=int, default=64)
    parser.add_argument("--skip-generate", action="store_true", default=False, help="Distill directly from existing buffer")
    parser.add_argument("--seed", type=int, default=400)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start_gen < 0:
        raise ValueError(f"start_gen must be >= 0, got {args.start_gen}")
    out_dir = args.out_dir
    buf_dir = out_dir / "buffer"
    ckpt_dir = out_dir / "ckpts"
    buf_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    anchor_ckpt = args.anchor_ckpt or args.init_ckpt
    champ_ckpt = out_dir / "champion.pt"
    if not champ_ckpt.exists():
        shutil.copy2(args.init_ckpt, champ_ckpt)

    t_loop_start = time.monotonic()
    no_improve_streak = 0

    for gen in range(args.start_gen, args.start_gen + args.num_gens):
        if gen > args.start_gen and (time.monotonic() - t_loop_start) >= args.max_wall_sec:
            print(f"[EXIT STOP] Reached max_wall_sec={args.max_wall_sec:.0f}s before G{gen}.", flush=True)
            break

        sims = args.scale_sims_to if (args.scale_sims_gen > 0 and gen >= args.scale_sims_gen) else args.puct_sims
        t0 = time.monotonic()

        if not args.skip_generate:
            print(
                f"[EXIT G{gen:02d}] Generating {args.games} PUCT({sims}) games from {champ_ckpt} ...",
                flush=True,
            )
            gen_seed = TRAIN_SEED_BASE + gen * 1_000_000 + args.seed
            if gen_seed < TRAIN_SEED_BASE:
                raise ValueError(f"gen_seed={gen_seed} < TRAIN_SEED_BASE={TRAIN_SEED_BASE}")
            data = generate_puct_games(
                ckpt_path=champ_ckpt,
                num_games=args.games,
                puct_sims=sims,
                c_puct=args.c_puct,
                dirichlet_eps=args.dirichlet_eps,
                pi_temp=args.pi_temp,
                gen_seed=gen_seed,
            )
            gen_sec = time.monotonic() - t0
            npz_path = buf_dir / f"gen_{gen:03d}.npz"
            np.savez(
                npz_path,
                obs=data["obs"],
                pi=data["pi"],
                z=data["z"],
                q=data["q"],
                q_valid=data["q_valid"],
            )
            games_gen = int(data["games"][0])
            pos_gen = int(len(data["obs"]))
            gen_cap = int(data["cap_hits"][0]) / max(1, games_gen)
            print(
                f"[EXIT G{gen:02d}] Generated {games_gen} games ({pos_gen:,} pos, cap={gen_cap:.4f}) "
                f"in {gen_sec:.1f}s ({games_gen/max(gen_sec,1e-6):.1f} g/s)",
                flush=True,
            )
        else:
            gen_sec = 0.0
            games_gen = 0
            pos_gen = 0

        t1 = time.monotonic()
        buf = load_rolling_buffer(
            buf_dir, window_gens=args.window_gens, max_positions=args.max_buffer, max_gen=gen
        )
        cand_ckpt = ckpt_dir / f"gen_{gen:03d}.pt"
        losses = distill_network(
            init_ckpt=None if args.policy_file is not None else champ_ckpt,
            policy_file=args.policy_file,
            buffer=buf,
            out_ckpt=cand_ckpt,
            gen=gen,
            seed=args.seed + gen,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        train_sec = time.monotonic() - t1
        cand_sha = file_sha256(cand_ckpt)[:12]

        # Dev gate (strictly split="dev", deals 100_000..)
        h2h_champ = selfplay.eval_head_to_head(
            cand_ckpt, champ_ckpt, split="dev", num_deals=args.dev_h2h_deals
        )
        h2h_r3 = selfplay.eval_head_to_head(
            cand_ckpt, anchor_ckpt, split="dev", num_deals=args.dev_h2h_deals
        )
        m256 = evaluate_checkpoint(
            cand_ckpt, split="dev", num_deals=args.dev_mcts_deals, opponents=("mcts",), mcts_sims=256
        )["opponents"]["mcts"]

        wr_champ = float(h2h_champ["winrate_a"])
        wr_r3 = float(h2h_r3["winrate_a"])
        wr_m256 = float(m256["winrate"])
        max_cap = max(float(h2h_champ["cap_rate"]), float(h2h_r3["cap_rate"]), float(m256["cap_rate"]))
        promoted = (wr_champ > 0.50) and (max_cap <= 0.01)

        puct_vs_champ_str = "NA"
        puct_wr_val: float | None = None
        if args.dev_puct_deals > 0 and (promoted or gen % 2 == 0 or args.policy_file is not None):
            p_res = eval_neural_puct_vs_policy(
                cand_ckpt,
                champ_ckpt,
                puct_sims_a=64,
                puct_sims_b=64,
                c_puct=args.c_puct,
                split="dev",
                num_deals=args.dev_puct_deals,
            )
            puct_wr_val = float(p_res["winrate"])
            puct_vs_champ_str = f"{puct_wr_val:.4f}"

        # Promote if raw beats champ OR (PUCT64 clearly beats champ >52% with raw >=48%) and cap<=1%
        if not promoted and puct_wr_val is not None and puct_wr_val > 0.52 and wr_champ >= 0.48 and max_cap <= 0.01:
            promoted = True

        if promoted:
            shutil.copy2(cand_ckpt, champ_ckpt)
            no_improve_streak = 0
        else:
            no_improve_streak += 1

        row = {
            "gen": f"G{gen:02d}",
            "ckpt": str(cand_ckpt),
            "ckpt_sha": cand_sha,
            "puct_sims": sims,
            "games_gen": games_gen,
            "positions_gen": pos_gen,
            "buffer_positions": int(len(buf["obs"])),
            "gen_sec": f"{gen_sec:.1f}",
            "train_sec": f"{train_sec:.1f}",
            "policy_loss": f"{losses['policy_loss']:.4f}",
            "value_loss": f"{losses['value_loss']:.4f}",
            "dev_wr_vs_champ": f"{wr_champ:.4f}",
            "dev_wr_vs_r3": f"{wr_r3:.4f}",
            "dev_wr_mcts256": f"{wr_m256:.4f}",
            "dev_puct64_vs_champ": puct_vs_champ_str,
            "cap_rate": f"{max_cap:.4f}",
            "promoted": "yes" if promoted else "no",
        }
        append_exit_tsv(args.tsv, row)
        print(
            f"[EXIT G{gen:02d} {'PROMOTED' if promoted else 'HELD    '}] "
            f"pl={losses['policy_loss']:.4f} vl={losses['value_loss']:.4f} | "
            f"vs_champ={wr_champ:.4f} vs_r3={wr_r3:.4f} mcts256={wr_m256:.4f} "
            f"puct64={puct_vs_champ_str} cap={max_cap:.4f} (streak={no_improve_streak})",
            flush=True,
        )

        if no_improve_streak >= 3:
            print("[EXIT STOP] 3 consecutive generations without dev improvement.", flush=True)
            break


if __name__ == "__main__":
    main()
