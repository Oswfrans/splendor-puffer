"""Round 3: PFSP Pure-Terminal Self-Play trainer for 2-player Splendor.

Warm-starts explicitly from a logged checkpoint (e.g. `runs/r2_final_600s/final.pt`),
trains with PURE TERMINAL win/loss rewards (`shaping = 0.0`) against a PFSP
opponent pool via `SelfPlayVecEnv`, saves periodic self-contained checkpoints,
and selects the best checkpoint strictly on `dev` deals (`100_000..`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pufferlib.pufferl as pufferl
import pufferlib.vector
import torch

from env.splendor_env import OBS_DIM
from eval import evaluate_checkpoint, load_wrapped_policy
import selfplay
from train import build_pufferl_config
from wrapper import (
    NUM_ACTIONS,
    MaskedPolicyWrapper,
    assert_ppo_ratio_unity,
    file_sha256,
    state_dict_sha256,
)

SELFPLAY_CONFIG: dict[str, Any] = {
    "envs_per_worker": 64,
    "seat_mode": "balanced",
    "log_interval": 128,
    "device": "cpu",
    "torch_num_threads": 8,
    "optimizer": "adam",
    "learning_rate": 1.5e-4,
    "anneal_lr": True,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "update_epochs": 3,
    "clip_coef": 0.15,
    "vf_coef": 0.5,
    "vf_clip_coef": 0.2,
    "max_grad_norm": 0.5,
    "ent_coef": 0.006,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-5,
    "batch_size": 4096,
    "minibatch_size": 512,
    "max_minibatch_size": 4096,
    "bptt_horizon": 64,
    "vtrace_rho_clip": 1.0,
    "vtrace_c_clip": 1.0,
    "prio_alpha": 0.0,
    "prio_beta0": 1.0,
    "total_timesteps": 5_000_000,
    "checkpoint_interval": 100_000,
    "precision": "float32",
    "compile": False,
    "compile_mode": "default",
    "compile_fullgraph": False,
    "cpu_offload": False,
    "torch_deterministic": True,
    "use_rnn": False,
    # PFSP pool settings
    "max_snapshots": 8,
    "pfsp_power": 2.0,
    "anchor_prob": 0.20,
    "snapshot_interval": 120,
    "opp_temperature": 0.5,
    "opp_stochastic_frac": 0.5,
}


def save_sp_bundle(
    path: Path,
    wrapped_policy: MaskedPolicyWrapper,
    init_bundle_meta: dict[str, Any],
    seed: int,
    updates: int,
) -> None:
    bundle = {
        "state_dict": wrapped_policy.state_dict(),
        "obs_dim": int(init_bundle_meta["obs_dim"]),
        "num_actions": NUM_ACTIONS,
        "policy_config": dict(init_bundle_meta["policy_config"]),
        "policy_source": init_bundle_meta["policy_source"],
        "seed": int(seed),
        "selfplay_updates": int(updates),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, path)


def eval_dev_checkpoint(
    ckpt_path: Path,
    anchor_ckpt: Path,
    dev_h2h_deals: int = 128,
    dev_mcts64_deals: int = 64,
    dev_mcts256_deals: int = 32,
) -> dict[str, Any]:
    h2h = selfplay.eval_head_to_head(
        ckpt_a=ckpt_path,
        ckpt_b=anchor_ckpt,
        split="dev",
        num_deals=dev_h2h_deals,
    )
    m64 = evaluate_checkpoint(
        ckpt_path=ckpt_path,
        split="dev",
        num_deals=dev_mcts64_deals,
        opponents=("mcts",),
        mcts_sims=64,
    )["opponents"]["mcts"]
    m256 = evaluate_checkpoint(
        ckpt_path=ckpt_path,
        split="dev",
        num_deals=dev_mcts256_deals,
        opponents=("mcts",),
        mcts_sims=256,
    )["opponents"]["mcts"]
    return {
        "ckpt": str(ckpt_path),
        "dev_wr_vs_anchor": round(float(h2h["winrate_a"]), 4),
        "dev_h2h_s0": round(float(h2h["seat0_winrate_a"]), 4),
        "dev_h2h_s1": round(float(h2h["seat1_winrate_a"]), 4),
        "dev_h2h_ci95": [round(float(h2h["ci_95_low"]), 4), round(float(h2h["ci_95_high"]), 4)],
        "dev_h2h_cap": round(float(h2h["cap_rate"]), 4),
        "dev_wr_mcts64": round(float(m64["winrate"]), 4),
        "dev_mcts64_cap": round(float(m64["cap_rate"]), 4),
        "dev_wr_mcts256": round(float(m256["winrate"]), 4),
        "dev_mcts256_s0": round(float(m256["seat0_winrate"]), 4),
        "dev_mcts256_s1": round(float(m256["seat1_winrate"]), 4),
        "dev_mcts256_cap": round(float(m256["cap_rate"]), 4),
        # Composite dev selection score (penalize any cap rate)
        "composite_dev_score": round(
            0.40 * float(h2h["winrate_a"])
            + 0.30 * float(m64["winrate"])
            + 0.30 * float(m256["winrate"])
            - 0.50 * max(float(h2h["cap_rate"]), float(m64["cap_rate"]), float(m256["cap_rate"])),
            4,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PFSP pure-terminal self-play PPO trainer.")
    parser.add_argument("--init-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument("--budget-sec", type=float, default=600.0)
    parser.add_argument("--eval-interval-sec", type=float, default=120.0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--snapshot-interval", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    puffer_dir = args.out_dir / "puffer_logs"
    puffer_dir.mkdir(parents=True, exist_ok=True)

    cfg = dict(SELFPLAY_CONFIG)
    if args.lr is not None:
        cfg["learning_rate"] = float(args.lr)
    if args.ent_coef is not None:
        cfg["ent_coef"] = float(args.ent_coef)
    if args.snapshot_interval is not None:
        cfg["snapshot_interval"] = int(args.snapshot_interval)

    torch.set_num_threads(int(cfg["torch_num_threads"]))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load explicit warm-start checkpoint & preserve its self-contained policy_source
    raw_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    init_bundle_meta = {
        "obs_dim": int(raw_init.get("obs_dim", OBS_DIM)),
        "policy_config": dict(raw_init.get("policy_config", {})),
        "policy_source": raw_init["policy_source"],
    }
    init_file_sha = file_sha256(args.init_ckpt)
    wrapped_policy, init_state_sha = load_wrapped_policy(
        args.init_ckpt, obs_dim=init_bundle_meta["obs_dim"], device=cfg["device"]
    )
    wrapped_policy.train()

    # Initialize PFSP opponent pool with permanent anchor
    pool = selfplay.OpponentPool(
        max_snapshots=int(cfg["max_snapshots"]),
        pfsp_power=float(cfg["pfsp_power"]),
        anchor_prob=float(cfg["anchor_prob"]),
    )
    pool.add_checkpoint("anchor_r2", args.init_ckpt, is_anchor=True)

    def make_sp(buf: Any = None, seed: int = 0) -> selfplay.SelfPlayVecEnv:
        return selfplay.SelfPlayVecEnv(
            pool=pool,
            num_envs=int(cfg["envs_per_worker"]),
            seat_mode=str(cfg["seat_mode"]),
            log_interval=int(cfg["log_interval"]),
            opp_temperature=float(cfg["opp_temperature"]),
            opp_stochastic_frac=float(cfg["opp_stochastic_frac"]),
            device=str(cfg["device"]),
            buf=buf,
            seed=int(seed),
        )

    vecenv = pufferlib.vector.make(
        make_sp, backend=pufferlib.vector.Serial, num_envs=1, seed=args.seed
    )

    puffer_cfg = build_pufferl_config(cfg, seed=args.seed, data_dir=puffer_dir)
    orig_dash = pufferl.PuffeRL.print_dashboard
    pufferl.PuffeRL.print_dashboard = lambda self, *a, **kw: None
    try:
        trainer = pufferl.PuffeRL(puffer_cfg, vecenv, wrapped_policy)
    finally:
        pufferl.PuffeRL.print_dashboard = orig_dash
    trainer.print_dashboard = lambda *a, **kw: None

    t_start = time.monotonic()
    last_eval_t = t_start
    updates = 0
    ratio_check: dict[str, Any] | None = None
    dev_history: list[dict[str, Any]] = []
    snap_interval = int(cfg["snapshot_interval"])

    print(
        f"[SELFPLAY START] init={args.init_ckpt} sha={init_state_sha[:12]} "
        f"seed={args.seed} budget={args.budget_sec}s lr={cfg['learning_rate']} ent={cfg['ent_coef']}",
        flush=True,
    )

    try:
        while True:
            elapsed = time.monotonic() - t_start
            if updates > 0 and elapsed >= args.budget_sec:
                break
            if trainer.global_step >= puffer_cfg["total_timesteps"]:
                break

            trainer.evaluate()
            if updates == 0:
                ratio_check = assert_ppo_ratio_unity(trainer, tol=1e-5)
                print(f"[RATIO OK] {ratio_check}", flush=True)

            # Pure terminal win/loss PPO (ZERO reward shaping!)
            trainer.train()
            updates += 1

            if updates % snap_interval == 0:
                pool.add_policy(f"snap_u{updates}", wrapped_policy, is_anchor=False)
                sp_env = vecenv.driver_env
                cap_pct = 100.0 * sp_env.cap_hits / max(1, sp_env.completed_games)
                print(
                    f"[SNAP u={updates}] t={time.monotonic()-t_start:.1f}s "
                    f"steps={trainer.global_step} games={sp_env.completed_games} "
                    f"cap={cap_pct:.2f}% pool={len(pool.entries)}",
                    flush=True,
                )

            now = time.monotonic()
            if (now - last_eval_t) >= args.eval_interval_sec:
                last_eval_t = now
                ckpt_p = args.out_dir / f"ckpt_u{updates:04d}.pt"
                save_sp_bundle(ckpt_p, wrapped_policy, init_bundle_meta, args.seed, updates)
                ev = eval_dev_checkpoint(ckpt_p, args.init_ckpt)
                ev["updates"] = updates
                ev["elapsed_sec"] = round(now - t_start, 2)
                ev["completed_games"] = int(vecenv.driver_env.completed_games)
                dev_history.append(ev)
                print(
                    f"[DEV u={updates}] vs_r2={ev['dev_wr_vs_anchor']:.4f} "
                    f"(s0={ev['dev_h2h_s0']:.3f},s1={ev['dev_h2h_s1']:.3f}) | "
                    f"mcts64={ev['dev_wr_mcts64']:.4f} | "
                    f"mcts256={ev['dev_wr_mcts256']:.4f} "
                    f"(s0={ev['dev_mcts256_s0']:.3f},s1={ev['dev_mcts256_s1']:.3f}) | "
                    f"comp={ev['composite_dev_score']:.4f}",
                    flush=True,
                )
    finally:
        train_sec = time.monotonic() - t_start
        completed_games = int(vecenv.driver_env.completed_games)
        cap_hits = int(vecenv.driver_env.cap_hits)
        trainer.utilization.stop()
        vecenv.close()

    final_ckpt = args.out_dir / "final.pt"
    save_sp_bundle(final_ckpt, wrapped_policy, init_bundle_meta, args.seed, updates)
    end_state_sha = state_dict_sha256(wrapped_policy)
    end_file_sha = file_sha256(final_ckpt)

    ev_final = eval_dev_checkpoint(final_ckpt, args.init_ckpt)
    ev_final["updates"] = updates
    ev_final["elapsed_sec"] = round(train_sec, 2)
    ev_final["completed_games"] = completed_games
    dev_history.append(ev_final)
    print(
        f"[DEV FINAL u={updates}] vs_r2={ev_final['dev_wr_vs_anchor']:.4f} "
        f"(s0={ev_final['dev_h2h_s0']:.3f},s1={ev_final['dev_h2h_s1']:.3f}) | "
        f"mcts64={ev_final['dev_wr_mcts64']:.4f} | "
        f"mcts256={ev_final['dev_wr_mcts256']:.4f} "
        f"(s0={ev_final['dev_mcts256_s0']:.3f},s1={ev_final['dev_mcts256_s1']:.3f}) | "
        f"comp={ev_final['composite_dev_score']:.4f}",
        flush=True,
    )

    best_ev = max(dev_history, key=lambda r: r["composite_dev_score"])
    best_ckpt = args.out_dir / "best_dev.pt"
    shutil.copy2(best_ev["ckpt"], best_ckpt)

    summary = {
        "init_ckpt": str(args.init_ckpt),
        "init_file_sha256": init_file_sha,
        "init_state_sha256": init_state_sha,
        "final_ckpt": str(final_ckpt),
        "end_file_sha256": end_file_sha,
        "end_state_sha256": end_state_sha,
        "best_dev_ckpt": str(best_ckpt),
        "best_dev_source": best_ev["ckpt"],
        "best_dev_metrics": best_ev,
        "seed": int(args.seed),
        "updates": int(updates),
        "learner_decisions": int(trainer.global_step),
        "completed_games": completed_games,
        "train_cap_rate": round(cap_hits / max(1, completed_games), 6),
        "train_sec": round(train_sec, 2),
        "ratio_check": ratio_check,
        "pool_summary": pool.summary(),
        "config": cfg,
        "dev_history": dev_history,
    }
    (args.out_dir / "selfplay_stats.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[SELFPLAY DONE] updates={updates} games={completed_games} sec={train_sec:.1f}s "
        f"best_dev={best_ev['ckpt']} (comp={best_ev['composite_dev_score']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
