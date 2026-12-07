"""MUTABLE PPO training script for 2-player Splendor via PufferLib 3.0.0.

Autoresearch challengers may modify `TRAIN_CONFIG` and the training recipe here
while preserving the CLI contract expected by immutable `runner.py`:
  --seed <int>
  --budget-sec <float>
  --out-dir <path>
  [--opponent greedy|random]
  [--total-timesteps <int>]
  [--max-updates <int>]
  [--quiet]

Outputs in `--out-dir`:
  - `init.pt`: fresh-initialized wrapped policy state_dict before any update
  - `final.pt`: final wrapped policy checkpoint + metadata
  - `train_stats.json`: structured metrics for runner.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pufferlib.pufferl as pufferl
import pufferlib.vector
import torch

from env.splendor_env import SplendorEnv
import policy as policy_mod
from wrapper import (
    NUM_ACTIONS,
    MaskedPolicyWrapper,
    assert_ppo_ratio_unity,
    file_sha256,
    state_dict_sha256,
)

# Round 2 Trial 1: CPU thread tuning + annealed anti-stall shaping (MUTABLE)
TRAIN_CONFIG: dict[str, Any] = {
    "opponent": "greedy",
    "seat_mode": "balanced",
    "vec_backend": "Serial",
    "vec_num_envs": 1,
    "vec_num_workers": 1,
    "envs_per_worker": 64,
    "log_interval": 128,
    "device": "cpu",
    "torch_num_threads": 8,
    "optimizer": "adam",
    "learning_rate": 5e-4,
    "anneal_lr": True,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "update_epochs": 3,
    "clip_coef": 0.2,
    "vf_coef": 0.5,
    "vf_clip_coef": 0.2,
    "max_grad_norm": 0.5,
    "ent_coef": 0.015,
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
    "total_timesteps": 12_000_000,
    "checkpoint_interval": 10_000,
    "precision": "float32",
    "compile": False,
    "compile_mode": "default",
    "compile_fullgraph": False,
    "cpu_offload": False,
    "torch_deterministic": True,
    "use_rnn": False,
    # Shaping weights (applied only to non-terminal transitions in rollout buffer, annealed over budget)
    "shape_pts_diff": 0.05,
    "shape_cards": 0.02,
    "shape_step_cost": -0.002,
    "shape_min_scale": 0.15,
}


def apply_progress_shaping(trainer: Any, cfg: dict[str, Any], progress: float = 0.0) -> None:
    """Add terminal-compatible progress shaping + anti-stall step cost to rollout rewards."""
    pts_w = float(cfg.get("shape_pts_diff", 0.0))
    cards_w = float(cfg.get("shape_cards", 0.0))
    step_c = float(cfg.get("shape_step_cost", 0.0))
    if pts_w == 0.0 and cards_w == 0.0 and step_c == 0.0:
        return
    min_scale = float(cfg.get("shape_min_scale", 1.0))
    frac = max(0.0, min(1.0, float(progress)))
    scale = 1.0 - frac * (1.0 - min_scale)

    obs = trainer.observations  # (segments, horizon, 320)
    terms = trainer.terminals   # (segments, horizon)
    if obs.shape[1] < 2:
        return
    # Non-terminal mask for transitions (t-1 -> t)
    non_term = 1.0 - terms[:, 1:]
    self_pts = obs[:, :, 179] * 15.0
    opp_pts = obs[:, :, 228] * 15.0
    pts_diff = self_pts - opp_pts
    self_cards = obs[:, :, 180] * 20.0

    delta_pts = pts_diff[:, 1:] - pts_diff[:, :-1]
    delta_cards = self_cards[:, 1:] - self_cards[:, :-1]
    shaping = non_term * scale * (pts_w * delta_pts + cards_w * delta_cards + step_c)
    trainer.rewards[:, 1:] += shaping.to(trainer.rewards.device)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_vecenv(cfg: dict[str, Any], seed: int) -> Any:
    backend_name = cfg["vec_backend"]
    backend = getattr(pufferlib.vector, backend_name)
    env_kwargs = dict(
        num_envs=int(cfg["envs_per_worker"]),
        opponent=str(cfg["opponent"]),
        seat_mode=str(cfg["seat_mode"]),
        log_interval=int(cfg["log_interval"]),
        auto_reset=True,
    )
    vec_kwargs: dict[str, Any] = dict(
        backend=backend,
        num_envs=int(cfg["vec_num_envs"]),
        seed=int(seed),
    )
    if backend_name != "Serial":
        vec_kwargs["num_workers"] = int(cfg["vec_num_workers"])
    return pufferlib.vector.make(SplendorEnv, env_kwargs=env_kwargs, **vec_kwargs)


def build_pufferl_config(cfg: dict[str, Any], seed: int, data_dir: Path) -> dict[str, Any]:
    return {
        "env": "splendor",
        "seed": int(seed),
        "torch_deterministic": bool(cfg["torch_deterministic"]),
        "cpu_offload": bool(cfg["cpu_offload"]),
        "device": str(cfg["device"]),
        "use_rnn": False,
        "optimizer": str(cfg["optimizer"]),
        "anneal_lr": bool(cfg["anneal_lr"]),
        "precision": str(cfg["precision"]),
        "total_timesteps": int(cfg["total_timesteps"]),
        "learning_rate": float(cfg["learning_rate"]),
        "gamma": float(cfg["gamma"]),
        "gae_lambda": float(cfg["gae_lambda"]),
        "update_epochs": int(cfg["update_epochs"]),
        "clip_coef": float(cfg["clip_coef"]),
        "vf_coef": float(cfg["vf_coef"]),
        "vf_clip_coef": float(cfg["vf_clip_coef"]),
        "max_grad_norm": float(cfg["max_grad_norm"]),
        "ent_coef": float(cfg["ent_coef"]),
        "adam_beta1": float(cfg["adam_beta1"]),
        "adam_beta2": float(cfg["adam_beta2"]),
        "adam_eps": float(cfg["adam_eps"]),
        "data_dir": str(data_dir),
        "checkpoint_interval": int(cfg["checkpoint_interval"]),
        "batch_size": int(cfg["batch_size"]),
        "minibatch_size": int(cfg["minibatch_size"]),
        "max_minibatch_size": int(cfg["max_minibatch_size"]),
        "bptt_horizon": int(cfg["bptt_horizon"]),
        "compile": bool(cfg["compile"]),
        "compile_mode": str(cfg["compile_mode"]),
        "compile_fullgraph": bool(cfg["compile_fullgraph"]),
        "vtrace_rho_clip": float(cfg["vtrace_rho_clip"]),
        "vtrace_c_clip": float(cfg["vtrace_c_clip"]),
        "prio_alpha": float(cfg["prio_alpha"]),
        "prio_beta0": float(cfg["prio_beta0"]),
    }


def save_checkpoint_bundle(
    path: Path,
    wrapped_policy: MaskedPolicyWrapper,
    obs_dim: int,
    seed: int,
) -> None:
    policy_file = Path(policy_mod.__file__).resolve()
    bundle = {
        "state_dict": wrapped_policy.state_dict(),
        "obs_dim": int(obs_dim),
        "num_actions": NUM_ACTIONS,
        "policy_config": dict(getattr(policy_mod, "POLICY_CONFIG", {})),
        "policy_source": policy_file.read_text(encoding="utf-8"),
        "seed": int(seed),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, path)


def run_training(
    seed: int,
    budget_sec: float,
    out_dir: Path,
    opponent: str | None = None,
    total_timesteps: int | None = None,
    max_updates: int | None = None,
    quiet: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    puffer_dir = out_dir / "puffer_logs"
    puffer_dir.mkdir(parents=True, exist_ok=True)

    cfg = dict(TRAIN_CONFIG)
    if opponent is not None:
        cfg["opponent"] = opponent
    if total_timesteps is not None:
        cfg["total_timesteps"] = int(total_timesteps)

    if "torch_num_threads" in cfg and cfg["torch_num_threads"]:
        torch.set_num_threads(int(cfg["torch_num_threads"]))
    set_all_seeds(seed)
    vecenv = make_vecenv(cfg, seed)
    obs_dim = int(vecenv.single_observation_space.shape[0])

    # Fresh policy initialization (never resume weights)
    base_policy = policy_mod.build_policy(obs_dim=obs_dim, num_actions=NUM_ACTIONS)
    wrapped_policy = MaskedPolicyWrapper(base_policy, num_actions=NUM_ACTIONS).to(
        cfg["device"]
    )

    init_ckpt_path = out_dir / "init.pt"
    save_checkpoint_bundle(init_ckpt_path, wrapped_policy, obs_dim=obs_dim, seed=seed)
    init_state_sha = state_dict_sha256(wrapped_policy)
    init_file_sha = file_sha256(init_ckpt_path)

    puffer_cfg = build_pufferl_config(cfg, seed=seed, data_dir=puffer_dir)
    if puffer_cfg["total_timesteps"] < puffer_cfg["batch_size"]:
        raise ValueError(
            f"total_timesteps ({puffer_cfg['total_timesteps']}) must be >= "
            f"batch_size ({puffer_cfg['batch_size']}) for PuffeRL."
        )
    if quiet:
        orig_dashboard = pufferl.PuffeRL.print_dashboard
        pufferl.PuffeRL.print_dashboard = lambda self, *a, **kw: None
    try:
        trainer = pufferl.PuffeRL(puffer_cfg, vecenv, wrapped_policy)
    finally:
        if quiet:
            pufferl.PuffeRL.print_dashboard = orig_dashboard
    if quiet:
        trainer.print_dashboard = lambda *a, **kw: None

    t_start = time.monotonic()
    updates = 0
    completed_games = 0
    ratio_check: dict[str, Any] | None = None
    last_env_stats: dict[str, float] = {}

    try:
        while True:
            elapsed = time.monotonic() - t_start
            if updates > 0 and elapsed >= budget_sec:
                break
            if trainer.global_step >= puffer_cfg["total_timesteps"]:
                break
            if max_updates is not None and updates >= max_updates:
                break

            trainer.evaluate()
            completed_games += int(trainer.terminals.sum().item())

            if updates == 0:
                ratio_check = assert_ppo_ratio_unity(trainer, tol=1e-5)

            progress = min(1.0, (time.monotonic() - t_start) / max(budget_sec, 1e-6))
            apply_progress_shaping(trainer, cfg, progress=progress)
            logs = trainer.train()
            updates += 1

            if logs:
                for k, v in logs.items():
                    if k.startswith("environment/") and isinstance(v, (int, float, np.floating)):
                        last_env_stats[k.removeprefix("environment/")] = float(v)
    finally:
        train_sec = time.monotonic() - t_start
        trainer.utilization.stop()
        vecenv.close()

    for name, param in wrapped_policy.named_parameters():
        if not bool(torch.isfinite(param).all().item()):
            raise RuntimeError(f"Non-finite parameter after training: {name}")

    final_ckpt_path = out_dir / "final.pt"
    save_checkpoint_bundle(final_ckpt_path, wrapped_policy, obs_dim=obs_dim, seed=seed)
    end_state_sha = state_dict_sha256(wrapped_policy)
    end_file_sha = file_sha256(final_ckpt_path)

    stats = {
        "seed": int(seed),
        "opponent": str(cfg["opponent"]),
        "obs_dim": obs_dim,
        "init_ckpt": str(init_ckpt_path),
        "end_ckpt": str(final_ckpt_path),
        "init_state_sha256": init_state_sha,
        "end_state_sha256": end_state_sha,
        "init_file_sha256": init_file_sha,
        "end_file_sha256": end_file_sha,
        "updates": int(updates),
        "learner_decisions": int(trainer.global_step),
        "completed_games": int(completed_games),
        "train_sec": round(train_sec, 4),
        "decisions_per_sec": round(trainer.global_step / max(train_sec, 1e-6), 2),
        "ratio_check": ratio_check,
        "last_env_stats": last_env_stats,
        "train_config": cfg,
        "policy_config": dict(getattr(policy_mod, "POLICY_CONFIG", {})),
    }
    stats_path = out_dir / "train_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Splendor masked-PPO baseline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-sec", type=float, default=60.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--opponent", type=str, choices=["greedy", "random"], default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--quiet", action="store_true", default=True)
    parser.add_argument("--dashboard", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = run_training(
        seed=args.seed,
        budget_sec=args.budget_sec,
        out_dir=args.out_dir,
        opponent=args.opponent,
        total_timesteps=args.total_timesteps,
        max_updates=args.max_updates,
        quiet=not args.dashboard,
    )
    ratio_str = (
        f"{stats['ratio_check']['max_abs_err']:.2e}"
        if stats["ratio_check"] is not None
        else "NA"
    )
    print(
        f"[TRAIN DONE] seed={stats['seed']} updates={stats['updates']} "
        f"decisions={stats['learner_decisions']} games={stats['completed_games']} "
        f"sec={stats['train_sec']:.2f} sps={stats['decisions_per_sec']:.0f} "
        f"ratio_err={ratio_str} "
        f"end_sha={stats['end_state_sha256'][:16]}"
    )


if __name__ == "__main__":
    main()
