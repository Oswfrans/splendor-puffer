"""Gate 0 smoke test for PufferLib 3.0.0 on AMD Ryzen AI Max+ 395 (CPU).

Proves:
  1. Existing C Ocean env (`puffer_squared`) vectorizes cleanly.
  2. PuffeRL completes 1 rollout + 1 PPO optimizer update on device='cpu'.
  3. Weights actually change and remain finite.
  4. Checkpoint saves to disk and reloads cleanly in a fresh Python process.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import pufferlib
import pufferlib.pufferl as pufferl


def state_dict_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().cpu().contiguous().numpy()
        h.update(k.encode())
        h.update(t.tobytes())
    return h.hexdigest()[:16]


def build_args(env_name: str, data_dir: str) -> dict:
    args = pufferl.load_config(env_name)
    args["rnn_name"] = None
    args["train"]["env"] = env_name
    args["train"]["device"] = "cpu"
    args["train"]["use_rnn"] = False
    args["train"]["batch_size"] = 1024
    args["train"]["minibatch_size"] = 256
    args["train"]["bptt_horizon"] = 16
    args["train"]["total_timesteps"] = 2048
    args["train"]["data_dir"] = data_dir
    args["train"]["checkpoint_interval"] = 1
    args["vec"]["num_envs"] = 4
    args["vec"]["num_workers"] = 2
    args["env"]["num_envs"] = 16
    return args


def run_train(ckpt_out: Path) -> str:
    env_name = "puffer_squared"
    with tempfile.TemporaryDirectory() as tmpdir:
        args = build_args(env_name, tmpdir)
        vecenv = pufferl.load_env(env_name, args)
        policy = pufferl.load_policy(args, vecenv)

        before_hash = state_dict_sha256(policy)
        trainer = pufferl.PuffeRL(args["train"], vecenv, policy)

        t0 = time.perf_counter()
        trainer.evaluate()
        t1 = time.perf_counter()
        trainer.train()
        t2 = time.perf_counter()

        after_hash = state_dict_sha256(policy)
        assert before_hash != after_hash, "Weights did not change after PPO update!"
        for name, p in policy.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite parameter: {name}"

        torch.save(policy.state_dict(), ckpt_out)
        sps = args["train"]["batch_size"] / max(t1 - t0, 1e-6)
        print(
            f"[TRAIN OK] env={env_name} pufferlib={pufferlib.__version__} "
            f"torch={torch.__version__} device=cpu"
        )
        print(
            f"[METRICS] rollout={t1 - t0:.3f}s ({sps:,.0f} rollout SPS) "
            f"ppo_update={t2 - t1:.3f}s epoch={trainer.epoch}"
        )
        print(f"[WEIGHTS] before={before_hash} after={after_hash} ckpt={ckpt_out}")
        trainer.close()
        return after_hash


def run_reload_eval(ckpt_path: Path, expected_hash: str) -> None:
    env_name = "puffer_squared"
    with tempfile.TemporaryDirectory() as tmpdir:
        args = build_args(env_name, tmpdir)
        vecenv = pufferl.load_env(env_name, args)
        policy = pufferl.load_policy(args, vecenv)

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        policy.load_state_dict(state)
        policy.eval()

        reloaded_hash = state_dict_sha256(policy)
        assert (
            reloaded_hash == expected_hash
        ), f"Hash mismatch: {reloaded_hash} != {expected_hash}"

        obs, _ = vecenv.reset(seed=42)
        total_reward = 0.0
        steps = 0
        with torch.no_grad():
            for _ in range(32):
                obs_t = torch.as_tensor(obs, dtype=torch.float32)
                logits, values = policy.forward_eval(obs_t)
                assert torch.isfinite(logits).all() and torch.isfinite(values).all()
                actions = logits.argmax(dim=-1).cpu().numpy()
                obs, rewards, terminals, truncations, infos = vecenv.step(actions)
                total_reward += float(np.sum(rewards))
                steps += len(rewards)

        vecenv.close()
        print(
            f"[RELOAD OK] hash={reloaded_hash} verified_match=True "
            f"eval_transitions={steps} sum_reward={total_reward:.2f}"
        )


if __name__ == "__main__":
    reload_ckpt = os.environ.get("GATE0_RELOAD_CKPT")
    reload_hash = os.environ.get("GATE0_RELOAD_HASH")
    if reload_ckpt and reload_hash:
        run_reload_eval(Path(reload_ckpt), reload_hash)
    else:
        ckpt = Path("/tmp/gate0_puffer_squared.pt")
        saved_hash = run_train(ckpt)
        env = dict(os.environ, GATE0_RELOAD_CKPT=str(ckpt), GATE0_RELOAD_HASH=saved_hash)
        proc = subprocess.run(
            [sys.executable, __file__],
            env=env,
            check=True,
            text=True,
            capture_output=True,
        )
        print(proc.stdout.strip())
        ckpt.unlink(missing_ok=True)
        print("[GATE 0 PASSED]")
