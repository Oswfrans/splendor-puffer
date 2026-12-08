"""IMMUTABLE shared action-masking wrapper and PPO ratio==1 verification helper.

Do NOT modify this file during autoresearch trials.

Contract:
  - Extracts `legal_mask = obs[..., -67:] > 0.5` from the observation vector.
  - Applies `raw_logits.masked_fill(~legal_mask, -1e9)` in a single shared path
    used by BOTH rollout sampling (`forward_eval`) and PPO minibatch
    recomputation (`forward`).
  - Provides `assert_ppo_ratio_unity(trainer, tol=1e-5)` to verify that stored
    rollout log-probs match recomputed minibatch log-probs before any optimizer
    step.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pufferlib.pytorch
import torch
from torch import nn

from env.splendor_env import NUM_ACTIONS

MASK_FILL_VALUE: float = -1e9


def raw_state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 hex digest of a state_dict mapping."""
    h = hashlib.sha256()
    for key in sorted(state.keys()):
        tensor = state[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def state_dict_sha256(model: nn.Module) -> str:
    """Deterministic SHA-256 hex digest of a module's state_dict tensors."""
    return raw_state_dict_sha256(model.state_dict())


def file_sha256(path: str | Path) -> str:
    """SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class MaskedPolicyWrapper(nn.Module):
    """Immutable action-masking wrapper around any mutable policy in policy.py.

    Both `forward` (PuffeRL minibatch recomputation) and `forward_eval`
    (PuffeRL rollout sampling) call the exact same `_forward_masked` path so
    rollout and training distributions can never diverge.
    """

    def __init__(self, policy: nn.Module, num_actions: int = NUM_ACTIONS) -> None:
        super().__init__()
        self.policy = policy
        self.num_actions = int(num_actions)

    @property
    def hidden_size(self) -> int:
        return int(getattr(self.policy, "hidden_size", 0))

    def extract_legal_mask(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.shape[-1] < self.num_actions:
            raise ValueError(
                f"Observation dim {observations.shape[-1]} < num_actions {self.num_actions}"
            )
        return observations[..., -self.num_actions :] > 0.5

    def _forward_masked(
        self,
        observations: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs = observations if torch.is_floating_point(observations) else observations.float()
        legal_mask = self.extract_legal_mask(obs)
        if not bool(legal_mask.any(dim=-1).all()):
            raise ValueError(
                "Legal action mask has at least one row with zero legal actions."
            )

        # Clone so mutable policy code cannot mutate PuffeRL's rollout obs/mask in-place.
        raw_logits, value = self.policy(obs.clone(), state)
        if raw_logits.shape[-1] != self.num_actions:
            raise ValueError(
                f"Policy returned logits dim {raw_logits.shape[-1]}, expected {self.num_actions}"
            )
        # Center legal logits at max=0 so illegal -1e9 can never beat a legal logit.
        legal_max = raw_logits.masked_fill(~legal_mask, float("-inf")).amax(
            dim=-1, keepdim=True
        )
        masked_logits = (raw_logits - legal_max).masked_fill(~legal_mask, MASK_FILL_VALUE)
        return masked_logits, value

    def forward(
        self,
        observations: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_masked(observations, state)

    def forward_eval(
        self,
        observations: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_masked(observations, state)

    @torch.no_grad()
    def act_greedy(
        self,
        observations: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Select highest-logit legal action deterministically."""
        masked_logits, _ = self._forward_masked(observations, state)
        return masked_logits.argmax(dim=-1)


def assert_ppo_ratio_unity(trainer: Any, tol: float = 1e-5) -> dict[str, float | int | bool]:
    """Verify stored rollout log-probs match recomputed minibatch log-probs.

    Must be called AFTER `trainer.evaluate()` and BEFORE `trainer.train()`
    (before any optimizer step). Mirrors PuffeRL.train()'s exact recomputation
    path in pufferlib/pufferl.py.
    """
    config = trainer.config
    obs = trainer.observations
    actions = trainer.actions
    stored_logprobs = trainer.logprobs

    if not config.get("use_rnn", False):
        obs_flat = obs.reshape(-1, *trainer.vecenv.single_observation_space.shape)
    else:
        obs_flat = obs

    device = config["device"]
    obs_flat = obs_flat.to(device)
    actions_dev = actions.to(device)
    stored_lp_dev = stored_logprobs.to(device)

    policy = trainer.policy
    if isinstance(policy, MaskedPolicyWrapper):
        legal_mask = policy.extract_legal_mask(obs_flat)
    else:
        legal_mask = obs_flat[..., -NUM_ACTIONS:] > 0.5

    actions_flat = actions_dev.reshape(-1).long()
    gathered_legal = legal_mask.reshape(-1, NUM_ACTIONS).gather(
        -1, actions_flat.unsqueeze(-1)
    ).squeeze(-1)
    all_actions_legal = bool(gathered_legal.all().item())
    if not all_actions_legal:
        bad_count = int((~gathered_legal).sum().item())
        raise AssertionError(
            f"Rollout buffer contains {bad_count} illegal actions under obs[..., -{NUM_ACTIONS}:]!"
        )

    # Recompute in minibatch-sized chunks matching PuffeRL.train().
    mb_size = int(getattr(trainer, "minibatch_size", obs_flat.shape[0]))
    if mb_size <= 0 or config.get("use_rnn", False):
        mb_size = obs_flat.shape[0]

    recomputed_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, obs_flat.shape[0], mb_size):
            end = min(start + mb_size, obs_flat.shape[0])
            obs_chunk = obs_flat[start:end]
            act_chunk = actions_flat[start:end]
            state = dict(action=act_chunk, lstm_h=None, lstm_c=None)
            logits, _ = policy(obs_chunk, state)
            _, lp_chunk, _ = pufferlib.pytorch.sample_logits(logits, action=act_chunk)
            recomputed_chunks.append(lp_chunk.reshape(-1))

    recomputed_lp = torch.cat(recomputed_chunks, dim=0).reshape(stored_lp_dev.shape)
    logratio = recomputed_lp - stored_lp_dev
    ratio = logratio.exp()

    if not bool(torch.isfinite(ratio).all().item()):
        raise AssertionError("Non-finite PPO ratio encountered before optimizer step.")

    max_abs_err = float((ratio - 1.0).abs().max().item())
    min_ratio = float(ratio.min().item())
    max_ratio = float(ratio.max().item())

    if max_abs_err > tol:
        raise AssertionError(
            f"PPO ratio unity check failed before optimizer step: "
            f"max|ratio - 1| = {max_abs_err:.3e} > tol={tol:.1e} "
            f"(min={min_ratio:.8f}, max={max_ratio:.8f})"
        )

    return {
        "max_abs_err": max_abs_err,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
        "num_samples": int(ratio.numel()),
        "all_actions_legal": all_actions_legal,
    }
