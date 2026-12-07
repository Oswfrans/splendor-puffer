"""MUTABLE policy architecture for 2-player Splendor masked-PPO.

Autoresearch challengers may modify this file (e.g., adding a card-entity
encoder, residual blocks, or dueling/auxiliary heads) while preserving:
  1. `build_policy(obs_dim: int, num_actions: int = 67, **overrides) -> nn.Module`
  2. `forward(obs, state=None) -> (raw_logits, value)` with:
     - `raw_logits`: shape `(..., num_actions)`
     - `value`: shape `(..., 1)`
  3. Deterministic forward pass (no Dropout/BatchNorm mismatch between rollout
     and minibatch recomputation; immutable `wrapper.py` enforces PPO ratio==1).

Do NOT perform action masking here — `wrapper.py` applies immutable masking.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pufferlib.pytorch
import torch
from torch import nn

# Default baseline hyperparameters (mutable during autoresearch)
POLICY_CONFIG: dict[str, Any] = {
    "hidden_size": 256,
    "num_layers": 2,
    "use_layer_norm": True,
}


class SplendorPolicy(nn.Module):
    """Clean feedforward MLP baseline structured for easy entity-encoder upgrades."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 67,
        hidden_size: int = 256,
        num_layers: int = 2,
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.use_layer_norm = bool(use_layer_norm)

        layers: list[nn.Module] = []
        in_dim = self.obs_dim
        for _ in range(self.num_layers):
            layers.append(
                pufferlib.pytorch.layer_init(
                    nn.Linear(in_dim, self.hidden_size), std=float(np.sqrt(2.0))
                )
            )
            if self.use_layer_norm:
                layers.append(nn.LayerNorm(self.hidden_size))
            layers.append(nn.GELU())
            in_dim = self.hidden_size

        self.encoder = nn.Sequential(*layers)
        self.actor_head = pufferlib.pytorch.layer_init(
            nn.Linear(self.hidden_size, self.num_actions), std=0.01
        )
        self.value_head = pufferlib.pytorch.layer_init(
            nn.Linear(self.hidden_size, 1), std=1.0
        )

    def encode(self, observations: torch.Tensor) -> torch.Tensor:
        """Feature encoder hook (swap or extend for card-entity attention)."""
        return self.encoder(observations)

    def forward(
        self,
        observations: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del state  # Feedforward baseline
        hidden = self.encode(observations)
        raw_logits = self.actor_head(hidden)
        value = self.value_head(hidden)
        return raw_logits, value


def build_policy(
    obs_dim: int,
    num_actions: int = 67,
    **overrides: Any,
) -> nn.Module:
    """Factory called by train.py / eval.py / runner.py before wrapping."""
    cfg = {**POLICY_CONFIG, **overrides}
    return SplendorPolicy(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        use_layer_norm=bool(cfg["use_layer_norm"]),
    )
