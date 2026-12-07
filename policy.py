"""MUTABLE policy architecture for 2-player Splendor masked-PPO.

Challenger 3: Lightweight fast Card-Entity + Noble-Entity Encoder with shared
per-card buy/reserve action heads (stacked on kept cand2_shaping_ppo recipe).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pufferlib.pytorch
import torch
from torch import nn

POLICY_CONFIG: dict[str, Any] = {
    "hidden_size": 256,
    "card_dim": 48,
    "noble_dim": 24,
}


class FastCardEntityPolicy(nn.Module):
    """Fast CPU-friendly entity encoder + shared per-card buy/reserve heads."""

    def __init__(
        self,
        obs_dim: int = 320,
        num_actions: int = 67,
        hidden_size: int = 256,
        card_dim: int = 48,
        noble_dim: int = 24,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_size = int(hidden_size)
        self.card_dim = int(card_dim)
        self.noble_dim = int(noble_dim)

        slot_meta = torch.zeros(1, 15, 4, dtype=torch.float32)
        for i in range(12):
            slot_meta[0, i, i // 4] = 1.0
        for i in range(12, 15):
            slot_meta[0, i, 3] = 1.0
        self.register_buffer("slot_meta", slot_meta, persistent=False)

        # 12 raw card + 5 net_cost + 5 shortfall + 1 gold_deficit + 1 affordable + 4 slot_meta = 28
        self.card_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(28, card_dim), std=float(np.sqrt(2.0))),
            nn.LayerNorm(card_dim),
            nn.GELU(),
        )

        # 6 raw noble + 5 bonus_shortfall = 11
        self.noble_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(11, noble_dim), std=float(np.sqrt(2.0))),
            nn.GELU(),
        )

        global_in = 6 + 13 + 14 + 18 + 4 + num_actions + 2 * card_dim + noble_dim
        self.global_trunk = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(global_in, hidden_size), std=float(np.sqrt(2.0))),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size), std=float(np.sqrt(2.0))),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )

        self.take_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 30), std=0.01)
        self.tail_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 10), std=0.01)

        self.g_to_buy = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, card_dim), std=float(np.sqrt(2.0)))
        self.g_to_res = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, card_dim), std=float(np.sqrt(2.0)))
        self.buy_card_head = pufferlib.pytorch.layer_init(nn.Linear(card_dim, 1), std=0.01)
        self.res_card_head = pufferlib.pytorch.layer_init(nn.Linear(card_dim, 1), std=0.01)

        self.value_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 1), std=1.0)

    def forward(
        self,
        observations: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del state
        bsz = observations.shape[0]

        bank = observations[:, 0:6]
        board_cards = observations[:, 6:150].reshape(bsz, 12, 12)
        nobles = observations[:, 150:168].reshape(bsz, 3, 6)
        self_core = observations[:, 168:181]
        self_res = observations[:, 181:217].reshape(bsz, 3, 12)
        opp_core = observations[:, 217:231]
        opp_res_flat = observations[:, 231:249]
        meta = observations[:, 249:253]
        legal_mask = observations[:, 253:320]

        cards = torch.cat([board_cards, self_res], dim=1)
        present = cards[..., 0:1]

        self_gems = self_core[:, 0:5].unsqueeze(1) * 4.0
        self_gold = self_core[:, 5:6].unsqueeze(1) * 5.0
        self_bonuses = self_core[:, 6:11].unsqueeze(1) * 7.0

        cost = cards[..., 7:12] * 7.0
        net_cost = (cost - self_bonuses).clamp(min=0.0)
        shortfall = (net_cost - self_gems).clamp(min=0.0)
        gold_deficit = (shortfall.sum(dim=-1, keepdim=True) - self_gold).clamp(min=0.0)
        is_affordable = (gold_deficit <= 1e-4).to(observations.dtype) * present

        slot_meta = self.slot_meta.expand(bsz, -1, -1)
        card_in = torch.cat(
            [
                cards,
                net_cost / 7.0,
                shortfall / 7.0,
                gold_deficit / 7.0,
                is_affordable,
                slot_meta,
            ],
            dim=-1,
        )
        card_emb = self.card_encoder(card_in) * present
        present_cnt = present.sum(dim=1).clamp(min=1.0)
        card_mean = card_emb.sum(dim=1) / present_cnt
        card_max = card_emb.masked_fill(present < 0.5, -1e4).amax(dim=1)
        card_max = torch.where(present.sum(dim=1) > 0.5, card_max, torch.zeros_like(card_max))

        n_present = nobles[..., 0:1]
        n_short = (nobles[..., 1:6] * 4.0 - self_bonuses).clamp(min=0.0) / 4.0
        noble_emb = self.noble_encoder(torch.cat([nobles, n_short], dim=-1)) * n_present
        noble_mean = noble_emb.sum(dim=1) / n_present.sum(dim=1).clamp(min=1.0)

        global_in = torch.cat(
            [
                bank,
                self_core,
                opp_core,
                opp_res_flat,
                meta,
                legal_mask,
                card_mean,
                card_max,
                noble_mean,
            ],
            dim=-1,
        )
        g = self.global_trunk(global_in)

        take_logits = self.take_head(g)
        buy_ctx = torch.nn.functional.gelu(card_emb + self.g_to_buy(g).unsqueeze(1))
        buy_logits = self.buy_card_head(buy_ctx).squeeze(-1)
        res_ctx = torch.nn.functional.gelu(card_emb[:, :12] + self.g_to_res(g).unsqueeze(1))
        res_logits = self.res_card_head(res_ctx).squeeze(-1)
        tail_logits = self.tail_head(g)

        raw_logits = torch.cat([take_logits, buy_logits, res_logits, tail_logits], dim=-1)
        value = self.value_head(g)
        return raw_logits, value


def build_policy(
    obs_dim: int,
    num_actions: int = 67,
    **overrides: Any,
) -> nn.Module:
    cfg = {**POLICY_CONFIG, **overrides}
    return FastCardEntityPolicy(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_size=int(cfg["hidden_size"]),
        card_dim=int(cfg["card_dim"]),
        noble_dim=int(cfg["noble_dim"]),
    )
