"""High-capacity AlphaZero / ExIt architecture for 2-player Splendor.

Features (~600K params):
  - 31-dim per-card entity features (raw card, self net_cost/shortfall/gold_deficit/affordable,
    opponent board affordability/deficit, noble-color synergy, slot/tier flags).
  - 2-layer Card Entity Encoder (`card_dim=96`) + 2-layer 4-head Cross-Card Self-Attention
    across all 15 visible cards (12 board + 3 reserved).
  - Noble Entity Encoder (`noble_dim=48`) + Opponent Reserved Encoder.
  - 2-block Residual LayerNorm Global Trunk (`hidden_size=384`).
  - Structured 30x5 gem-take utility head, structured discard prior, shared per-card
    buy (`30..44`) and reserve (`45..56`) heads, and dedicated 2-layer Value Head.

All derived features are 100% pure functions of the 320-float learner observation.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pufferlib.pytorch
import torch
import torch.nn.functional as F
from torch import nn

from env.splendor_env import (
    NUM_ACTIONS,
    OBS_DIM,
    OBS_LEGAL_MASK_START,
    OBS_META_START,
)

POLICY_CONFIG: dict[str, Any] = {
    "hidden_size": 384,
    "card_dim": 96,
    "noble_dim": 48,
    "num_heads": 4,
    "attn_layers": 2,
    "resid_blocks": 2,
}


def _build_take_matrix() -> torch.Tensor:
    mat = torch.zeros(30, 5, dtype=torch.float32)
    for idx, (a, b, c) in enumerate(combinations(range(5), 3)):
        mat[idx, a] = 1.0
        mat[idx, b] = 1.0
        mat[idx, c] = 1.0
    for idx, (a, b) in enumerate(combinations(range(5), 2)):
        mat[10 + idx, a] = 1.0
        mat[10 + idx, b] = 1.0
    for c in range(5):
        mat[20 + c, c] = 1.0
        mat[25 + c, c] = 2.0
    return mat


class CardSelfAttentionBlock(nn.Module):
    """Pre-LN multi-head self-attention + FFN across 15 card entities."""

    def __init__(self, card_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert card_dim % num_heads == 0
        self.card_dim = card_dim
        self.num_heads = num_heads
        self.head_dim = card_dim // num_heads

        self.ln1 = nn.LayerNorm(card_dim)
        self.qkv = pufferlib.pytorch.layer_init(nn.Linear(card_dim, 3 * card_dim), std=1.0)
        self.proj = pufferlib.pytorch.layer_init(nn.Linear(card_dim, card_dim), std=0.5)

        self.ln2 = nn.LayerNorm(card_dim)
        self.ffn = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(card_dim, 2 * card_dim), std=float(np.sqrt(2.0))),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(2 * card_dim, card_dim), std=0.5),
        )

    def forward(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        bsz, n_cards, dim = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, n_cards, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, n_cards, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, n_cards, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (float(self.head_dim) ** -0.5)
        key_mask = (present.squeeze(-1) < 0.5).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, 15)
        scores = scores.masked_fill(key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_cards, dim)

        x = (x + self.proj(ctx)) * present
        x = (x + self.ffn(self.ln2(x))) * present
        return x


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(dim, dim), std=float(np.sqrt(2.0))),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(dim, dim), std=0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.ln(x))


class EntityAttentionSplendorPolicy(nn.Module):
    """High-capacity AlphaZero/ExIt entity-attention policy & value network."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_size: int = 384,
        card_dim: int = 96,
        noble_dim: int = 48,
        num_heads: int = 4,
        attn_layers: int = 2,
        resid_blocks: int = 2,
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

        board_mask = torch.zeros(1, 15, 1, dtype=torch.float32)
        board_mask[0, :12, 0] = 1.0
        self.register_buffer("board_mask", board_mask, persistent=False)
        self.register_buffer("take_matrix", _build_take_matrix(), persistent=False)

        # 31 per-card features
        self.card_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(31, card_dim), std=float(np.sqrt(2.0))),
            nn.LayerNorm(card_dim),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(card_dim, card_dim), std=float(np.sqrt(2.0))),
            nn.LayerNorm(card_dim),
            nn.GELU(),
        )
        self.card_attn_blocks = nn.ModuleList(
            [CardSelfAttentionBlock(card_dim, num_heads=num_heads) for _ in range(attn_layers)]
        )
        self.card_pool_attn = pufferlib.pytorch.layer_init(nn.Linear(card_dim, 1), std=0.5)

        # 11 per-noble features (6 raw + 5 bonus shortfall)
        self.noble_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(11, noble_dim), std=float(np.sqrt(2.0))),
            nn.LayerNorm(noble_dim),
            nn.GELU(),
        )

        # Global input
        meta_dim = OBS_LEGAL_MASK_START - OBS_META_START
        global_in = 6 + 13 + 14 + 18 + meta_dim + num_actions + 5 + 3 * card_dim + 2 * noble_dim
        self.global_in_proj = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(global_in, hidden_size), std=float(np.sqrt(2.0))),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )
        self.global_blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_size) for _ in range(resid_blocks)]
        )
        self.global_out_ln = nn.LayerNorm(hidden_size)

        # Policy heads
        self.gem_util_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 5), std=0.01)
        self.take_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 30), std=0.01)
        self.tail_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 10), std=0.01)

        self.g_to_buy = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, card_dim), std=float(np.sqrt(2.0)))
        self.g_to_res = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, card_dim), std=float(np.sqrt(2.0)))
        self.buy_card_head = pufferlib.pytorch.layer_init(nn.Linear(card_dim, 1), std=0.01)
        self.res_card_head = pufferlib.pytorch.layer_init(nn.Linear(card_dim, 1), std=0.01)

        # Official rules heads: 67..69 PICK_NOBLE, 70..74 PAY_GOLD_SUB, 75 PAY_GOLD_CONFIRM
        self.g_to_noble = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, noble_dim), std=float(np.sqrt(2.0)))
        self.noble_pick_head = pufferlib.pytorch.layer_init(nn.Linear(noble_dim, 1), std=0.01)
        self.pay_gold_sub_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 5), std=0.01)
        self.pay_gold_confirm_head = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 1), std=0.01)

        # Dedicated 2-layer Value Head
        self.value_head = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size // 2), std=float(np.sqrt(2.0))),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size // 2, 1), std=1.0),
        )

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
        meta = observations[:, OBS_META_START:OBS_LEGAL_MASK_START]
        legal_mask = observations[:, OBS_LEGAL_MASK_START : OBS_LEGAL_MASK_START + self.num_actions]

        cards = torch.cat([board_cards, self_res], dim=1)
        present = cards[..., 0:1]
        cost = cards[..., 7:12] * 7.0

        self_gems = self_core[:, 0:5].unsqueeze(1) * 4.0
        self_gold = self_core[:, 5:6].unsqueeze(1) * 5.0
        self_bonuses = self_core[:, 6:11].unsqueeze(1) * 7.0
        net_cost = (cost - self_bonuses).clamp(min=0.0)
        shortfall = (net_cost - self_gems).clamp(min=0.0)
        gold_deficit = (shortfall.sum(dim=-1, keepdim=True) - self_gold).clamp(min=0.0)
        is_affordable = (gold_deficit <= 1e-4).to(observations.dtype) * present

        opp_gems = opp_core[:, 0:5].unsqueeze(1) * 4.0
        opp_gold = opp_core[:, 5:6].unsqueeze(1) * 5.0
        opp_bonuses = opp_core[:, 6:11].unsqueeze(1) * 7.0
        opp_short = ((cost - opp_bonuses).clamp(min=0.0) - opp_gems).clamp(min=0.0)
        opp_def = (opp_short.sum(dim=-1, keepdim=True) - opp_gold).clamp(min=0.0) * self.board_mask
        opp_aff = (opp_def <= 1e-4).to(observations.dtype) * present * self.board_mask

        n_present = nobles[..., 0:1]
        n_short = (nobles[..., 1:6] * 4.0 - self_bonuses).clamp(min=0.0) / 4.0
        noble_need_by_color = (n_short * n_present).sum(dim=1, keepdim=True)
        noble_synergy = (cards[..., 1:6] * noble_need_by_color).sum(dim=-1, keepdim=True) * present

        slot_meta = self.slot_meta.expand(bsz, -1, -1)
        card_in = torch.cat(
            [
                cards,
                net_cost / 7.0,
                shortfall / 7.0,
                gold_deficit / 7.0,
                is_affordable,
                opp_def / 7.0,
                opp_aff,
                noble_synergy,
                slot_meta,
            ],
            dim=-1,
        )
        card_emb = self.card_encoder(card_in) * present
        for blk in self.card_attn_blocks:
            card_emb = blk(card_emb, present)

        present_cnt = present.sum(dim=1).clamp(min=1.0)
        card_mean = card_emb.sum(dim=1) / present_cnt
        card_max = card_emb.masked_fill(present < 0.5, -1e4).amax(dim=1)
        card_max = torch.where(present.sum(dim=1) > 0.5, card_max, torch.zeros_like(card_max))
        attn_logits = self.card_pool_attn(card_emb).squeeze(-1).masked_fill(present.squeeze(-1) < 0.5, -1e9)
        card_attn_pool = (card_emb * torch.softmax(attn_logits, dim=-1).unsqueeze(-1)).sum(dim=1)

        near_mask = (gold_deficit <= 4.0).to(observations.dtype) * present
        color_demand = (shortfall * near_mask).sum(dim=1) / (near_mask.sum(dim=1).clamp(min=1.0) * 4.0)

        noble_emb = self.noble_encoder(torch.cat([nobles, n_short], dim=-1)) * n_present
        noble_mean = noble_emb.sum(dim=1) / n_present.sum(dim=1).clamp(min=1.0)
        noble_max = noble_emb.masked_fill(n_present < 0.5, -1e4).amax(dim=1)
        noble_max = torch.where(n_present.sum(dim=1) > 0.5, noble_max, torch.zeros_like(noble_max))

        global_in = torch.cat(
            [
                bank,
                self_core,
                opp_core,
                opp_res_flat,
                meta,
                legal_mask,
                color_demand,
                card_mean,
                card_max,
                card_attn_pool,
                noble_mean,
                noble_max,
            ],
            dim=-1,
        )
        g = self.global_in_proj(global_in)
        for blk in self.global_blocks:
            g = blk(g)
        g = self.global_out_ln(g)

        gem_util = self.gem_util_head(g)
        take_logits = torch.matmul(gem_util, self.take_matrix.t()) + self.take_head(g)
        buy_ctx = F.gelu(card_emb + self.g_to_buy(g).unsqueeze(1))
        buy_logits = self.buy_card_head(buy_ctx).squeeze(-1)
        res_ctx = F.gelu(card_emb[:, :12] + self.g_to_res(g).unsqueeze(1))
        res_logits = self.res_card_head(res_ctx).squeeze(-1)
        tail_logits = self.tail_head(g)
        discard_bias = torch.zeros_like(tail_logits)
        discard_bias[:, 3:8] = -gem_util
        tail_logits = tail_logits + discard_bias

        noble_ctx = F.gelu(noble_emb + self.g_to_noble(g).unsqueeze(1))
        noble_pick_logits = self.noble_pick_head(noble_ctx).squeeze(-1)
        pay_gold_sub_logits = self.pay_gold_sub_head(g) + gem_util
        pay_gold_confirm_logit = self.pay_gold_confirm_head(g)

        raw_logits = torch.cat(
            [
                take_logits,
                buy_logits,
                res_logits,
                tail_logits,
                noble_pick_logits,
                pay_gold_sub_logits,
                pay_gold_confirm_logit,
            ],
            dim=-1,
        )
        value = self.value_head(g)
        return raw_logits, value


def build_policy(
    obs_dim: int = OBS_DIM,
    num_actions: int = NUM_ACTIONS,
    **overrides: Any,
) -> nn.Module:
    cfg = {**POLICY_CONFIG, **overrides}
    return EntityAttentionSplendorPolicy(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_size=int(cfg["hidden_size"]),
        card_dim=int(cfg["card_dim"]),
        noble_dim=int(cfg["noble_dim"]),
        num_heads=int(cfg["num_heads"]),
        attn_layers=int(cfg["attn_layers"]),
        resid_blocks=int(cfg["resid_blocks"]),
    )
