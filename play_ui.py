#!/usr/bin/env python3
"""Local dark-mode web UI to play 100% official Space Cowboys 2-Player Splendor
against G10 + Neural-PUCT(128), G10 (raw), MctsBot(512), NobleBot, or GreedyBot.

Zero extra pip dependencies (Python stdlib http.server).
Usage:
    .venv/bin/python play_ui.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import binding
from env.splendor_env import (
    NUM_ACTIONS,
    OBS_DIM,
    OBS_LEGAL_MASK_START,
    SplendorEnv,
)
from eval import load_wrapped_policy
from replay import format_action

_PACKAGED_CKPT = ROOT / "checkpoints" / "r4_official_g10.pt"
_RUNS_CKPT = ROOT / "runs_official" / "r4_official_g10" / "final.pt"
DEFAULT_CKPT = _PACKAGED_CKPT if _PACKAGED_CKPT.exists() else _RUNS_CKPT

CARDS = binding.get_cards()
NOBLES = binding.get_nobles()

TRIPLES = [
    (0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 2, 3), (0, 2, 4),
    (0, 3, 4), (1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4),
]
PAIRS = [
    (0, 1), (0, 2), (0, 3), (0, 4), (1, 2),
    (1, 3), (1, 4), (2, 3), (2, 4), (3, 4),
]

VALID_OPPONENTS = {
    "g10_puct": "G10 + Neural-PUCT(128)",
    "g10_raw": "G10 (Raw 1-pass)",
    "mcts512": "MctsBot(512)",
    "noble": "NobleBot",
    "greedy": "GreedyBot",
}


def _card_missing(player: dict, cid: int) -> tuple[int, list[int]]:
    c = CARDS[cid]
    mv = [0] * 5
    tot = 0
    for i in range(5):
        eff = max(0, int(c["cost"][i]) - int(player["bonuses"][i]))
        m = max(0, eff - int(player["gems"][i]))
        mv[i] = m
        tot += m
    return tot, mv


def heuristic_bot_action(state: dict, legal_mask: np.ndarray, style: str, rng: random.Random) -> int:
    """Exact Python mirror of C GreedyBot (style='greedy') and NobleBot (style='noble')."""
    pid = int(state["current_player"])
    p = state["players"][pid]
    opp = state["players"][1 - pid]
    phase = int(state["phase"])

    if phase == 3:  # PAY_GOLD -> confirm minimal gold
        return 75
    if phase == 2:  # PICK_NOBLE -> deny opponent
        best_a, best_miss = -1, 10**9
        for n in range(3):
            if legal_mask[67 + n] <= 0.5:
                continue
            nid = int(state["nobles"][n])
            miss = sum(max(0, int(NOBLES[nid]["req"][c]) - int(opp["bonuses"][c])) for c in range(5))
            if miss < best_miss:
                best_miss = miss
                best_a = 67 + n
        return best_a if best_a >= 0 else 66
    if phase == 1:  # DISCARD -> avoid gold
        best_a, best_sc = -1, -10**9
        for c in range(6):
            if legal_mask[60 + c] <= 0.5:
                continue
            sc = -1000 if c == 5 else int(p["gems"][c]) * 10
            if sc > best_sc or (sc == best_sc and rng.random() < 0.5):
                best_sc = sc
                best_a = 60 + c
        return best_a if best_a >= 0 else 60

    noble_mult = 2 if style == "noble" else 1

    # 1. Buy highest-value affordable card
    best_buy, best_buy_sc = -1, -10**9
    for a in range(30, 45):
        if legal_mask[a] <= 0.5:
            continue
        cid = int(state["board"][(a - 30) // 4][(a - 30) % 4]) if a < 42 else int(p["reserved"][a - 42])
        card = CARDS[cid]
        sc = int(card["points"]) * 100
        noble_pts = 0
        for nid in state["nobles"]:
            if nid < 0:
                continue
            req = NOBLES[nid]["req"]
            if all(int(p["bonuses"][c]) + (1 if c == card["color"] else 0) >= int(req[c]) for c in range(5)):
                noble_pts = 3
                break
            if int(p["bonuses"][card["color"]]) < int(req[card["color"]]):
                sc += 25 * noble_mult
        if noble_pts > 0:
            sc += 250 * noble_mult
        if int(p["points"]) + int(card["points"]) + noble_pts >= 15:
            sc += 2000
        if a >= 42:
            sc += 15
        sc -= sum(int(x) for x in card["cost"])
        if sc > best_buy_sc or (sc == best_buy_sc and rng.random() < 0.5):
            best_buy_sc = sc
            best_buy = a
    if best_buy >= 0:
        return best_buy

    # 2. Target card for gem taking
    target_missing = [0] * 5
    best_tscore = -10**9
    candidates = []
    for t in range(3):
        for s in range(4):
            cid = int(state["board"][t][s])
            if cid >= 0:
                candidates.append((cid, False))
    for cid in p["reserved"]:
        if cid >= 0:
            candidates.append((int(cid), True))
    for cid, is_res in candidates:
        miss, mv = _card_missing(p, cid)
        eff_miss = max(1, miss - int(p["gems"][5]))
        card = CARDS[cid]
        base_val = int(card["points"]) * (45 if is_res else 40) + (35 if is_res else 25)
        if style == "noble":
            for nid in state["nobles"]:
                if nid >= 0 and int(p["bonuses"][card["color"]]) < int(NOBLES[nid]["req"][card["color"]]):
                    base_val += 30
        sc = base_val * 10 // (eff_miss + 1)
        if sc > best_tscore:
            best_tscore = sc
            target_missing = mv

    cur_gems = sum(int(x) for x in p["gems"])
    best_gem_a, best_gem_sc = -1, -10**9
    for a in range(30):
        if legal_mask[a] <= 0.5:
            continue
        take = [0] * 5
        if a <= 9:
            for c in TRIPLES[a]:
                take[c] = 1
            n_taken = 3
        elif a <= 19:
            for c in PAIRS[a - 10]:
                take[c] = 1
            n_taken = 2
        elif a <= 24:
            take[a - 20] = 1
            n_taken = 1
        else:
            take[a - 25] = 2
            n_taken = 2
        sc = n_taken * 10 + sum(min(take[c], target_missing[c]) * 30 for c in range(5))
        overflow = (cur_gems + n_taken) - 10
        if overflow > 0:
            sc -= overflow * 18
        if sc > best_gem_sc or (sc == best_gem_sc and rng.random() < 0.5):
            best_gem_sc = sc
            best_gem_a = a
    if best_gem_a >= 0:
        return best_gem_a

    # 3. Reserve
    best_res, best_res_sc = -1, -10**9
    for a in range(45, 60):
        if legal_mask[a] <= 0.5:
            continue
        sc = 20 if int(state["bank"][5]) > 0 else 0
        if a <= 56:
            cid = int(state["board"][(a - 45) // 4][(a - 45) % 4])
            sc += int(CARDS[cid]["points"]) * 20 + 5
        else:
            sc += (a - 57) * 5
        if sc > best_res_sc:
            best_res_sc = sc
            best_res = a
    if best_res >= 0:
        return best_res

    return 66


class GameSession:
    """Thread-safe single-game session backed by native C SplendorEnv(opponent='external')."""

    def __init__(self, ckpt_path: Path, puct_sims: int = 128, c_puct: float = 1.5):
        self.lock = threading.Lock()
        self.ckpt_path = ckpt_path
        self.puct_sims = int(puct_sims)
        self.c_puct = float(c_puct)

        torch.set_num_threads(8)
        self.policy, self.policy_hash = load_wrapped_policy(ckpt_path, OBS_DIM, device="cpu")
        self.policy.eval()

        self.env = SplendorEnv(num_envs=1, opponent="external", seat_mode="seat0", auto_reset=False)
        self.puct_h = binding.puct_create(1, max(128, self.puct_sims))

        # Reusable PUCT buffers
        self._obs_buf = np.zeros((1, OBS_DIM), dtype=np.float32)
        self._need_eval = np.zeros(1, dtype=np.uint8)
        self._priors_buf = np.zeros((1, NUM_ACTIONS), dtype=np.float32)
        self._values_buf = np.zeros(1, dtype=np.float32)
        self._act_buf = np.zeros(1, dtype=np.int32)
        self._pol_buf = np.zeros((1, NUM_ACTIONS), dtype=np.float32)
        self._q_buf = np.zeros(1, dtype=np.float32)
        self._vis_buf = np.zeros(1, dtype=np.int32)
        self._active_one = np.ones(1, dtype=np.uint8)

        self.human_seat = 0
        self.opponent_id = "g10_puct"
        self.deal_seed = 1000000
        self.move_idx = 0
        self.move_log: list[dict[str, Any]] = []
        self.last_brain: dict[str, Any] | None = None
        self._py_rng = random.Random(42)

        self.new_game(human_seat=0, opponent_id="g10_puct", deal_seed=1000000)

    def close(self) -> None:
        with self.lock:
            if self.puct_h:
                binding.puct_destroy(self.puct_h)
                self.puct_h = 0
            self.env.close()

    def _run_g10_puct(self, sims: int) -> tuple[int, dict[str, Any]]:
        seed_val = (
            (int(self.deal_seed) * 0x9E3779B97F4A7C15 + int(self.move_idx) * 0xBF58476D1CE4E5B9 + 1)
            & 0xFFFFFFFFFFFFFFFF
        )
        seeds = np.array([seed_val], dtype=np.uint64)
        t0 = time.perf_counter()
        binding.puct_begin(self.puct_h, self.env.c_envs, self._active_one, sims, self.c_puct, seeds)
        with torch.no_grad():
            for _ in range(sims + 1):
                cnt = binding.puct_select_leaves(self.puct_h, self.env.c_envs, self._obs_buf, self._need_eval)
                if cnt > 0:
                    obs_t = torch.from_numpy(self._obs_buf)
                    logits, vals = self.policy.forward_eval(obs_t)
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    v_np = vals.squeeze(-1).clamp(-1.0, 1.0).cpu().numpy()
                    self._priors_buf[0] = probs[0]
                    self._values_buf[0] = float(v_np[0])
                    binding.puct_backup(self.puct_h, self._priors_buf, self._values_buf)
        binding.puct_best_actions(self.puct_h, self._act_buf)
        binding.puct_root_policy(self.puct_h, self._pol_buf, 1.0)
        binding.puct_root_values(self.puct_h, self._q_buf, self._vis_buf)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        action = int(self._act_buf[0])
        q_val = float(self._q_buf[0])
        vis = int(self._vis_buf[0])
        probs = self._pol_buf[0]
        top_idx = np.argsort(-probs)[:3]
        top3 = [
            {"action": int(a), "label": format_action(int(a)), "prob": float(probs[a])}
            for a in top_idx
            if probs[a] > 1e-4
        ]
        win_prob = 0.5 * (q_val + 1.0)
        brain = {
            "source": f"G10 + PUCT({sims})",
            "win_prob": win_prob,
            "q_value": q_val,
            "visits": vis,
            "ms": round(elapsed_ms, 1),
            "top3": top3,
        }
        return action, brain

    def _run_g10_raw(self) -> tuple[int, dict[str, Any]]:
        t0 = time.perf_counter()
        with torch.no_grad():
            obs_t = torch.from_numpy(self.env.observations.copy())
            logits, vals = self.policy.forward_eval(obs_t)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            q_val = float(vals.squeeze(-1).clamp(-1.0, 1.0).item())
            action = int(logits.argmax(dim=-1).item())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        top_idx = np.argsort(-probs)[:3]
        top3 = [
            {"action": int(a), "label": format_action(int(a)), "prob": float(probs[a])}
            for a in top_idx
            if probs[a] > 1e-4
        ]
        brain = {
            "source": "G10 (Raw 1-pass)",
            "win_prob": 0.5 * (q_val + 1.0),
            "q_value": q_val,
            "visits": 1,
            "ms": round(elapsed_ms, 1),
            "top3": top3,
        }
        return action, brain

    def _bot_choose_action(self) -> tuple[int, dict[str, Any] | None]:
        if self.opponent_id == "g10_puct":
            return self._run_g10_puct(self.puct_sims)
        if self.opponent_id == "g10_raw":
            return self._run_g10_raw()
        if self.opponent_id == "mcts512":
            seed_val = (
                (int(self.deal_seed) * 0x517CC1B727220A95 + int(self.move_idx) * 0x9E3779B97F4A7C15 + 7)
                & 0xFFFFFFFFFFFFFFFF
            )
            t0 = time.perf_counter()
            act = int(binding.vec_mcts_action(self.env.c_envs, 0, 512, seed_val))
            ms = (time.perf_counter() - t0) * 1000.0
            return act, {"source": "MctsBot(512)", "win_prob": None, "q_value": None, "visits": 512, "ms": round(ms, 1), "top3": [{"action": act, "label": format_action(act), "prob": 1.0}]}
        st = self.env.get_state(0)
        mask = self.env.observations[0, OBS_LEGAL_MASK_START:]
        act = heuristic_bot_action(st, mask, self.opponent_id, self._py_rng)
        return act, None

    def _advance_bot_turns(self) -> None:
        while True:
            st = self.env.get_state(0)
            if st["done"] or int(st["current_player"]) == self.human_seat:
                break
            mover = int(st["current_player"])
            phase = int(st["phase"])
            ht = int(st["half_turns"])
            act, brain = self._bot_choose_action()
            if brain is not None:
                # Convert bot's win_prob to bot-perspective label
                brain["for_seat"] = mover
                self.last_brain = brain
            self.env.step(np.array([act], dtype=np.int32))
            self.move_idx += 1
            self.move_log.append({
                "idx": self.move_idx,
                "half_turn": ht,
                "seat": mover,
                "who": "bot",
                "phase": phase,
                "action": act,
                "label": format_action(act),
            })

    def new_game(self, human_seat: int = 0, opponent_id: str = "g10_puct", deal_seed: int | None = None) -> dict[str, Any]:
        with self.lock:
            if human_seat not in (0, 1):
                raise ValueError("human_seat must be 0 or 1")
            if opponent_id not in VALID_OPPONENTS:
                raise ValueError(f"Unknown opponent: {opponent_id}")
            if deal_seed is None:
                deal_seed = random.randint(1, 9_999_999)
            deal_seed = int(deal_seed)
            if not (0 <= deal_seed < (1 << 64)):
                raise ValueError("deal_seed must be in [0, 2^64 - 1]")
            self.human_seat = int(human_seat)
            self.opponent_id = opponent_id
            self.deal_seed = deal_seed
            self.move_idx = 0
            self.move_log = []
            self.last_brain = None
            self._py_rng = random.Random(self.deal_seed ^ 0xABCDEF)

            self.env.reset_deals([self.deal_seed], [self.human_seat])
            self._advance_bot_turns()
            return self._serialize_state_unlocked()

    def apply_human_action(self, action: int) -> dict[str, Any]:
        with self.lock:
            st = self.env.get_state(0)
            if st["done"]:
                raise ValueError("Game is already finished")
            if int(st["current_player"]) != self.human_seat:
                raise ValueError("Not human player's turn")
            if not (0 <= action < NUM_ACTIONS):
                raise ValueError(f"Action {action} out of range 0..{NUM_ACTIONS - 1}")
            mask = self.env.observations[0, OBS_LEGAL_MASK_START:]
            if mask[action] <= 0.5:
                raise ValueError(f"Action {action} ({format_action(action)}) is not legal in current state")

            phase = int(st["phase"])
            ht = int(st["half_turns"])
            self.env.step(np.array([action], dtype=np.int32))
            self.move_idx += 1
            self.move_log.append({
                "idx": self.move_idx,
                "half_turn": ht,
                "seat": self.human_seat,
                "who": "human",
                "phase": phase,
                "action": int(action),
                "label": format_action(int(action)),
            })
            self._advance_bot_turns()
            return self._serialize_state_unlocked()

    def get_state_payload(self, include_hint: bool = False) -> dict[str, Any]:
        with self.lock:
            payload = self._serialize_state_unlocked()
            if include_hint and not payload["done"] and payload["current_player"] == self.human_seat:
                _, hint = self._run_g10_puct(64)
                hint["for_seat"] = self.human_seat
                payload["human_hint"] = hint
            return payload

    def _serialize_state_unlocked(self) -> dict[str, Any]:
        st = self.env.get_state(0)
        h = self.human_seat
        b = 1 - h

        # Build public-safe opponent view (hide opponent blind-reserved card identities!)
        opp_raw = st["players"][b]
        opp_res_public = []
        for idx in range(int(opp_raw["num_reserved"])):
            cid = int(opp_raw["reserved"][idx])
            is_blind = bool(opp_raw["reserved_blind"][idx])
            if is_blind:
                opp_res_public.append({"blind": True, "tier": int(CARDS[cid]["tier"])})
            else:
                opp_res_public.append({"blind": False, "card": CARDS[cid]})

        human_raw = st["players"][h]
        human_res = [
            {"blind": bool(human_raw["reserved_blind"][idx]), "card": CARDS[int(human_raw["reserved"][idx])]}
            for idx in range(int(human_raw["num_reserved"]))
        ]

        board_cards = [
            [CARDS[cid] if cid >= 0 else None for cid in st["board"][t]]
            for t in range(3)
        ]
        deck_rem = [
            max(0, [40, 30, 20][t] - int(st["deck_top"][t]))
            for t in range(3)
        ]
        nobles_board = [NOBLES[nid] if nid >= 0 else None for nid in st["nobles"]]

        legal_mask = [int(x > 0.5) for x in self.env.observations[0, OBS_LEGAL_MASK_START:]]

        pending_card = None
        pba = int(st["pending_buy_action"])
        if int(st["phase"]) == 3 and 30 <= pba <= 44:
            if pba < 42:
                cid = int(st["board"][(pba - 30) // 4][(pba - 30) % 4])
            else:
                cid = int(human_raw["reserved"][pba - 42]) if (pba - 42) < len(human_raw["reserved"]) else -1
            if cid >= 0:
                pending_card = CARDS[cid]

        ep_info = self.env.get_last_episode_info(0) if st["done"] else None

        return {
            "human_seat": h,
            "bot_seat": b,
            "opponent_id": self.opponent_id,
            "opponent_name": VALID_OPPONENTS[self.opponent_id],
            "deal_seed": self.deal_seed,
            "current_player": int(st["current_player"]),
            "phase": int(st["phase"]),
            "half_turns": int(st["half_turns"]),
            "round": int(st["half_turns"]) // 2 + 1,
            "final_round": bool(st["final_round"]),
            "done": bool(st["done"]),
            "bank": [int(x) for x in st["bank"]],
            "board": board_cards,
            "deck_remaining": deck_rem,
            "nobles": nobles_board,
            "human": {
                "gems": [int(x) for x in human_raw["gems"]],
                "bonuses": [int(x) for x in human_raw["bonuses"]],
                "points": int(human_raw["points"]),
                "num_purchased": int(human_raw["num_purchased"]),
                "reserved": human_res,
            },
            "bot": {
                "gems": [int(x) for x in opp_raw["gems"]],
                "bonuses": [int(x) for x in opp_raw["bonuses"]],
                "points": int(opp_raw["points"]),
                "num_purchased": int(opp_raw["num_purchased"]),
                "reserved": opp_res_public,
            },
            "pending_buy_action": pba,
            "pending_pay": [int(x) for x in st["pending_pay"]],
            "pending_gold": int(st["pending_gold"]),
            "pending_card": pending_card,
            "legal_mask": legal_mask,
            "move_log": self.move_log[-80:],
            "last_brain": self.last_brain,
            "ep_info": ep_info,
            "opponents": VALID_OPPONENTS,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Splendor · Official Space Cowboys 2P vs G10 PUCT</title>
<style>
  :root {
    --bg: #0c0e0c;
    --panel: #141814;
    --panel2: #191f19;
    --border: #263026;
    --text: #e6ece6;
    --muted: #8f9e8f;
    --accent: #3ddc84;
    --accent-dim: rgba(61, 220, 132, 0.16);
    --warn: #f0b429;
    --danger: #ef5350;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 14px 18px;
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 13px;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 10px 14px; margin-bottom: 12px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  }
  .brand { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; }
  .brand span { color: var(--accent); font-weight: 600; font-size: 12px; margin-left: 8px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, input[type="number"], button {
    background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 10px; font-size: 12px;
  }
  input[type="number"] { width: 105px; }
  button { cursor: pointer; font-weight: 600; transition: 0.12s; }
  button:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); }
  button:disabled { opacity: 0.35; cursor: not-allowed; }
  button.primary { background: var(--accent); color: #08120a; border-color: var(--accent); }
  button.primary:hover:not(:disabled) { filter: brightness(1.08); color: #08120a; }
  label.toggle { display: flex; align-items: center; gap: 5px; font-size: 12px; color: var(--muted); cursor: pointer; }

  .layout { display: grid; grid-template-columns: 1fr 330px; gap: 14px; align-items: start; }
  @media (max-width: 1020px) { .layout { grid-template-columns: 1fr; } }

  .card-panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    margin-bottom: 12px;
  }
  .banner {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    padding: 10px 14px; border-radius: 8px; margin-bottom: 12px;
    background: var(--panel2); border: 1px solid var(--border); font-weight: 600;
  }
  .banner.win { border-color: var(--accent); background: var(--accent-dim); color: var(--accent); }
  .banner.loss { border-color: var(--danger); background: rgba(239,83,80,0.14); color: #ff8a80; }
  .banner.substep { border-color: var(--warn); background: rgba(240,180,41,0.12); color: var(--warn); }

  .substep-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    padding: 10px 12px; margin-bottom: 12px;
    background: rgba(240,180,41,0.08); border: 1px solid var(--warn); border-radius: 8px;
  }

  /* Gem badges */
  .gem {
    display: inline-flex; align-items: center; justify-content: center;
    width: 24px; height: 24px; border-radius: 50%; font-weight: 700; font-size: 12px;
    border: 1px solid rgba(255,255,255,0.22); user-select: none;
  }
  .gem.sm { width: 19px; height: 19px; font-size: 11px; }
  .gem.c0 { background: #eef2f5; color: #111; }
  .gem.c1 { background: #2979ff; color: #fff; }
  .gem.c2 { background: #26a65b; color: #fff; }
  .gem.c3 { background: #e53935; color: #fff; }
  .gem.c4 { background: #2c2f33; color: #f5f5f5; border-color: #666; }
  .gem.c5 { background: #f5c542; color: #1a1400; }

  .bonus-sq {
    display: inline-flex; align-items: center; justify-content: center;
    width: 20px; height: 22px; border-radius: 4px; font-weight: 700; font-size: 11px;
    border: 1px solid rgba(255,255,255,0.25);
  }
  .bonus-sq.c0 { background: #eef2f5; color: #111; }
  .bonus-sq.c1 { background: #2979ff; color: #fff; }
  .bonus-sq.c2 { background: #26a65b; color: #fff; }
  .bonus-sq.c3 { background: #e53935; color: #fff; }
  .bonus-sq.c4 { background: #2c2f33; color: #f5f5f5; border-color: #777; }

  /* Nobles */
  .nobles-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
  .noble {
    flex: 1; min-width: 140px; padding: 8px 10px; border-radius: 8px;
    background: var(--panel2); border: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  .noble.pickable { border-color: var(--warn); cursor: pointer; box-shadow: 0 0 0 1px var(--warn); }
  .noble.pickable:hover { background: rgba(240,180,41,0.16); }
  .noble-pts { font-size: 16px; font-weight: 800; color: #f5c542; }
  .noble-reqs { display: flex; gap: 4px; }

  /* Market grid */
  .tier-row { display: grid; grid-template-columns: 78px repeat(4, 1fr); gap: 8px; margin-bottom: 8px; }
  .deck-tile {
    background: var(--panel2); border: 1px dashed var(--border); border-radius: 8px;
    padding: 8px 6px; display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 4px; text-align: center;
  }
  .deck-tile.clickable { cursor: pointer; border-style: solid; }
  .deck-tile.clickable:hover { border-color: var(--accent); }
  .dev-card {
    background: #171d17; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px; display: flex; flex-direction: column; justify-content: space-between; min-height: 106px;
  }
  .dev-card.affordable { border-color: var(--accent); box-shadow: inset 0 0 0 1px rgba(61,220,132,0.25); }
  .dev-card.empty { opacity: 0.25; border-style: dashed; }
  .card-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .card-pts { font-size: 17px; font-weight: 800; color: #fff; }
  .card-costs { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 8px; }
  .card-actions { display: flex; gap: 5px; }
  .card-actions button { flex: 1; padding: 4px 6px; font-size: 11px; }

  /* Bank */
  .bank-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .bank-gems { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .bank-pile {
    display: flex; flex-direction: column; align-items: center; gap: 3px;
    padding: 6px 10px; border-radius: 8px; background: var(--panel2); border: 1px solid var(--border);
    cursor: pointer; min-width: 56px; user-select: none;
  }
  .bank-pile:hover { border-color: var(--accent); }
  .bank-pile.selected { border-color: var(--accent); background: var(--accent-dim); }
  .bank-pile.gold { cursor: default; opacity: 0.9; }
  .pile-count { font-size: 11px; color: var(--muted); font-weight: 600; }

  /* Sidebar */
  .player-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
  .player-pts { font-size: 20px; font-weight: 800; color: var(--accent); }
  .stat-row { display: flex; align-items: center; gap: 6px; margin-bottom: 6px; flex-wrap: wrap; }
  .stat-label { width: 58px; font-size: 11px; color: var(--muted); }
  .res-list { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
  .res-item {
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
    padding: 6px 8px; border-radius: 6px; background: var(--panel2); border: 1px solid var(--border);
  }
  .res-item.affordable { border-color: var(--accent); }
  .log-box { max-height: 220px; overflow-y: auto; font-family: ui-monospace, monospace; font-size: 11px; }
  .log-row { padding: 3px 0; border-bottom: 1px solid rgba(255,255,255,0.05); }
  .log-row.human { color: var(--accent); }
  .log-row.bot { color: #9ecbff; }
  .brain-bar { height: 8px; background: #263026; border-radius: 4px; overflow: hidden; margin: 6px 0 8px; }
  .brain-fill { height: 100%; background: var(--accent); transition: width 0.2s; }
  .error-toast { color: #ff8a80; font-size: 12px; margin-top: 6px; min-height: 16px; }
</style>
</head>
<body>
<header>
  <div class="brand">SPLENDOR <span>Official Space Cowboys 2P · PAY_GOLD + PICK_NOBLE</span></div>
  <div class="controls">
    <select id="oppSelect"></select>
    <select id="seatSelect">
      <option value="0">Seat 0 (You go 1st)</option>
      <option value="1">Seat 1 (You go 2nd)</option>
    </select>
    <input id="seedInput" type="number" placeholder="Seed (opt)" min="0" max="999999999">
    <button class="primary" id="newGameBtn">New Game</button>
    <label class="toggle"><input type="checkbox" id="brainToggle"> Show Bot Brain</label>
  </div>
</header>

<div class="layout">
  <main>
    <div id="statusBanner" class="banner">Loading...</div>
    <div id="substepBar" class="substep-bar" style="display:none"></div>

    <div class="card-panel">
      <div style="font-size:11px;color:var(--muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:0.6px">Nobles (+3 Prestige)</div>
      <div id="noblesRow" class="nobles-row"></div>
      <div style="font-size:11px;color:var(--muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:0.6px">Development Market</div>
      <div id="marketGrid"></div>
    </div>

    <div class="card-panel">
      <div class="bank-bar">
        <div id="bankGems" class="bank-gems"></div>
        <div class="controls">
          <span id="selLabel" style="font-size:12px;color:var(--muted)">Click gems to take</span>
          <button id="confirmGemsBtn" class="primary" disabled>Take Gems</button>
          <button id="clearGemsBtn" disabled>Clear</button>
          <button id="passBtn" style="display:none">Pass</button>
        </div>
      </div>
      <div id="errorToast" class="error-toast"></div>
    </div>
  </main>

  <aside>
    <div id="botPanel" class="card-panel"></div>
    <div id="humanPanel" class="card-panel"></div>
    <div id="brainPanel" class="card-panel" style="display:none"></div>
    <div class="card-panel">
      <div style="font-size:11px;color:var(--muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:0.6px">Move Log</div>
      <div id="moveLog" class="log-box"></div>
    </div>
  </aside>
</div>

<script>
const COLOR_NAMES = ['W', 'U', 'G', 'R', 'B', 'Au'];
const COLOR_FULL = ['Diamond', 'Sapphire', 'Emerald', 'Ruby', 'Onyx', 'Gold'];
const TRIPLES = [[0,1,2],[0,1,3],[0,1,4],[0,2,3],[0,2,4],[0,3,4],[1,2,3],[1,2,4],[1,3,4],[2,3,4]];
const PAIRS = [[0,1],[0,2],[0,3],[0,4],[1,2],[1,3],[1,4],[2,3],[2,4],[3,4]];

let S = null;
let selectedGems = [];
let busy = false;

function esc(str) {
  return String(str).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function gemSelectionToAction(sel, mask) {
  if (!sel.length) return -1;
  if (sel.length === 3) {
    const u = [...new Set(sel)].sort((a,b)=>a-b);
    if (u.length !== 3) return -1;
    const idx = TRIPLES.findIndex(t => t[0]===u[0] && t[1]===u[1] && t[2]===u[2]);
    return (idx >= 0 && mask[idx]) ? idx : -1;
  }
  if (sel.length === 2) {
    if (sel[0] === sel[1]) {
      const a = 25 + sel[0];
      return mask[a] ? a : -1;
    }
    const u = [...sel].sort((a,b)=>a-b);
    const idx = PAIRS.findIndex(p => p[0]===u[0] && p[1]===u[1]);
    return (idx >= 0 && mask[10 + idx]) ? (10 + idx) : -1;
  }
  if (sel.length === 1) {
    const a = 20 + sel[0];
    return mask[a] ? a : -1;
  }
  return -1;
}

function showError(msg) {
  document.getElementById('errorToast').textContent = msg || '';
}

async function apiPost(url, body) {
  busy = true;
  showError('');
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    S = data;
    selectedGems = [];
    render();
  } catch (e) {
    showError(e.message);
  } finally {
    busy = false;
  }
}

async function fetchState() {
  const res = await fetch('/api/state');
  S = await res.json();
  populateOpponents();
  render();
}

function populateOpponents() {
  const sel = document.getElementById('oppSelect');
  if (sel.options.length > 0) return;
  for (const [k, label] of Object.entries(S.opponents)) {
    const opt = document.createElement('option');
    opt.value = k; opt.textContent = label;
    if (k === S.opponent_id) opt.selected = true;
    sel.appendChild(opt);
  }
}

function toggleGem(c) {
  if (busy || !S || S.done || S.phase !== 0 || S.current_player !== S.human_seat) return;
  if (S.bank[c] <= 0) return;
  const countInSel = selectedGems.filter(x => x === c).length;
  if (countInSel === 0) {
    if (selectedGems.length >= 3) return;
    if (selectedGems.length === 2 && selectedGems[0] === selectedGems[1]) return;
    selectedGems.push(c);
  } else if (countInSel === 1) {
    if (selectedGems.length === 1 && S.bank[c] >= 4) {
      selectedGems.push(c);
    } else {
      selectedGems = selectedGems.filter(x => x !== c);
    }
  } else {
    selectedGems = selectedGems.filter(x => x !== c);
  }
  renderBank();
}

function renderBanner() {
  const el = document.getElementById('statusBanner');
  el.className = 'banner';
  const meta = `Round ${S.round}/100 · Deal #${S.deal_seed} · You: Seat ${S.human_seat} vs ${esc(S.opponent_name)}`;
  if (S.done && S.ep_info) {
    const r = S.ep_info.reward;
    const tag = r > 0 ? 'YOU WIN!' : (r < 0 ? 'BOT WINS' : 'DRAW');
    const cls = r > 0 ? 'win' : (r < 0 ? 'loss' : '');
    if (cls) el.classList.add(cls);
    el.innerHTML = `<span>${tag} (${S.human.points}–${S.bot.points} pts, ${S.human.num_purchased} vs ${S.bot.num_purchased} cards)</span><span style="font-size:12px;color:var(--muted)">${meta}</span>`;
    return;
  }
  let turnText = S.current_player === S.human_seat ? 'Your Turn' : 'Bot Thinking...';
  if (S.phase === 1) { turnText = 'DISCARD PHASE — Discard down to 10 gems'; el.classList.add('substep'); }
  else if (S.phase === 2) { turnText = 'PICK NOBLE — Choose 1 eligible noble (+3 pts)'; el.classList.add('substep'); }
  else if (S.phase === 3) { turnText = 'PAY GOLD — Substitute gold or confirm payment'; el.classList.add('substep'); }
  const fr = S.final_round ? ' · <span style="color:var(--warn)">FINAL ROUND</span>' : '';
  el.innerHTML = `<span>${turnText}${fr}</span><span style="font-size:12px;color:var(--muted)">${meta}</span>`;
}

function renderSubstep() {
  const bar = document.getElementById('substepBar');
  if (S.done || S.current_player !== S.human_seat || S.phase === 0) {
    bar.style.display = 'none';
    bar.innerHTML = '';
    return;
  }
  bar.style.display = 'flex';
  if (S.phase === 1) {
    let html = `<strong>Discard 1 gem:</strong>`;
    for (let c = 0; c < 6; c++) {
      if (S.legal_mask[60 + c]) {
        html += `<button onclick="sendMove(${60+c})"><span class="gem sm c${c}">${COLOR_NAMES[c]}</span> Discard ${COLOR_FULL[c]}</button>`;
      }
    }
    bar.innerHTML = html;
  } else if (S.phase === 2) {
    let html = `<strong>Pick Noble (+3 pts):</strong>`;
    for (let n = 0; n < 3; n++) {
      if (S.legal_mask[67 + n]) {
        html += `<button class="primary" onclick="sendMove(${67+n})">Claim Noble #${n+1}</button>`;
      }
    }
    bar.innerHTML = html;
  } else if (S.phase === 3) {
    const payStr = S.pending_pay.map((v,c)=> v>0 ? `${v}${COLOR_NAMES[c]}` : '').filter(Boolean).join(' + ') || '0';
    let html = `<strong>Payment:</strong> ${esc(payStr)} + ${S.pending_gold}Au &nbsp;`;
    for (let c = 0; c < 5; c++) {
      if (S.legal_mask[70 + c]) {
        html += `<button onclick="sendMove(${70+c})">Use Gold for ${COLOR_FULL[c]}</button>`;
      }
    }
    if (S.legal_mask[75]) {
      html += `<button class="primary" onclick="sendMove(75)">Confirm Payment</button>`;
    }
    bar.innerHTML = html;
  }
}

function renderNobles() {
  const row = document.getElementById('noblesRow');
  row.innerHTML = S.nobles.map((nb, i) => {
    if (!nb) return `<div class="noble" style="opacity:0.25"><span>Claimed</span></div>`;
    const pickable = !S.done && S.phase === 2 && S.legal_mask[67 + i];
    const reqs = nb.req.map((v, c) => v > 0 ? `<span class="bonus-sq c${c}">${v}</span>` : '').join('');
    return `<div class="noble ${pickable ? 'pickable' : ''}" ${pickable ? `onclick="sendMove(${67+i})"` : ''}>
      <div class="noble-pts">+3</div>
      <div class="noble-reqs">${reqs}</div>
    </div>`;
  }).join('');
}

function renderMarket() {
  const grid = document.getElementById('marketGrid');
  let html = '';
  for (let t = 2; t >= 0; t--) {
    const blindAct = 57 + t;
    const canBlind = !S.done && S.phase === 0 && S.legal_mask[blindAct];
    html += `<div class="tier-row">`;
    html += `<div class="deck-tile ${canBlind ? 'clickable' : ''}" ${canBlind ? `onclick="sendMove(${blindAct})"` : ''} title="${canBlind ? 'Click to blind-reserve top Tier '+(t+1)+' card' : ''}">
      <div style="font-weight:700;color:var(--muted)">Tier ${t+1}</div>
      <div style="font-size:16px;font-weight:800">${S.deck_remaining[t]}</div>
      <div style="font-size:10px;color:${canBlind ? 'var(--accent)' : 'var(--muted)'}">${canBlind ? 'Blind Res' : 'cards'}</div>
    </div>`;
    for (let s = 0; s < 4; s++) {
      const card = S.board[t][s];
      if (!card) {
        html += `<div class="dev-card empty"></div>`;
        continue;
      }
      const buyA = 30 + t * 4 + s;
      const resA = 45 + t * 4 + s;
      const canBuy = !S.done && S.phase === 0 && S.legal_mask[buyA];
      const canRes = !S.done && S.phase === 0 && S.legal_mask[resA];
      const costs = card.cost.map((v, c) => v > 0 ? `<span class="gem sm c${c}">${v}</span>` : '').join('');
      html += `<div class="dev-card ${canBuy ? 'affordable' : ''}">
        <div>
          <div class="card-top">
            <span class="card-pts">${card.points > 0 ? card.points : ''}</span>
            <span class="bonus-sq c${card.color}">${COLOR_NAMES[card.color]}</span>
          </div>
          <div class="card-costs">${costs}</div>
        </div>
        <div class="card-actions">
          <button class="${canBuy ? 'primary' : ''}" ${canBuy ? `onclick="sendMove(${buyA})"` : 'disabled'}>Buy</button>
          <button ${canRes ? `onclick="sendMove(${resA})"` : 'disabled'}>Res</button>
        </div>
      </div>`;
    }
    html += `</div>`;
  }
  grid.innerHTML = html;
}

function renderBank() {
  const bankEl = document.getElementById('bankGems');
  let html = '';
  for (let c = 0; c < 6; c++) {
    const cnt = selectedGems.filter(x => x === c).length;
    const cls = c === 5 ? 'bank-pile gold' : ('bank-pile' + (cnt > 0 ? ' selected' : ''));
    const click = c < 5 ? `onclick="toggleGem(${c})"` : '';
    html += `<div class="${cls}" ${click}>
      <span class="gem c${c}">${COLOR_NAMES[c]}</span>
      <span class="pile-count">${S.bank[c]}${cnt > 0 ? ` (+${cnt})` : ''}</span>
    </div>`;
  }
  bankEl.innerHTML = html;

  const act = (!S.done && S.phase === 0) ? gemSelectionToAction(selectedGems, S.legal_mask) : -1;
  const confirmBtn = document.getElementById('confirmGemsBtn');
  const clearBtn = document.getElementById('clearGemsBtn');
  const passBtn = document.getElementById('passBtn');
  const selLabel = document.getElementById('selLabel');

  confirmBtn.disabled = act < 0 || busy;
  clearBtn.disabled = selectedGems.length === 0 || busy;
  selLabel.textContent = selectedGems.length
    ? ('Selected: ' + selectedGems.map(c => COLOR_NAMES[c]).join(' '))
    : 'Click gems to take';
  if (!S.done && S.phase === 0 && S.legal_mask[66]) {
    passBtn.style.display = 'inline-block';
  } else {
    passBtn.style.display = 'none';
  }
}

function renderPlayerPanel(elId, title, p, isHuman) {
  const el = document.getElementById(elId);
  const totGems = p.gems.reduce((a,b)=>a+b, 0);
  const gemsHtml = p.gems.map((v,c)=>`<span class="gem sm c${c}" title="${COLOR_FULL[c]}">${v}</span>`).join('');
  const bonHtml = p.bonuses.map((v,c)=>`<span class="bonus-sq c${c}" title="${COLOR_FULL[c]} bonus">${v}</span>`).join('');
  let resHtml = '';
  p.reserved.forEach((r, idx) => {
    if (r.blind && !isHuman) {
      resHtml += `<div class="res-item"><span>? Tier ${r.tier + 1} (Blind Reserve)</span></div>`;
    } else {
      const c = r.card;
      const buyA = 42 + idx;
      const canBuy = isHuman && !S.done && S.phase === 0 && S.legal_mask[buyA];
      const costs = c.cost.map((v,col)=> v>0 ? `<span class="gem sm c${col}">${v}</span>` : '').join('');
      resHtml += `<div class="res-item ${canBuy ? 'affordable' : ''}">
        <div style="display:flex;align-items:center;gap:5px">
          <span class="bonus-sq c${c.color}">${COLOR_NAMES[c.color]}</span>
          <strong>${c.points}pt</strong>
          ${costs}
        </div>
        ${isHuman ? `<button class="${canBuy ? 'primary' : ''}" style="padding:3px 8px;font-size:11px" ${canBuy ? `onclick="sendMove(${buyA})"` : 'disabled'}>Buy</button>` : '<span style="font-size:11px;color:var(--muted)">Face-up</span>'}
      </div>`;
    }
  });
  el.innerHTML = `
    <div class="player-head">
      <div><strong>${esc(title)}</strong> <span style="color:var(--muted);font-size:11px">(${p.num_purchased} cards)</span></div>
      <div class="player-pts">${p.points} <span style="font-size:11px;color:var(--muted)">pts</span></div>
    </div>
    <div class="stat-row"><span class="stat-label">Gems (${totGems}/10)</span>${gemsHtml}</div>
    <div class="stat-row"><span class="stat-label">Bonuses</span>${bonHtml}</div>
    ${resHtml ? `<div style="font-size:11px;color:var(--muted);margin-top:6px">Reserved (${p.reserved.length}/3)</div><div class="res-list">${resHtml}</div>` : ''}
  `;
}

function renderBrain() {
  const show = document.getElementById('brainToggle').checked;
  const panel = document.getElementById('brainPanel');
  if (!show) { panel.style.display = 'none'; return; }
  panel.style.display = 'block';
  const b = S.last_brain;
  if (!b) {
    panel.innerHTML = `<div style="font-size:11px;color:var(--muted)">Bot Brain: waiting for first bot move...</div>`;
    return;
  }
  const wp = b.win_prob != null ? (b.win_prob * 100).toFixed(1) + '%' : 'N/A';
  const pct = b.win_prob != null ? Math.max(0, Math.min(100, b.win_prob * 100)) : 50;
  const topHtml = (b.top3 || []).map(x =>
    `<div style="display:flex;justify-content:space-between;font-size:11px;padding:2px 0"><span>${esc(x.label)}</span><span style="color:var(--accent)">${(x.prob*100).toFixed(1)}%</span></div>`
  ).join('');
  panel.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:baseline">
      <strong style="font-size:12px">Bot Brain · ${esc(b.source)}</strong>
      <span style="font-size:11px;color:var(--muted)">${b.ms}ms</span>
    </div>
    <div style="font-size:12px;margin-top:4px">Bot Win Est: <strong style="color:var(--accent)">${wp}</strong></div>
    <div class="brain-bar"><div class="brain-fill" style="width:${pct}%"></div></div>
    ${topHtml}
  `;
}

function renderLog() {
  const box = document.getElementById('moveLog');
  box.innerHTML = S.move_log.slice().reverse().map(m =>
    `<div class="log-row ${m.who}">#${m.idx} [S${m.seat} ${m.who==='human'?'You':'Bot'}] ${esc(m.label)}</div>`
  ).join('');
}

function render() {
  renderBanner();
  renderSubstep();
  renderNobles();
  renderMarket();
  renderBank();
  renderPlayerPanel('botPanel', `Bot · ${S.opponent_name} (Seat ${S.bot_seat})`, S.bot, false);
  renderPlayerPanel('humanPanel', `You (Seat ${S.human_seat})`, S.human, true);
  renderBrain();
  renderLog();
}

function sendMove(action) {
  if (busy) return;
  apiPost('/api/move', {action});
}

document.getElementById('confirmGemsBtn').addEventListener('click', () => {
  const act = gemSelectionToAction(selectedGems, S.legal_mask);
  if (act >= 0) sendMove(act);
});
document.getElementById('clearGemsBtn').addEventListener('click', () => {
  selectedGems = [];
  renderBank();
});
document.getElementById('passBtn').addEventListener('click', () => sendMove(66));
document.getElementById('brainToggle').addEventListener('change', renderBrain);
document.getElementById('newGameBtn').addEventListener('click', () => {
  const opp = document.getElementById('oppSelect').value;
  const seat = parseInt(document.getElementById('seatSelect').value, 10);
  const seedRaw = document.getElementById('seedInput').value.trim();
  const deal_seed = seedRaw === '' ? null : parseInt(seedRaw, 10);
  apiPost('/api/new', {opponent_id: opp, human_seat: seat, deal_seed});
});

fetchState();
</script>
</body>
</html>
"""


def make_handler(session: GameSession):
    class SplendorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep terminal output quiet

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 65536:
                raise ValueError("Invalid request body length")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/state":
                self._send_json(HTTPStatus.OK, session.get_state_payload())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/new":
                    opp = str(body.get("opponent_id", "g10_puct"))
                    seat = int(body.get("human_seat", 0))
                    seed = body.get("deal_seed", None)
                    deal_seed = None if seed is None else int(seed)
                    state = session.new_game(human_seat=seat, opponent_id=opp, deal_seed=deal_seed)
                    self._send_json(HTTPStatus.OK, state)
                    return
                if self.path == "/api/move":
                    if "action" not in body:
                        raise ValueError("Missing 'action'")
                    action = int(body["action"])
                    state = session.apply_human_action(action)
                    self._send_json(HTTPStatus.OK, state)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return SplendorHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Official 2P Splendor vs G10+PUCT in your browser")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="G10 checkpoint path")
    parser.add_argument("--puct-sims", type=int, default=128, help="PUCT simulations for G10+PUCT (default: 128)")
    parser.add_argument("--c-puct", type=float, default=1.5, help="PUCT exploration constant (default: 1.5)")
    args = parser.parse_args()

    session = GameSession(ckpt_path=args.ckpt, puct_sims=args.puct_sims, c_puct=args.c_puct)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    print(f"Splendor Official 2P Web UI running at http://{args.host}:{args.port}/ (ckpt={args.ckpt.name})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        session.close()


if __name__ == "__main__":
    main()
