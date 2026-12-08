"""Seeded Splendor match runner -> self-contained HTML/SVG interactive replay.

Usage:
  python replay.py --ckpt runs/base_s101/final.pt --opponent greedy --deal-seed 100000 --seat 0 --out replay.html
  python replay.py --opponent greedy --deal-seed 100000 --seat 0 --out replay.html  # random legal player
"""

from __future__ import annotations

import argparse
import html
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env.splendor_env import (
    NUM_ACTIONS,
    OBS_DIM,
    OBS_IS_PLAYER_2_IDX,
    OBS_LEGAL_MASK_START,
    OBS_META_START,
    SplendorEnv,
)
from eval import load_wrapped_policy

COLOR_NAMES = ["W", "U", "G", "R", "B", "Gold"]
COLOR_FULL = ["Diamond (W)", "Sapphire (U)", "Emerald (G)", "Ruby (R)", "Onyx (B)", "Gold"]
TAKE3_COMBOS = list(combinations(range(5), 3))
TAKE2_COMBOS = list(combinations(range(5), 2))


def format_action(action: int) -> str:
    if 0 <= action <= 9:
        a, b, c = TAKE3_COMBOS[action]
        return f"Take 3: {COLOR_NAMES[a]}, {COLOR_NAMES[b]}, {COLOR_NAMES[c]}"
    if 10 <= action <= 19:
        a, b = TAKE2_COMBOS[action - 10]
        return f"Take 2 diff: {COLOR_NAMES[a]}, {COLOR_NAMES[b]}"
    if 20 <= action <= 24:
        return f"Take 1: {COLOR_NAMES[action - 20]}"
    if 25 <= action <= 29:
        return f"Take 2 same: {COLOR_NAMES[action - 25]}"
    if 30 <= action <= 41:
        idx = action - 30
        return f"Buy Board T{idx // 4 + 1} Slot {idx % 4 + 1}"
    if 42 <= action <= 44:
        return f"Buy Reserved #{action - 42 + 1}"
    if 45 <= action <= 56:
        idx = action - 45
        return f"Reserve Board T{idx // 4 + 1} Slot {idx % 4 + 1}"
    if 57 <= action <= 59:
        return f"Blind Reserve T{action - 57 + 1}"
    if 60 <= action <= 65:
        return f"Discard {COLOR_NAMES[action - 60]}"
    if action == 66:
        return "Pass"
    if 67 <= action <= 69:
        return f"Pick Noble #{action - 67 + 1}"
    if 70 <= action <= 74:
        return f"Pay Gold for {COLOR_NAMES[action - 70]}"
    if action == 75:
        return "Confirm Payment"
    return f"Unknown({action})"


def _decode_card(vec: np.ndarray) -> dict[str, Any] | None:
    if float(vec[0]) < 0.5:
        return None
    bonus = int(np.argmax(vec[1:6]))
    pts = int(round(float(vec[6]) * 5.0))
    cost = [int(round(float(v) * 7.0)) for v in vec[7:12]]
    return {"bonus": bonus, "pts": pts, "cost": cost}


def decode_obs(obs: np.ndarray) -> dict[str, Any]:
    """Decode the 320-float learner-perspective observation into a JSON-friendly frame."""
    bank = [int(round(float(obs[i]) * 4.0)) for i in range(5)] + [int(round(float(obs[5]) * 5.0))]

    board: list[list[dict[str, Any] | None]] = []
    for t in range(3):
        row = []
        for s in range(4):
            off = 6 + (t * 4 + s) * 12
            row.append(_decode_card(obs[off : off + 12]))
        board.append(row)

    nobles: list[dict[str, Any] | None] = []
    for n in range(3):
        off = 150 + n * 6
        if float(obs[off]) < 0.5:
            nobles.append(None)
        else:
            req = [int(round(float(v) * 4.0)) for v in obs[off + 1 : off + 6]]
            nobles.append({"pts": 3, "req": req})

    # Self state: 168..216
    s_gems = [int(round(float(obs[168 + i]) * 4.0)) for i in range(5)] + [int(round(float(obs[173]) * 5.0))]
    s_bonuses = [int(round(float(obs[174 + i]) * 7.0)) for i in range(5)]
    s_pts = int(round(float(obs[179]) * 15.0))
    s_purchased = int(round(float(obs[180]) * 20.0))
    s_reserved = []
    for r in range(3):
        off = 181 + r * 12
        card = _decode_card(obs[off : off + 12])
        if card is not None:
            s_reserved.append(card)

    # Opponent state: 217..248
    o_gems = [int(round(float(obs[217 + i]) * 4.0)) for i in range(5)] + [int(round(float(obs[222]) * 5.0))]
    o_bonuses = [int(round(float(obs[223 + i]) * 7.0)) for i in range(5)]
    o_pts = int(round(float(obs[228]) * 15.0))
    o_purchased = int(round(float(obs[229]) * 20.0))
    o_num_res = int(round(float(obs[230]) * 3.0))

    legal_count = int((obs[OBS_LEGAL_MASK_START:OBS_DIM] > 0.5).sum())
    return {
        "bank": bank,
        "board": board,
        "nobles": nobles,
        "self": {
            "gems": s_gems,
            "bonuses": s_bonuses,
            "pts": s_pts,
            "purchased": s_purchased,
            "reserved": s_reserved,
        },
        "opp": {
            "gems": o_gems,
            "bonuses": o_bonuses,
            "pts": o_pts,
            "purchased": o_purchased,
            "num_reserved": o_num_res,
        },
        "meta": {
            "is_discard": bool(obs[OBS_META_START] > 0.5),
            "is_pick_noble": bool(obs[OBS_META_START + 1] > 0.5),
            "is_pay_gold": bool(obs[OBS_META_START + 2] > 0.5),
            "round": int(round(float(obs[OBS_META_START + 9]) * 100.0)),
            "is_last_round": bool(obs[OBS_META_START + 10] > 0.5),
            "is_player_2": bool(obs[OBS_IS_PLAYER_2_IDX] > 0.5),
            "legal_count": legal_count,
        },
    }


def record_match(
    ckpt_path: Path | None,
    opponent: str,
    deal_seed: int,
    seat: int,
    label: str = "Agent",
    mcts_sims: int = 64,
) -> dict[str, Any]:
    env_kwargs: dict[str, Any] = dict(
        num_envs=1, opponent=opponent, seat_mode="balanced", auto_reset=False
    )
    if opponent == "mcts":
        env_kwargs["mcts_sims"] = int(mcts_sims)
    env = SplendorEnv(**env_kwargs)
    obs_dim = int(env.single_observation_space.shape[0])

    wrapped = None
    if ckpt_path is not None:
        wrapped, _ = load_wrapped_policy(ckpt_path, obs_dim=obs_dim, device="cpu")

    rng = np.random.default_rng(deal_seed + seat * 997)
    frames: list[dict[str, Any]] = []
    try:
        env.set_trace(True, 0)
        obs, _ = env.reset_deals([deal_seed], seats=[seat])
        step_idx = 0

        while True:
            obs0 = obs[0].copy()
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            value_est: float | None = None
            if wrapped is not None:
                with torch.no_grad():
                    logits, val = wrapped.forward_eval(obs_t)
                    action = int(logits.argmax(dim=-1).item())
                    value_est = float(val.item())
            else:
                legal = np.flatnonzero(obs0[-NUM_ACTIONS:] > 0.5)
                action = int(rng.choice(legal))

            frame = decode_obs(obs0)
            frame["step"] = step_idx
            frame["action"] = action
            frame["action_text"] = format_action(action)
            frame["value_est"] = round(value_est, 4) if value_est is not None else None
            frames.append(frame)

            obs, rewards, terminals, truncations, _ = env.step(np.array([action], dtype=np.int32))
            step_idx += 1
            if bool(terminals[0]) or bool(truncations[0]) or step_idx >= 400:
                ep_info = env.get_last_episode_info(0)
                trace = env.get_trace(0)
                final_frame = decode_obs(obs[0].copy())
                final_frame["step"] = step_idx
                final_frame["action"] = None
                final_frame["action_text"] = "Game Over"
                final_frame["value_est"] = None
                frames.append(final_frame)
                break
    finally:
        env.close()

    formatted_trace = []
    if isinstance(trace, list):
        for entry in trace:
            if isinstance(entry, dict):
                act = entry.get("action")
                formatted_trace.append(
                    {
                        **entry,
                        "action_text": format_action(int(act)) if act is not None else "",
                    }
                )
            else:
                formatted_trace.append(entry)

    return {
        "title": f"Splendor Replay — {label} (Seat {seat}) vs {opponent.title()}Bot (Deal #{deal_seed})",
        "label": label,
        "opponent": opponent,
        "deal_seed": int(deal_seed),
        "seat": int(seat),
        "outcome": ep_info,
        "trace_len": len(formatted_trace),
        "trace": formatted_trace,
        "frames": frames,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --card:#0b1220; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 18px; }
  h1 { font-size: 18px; margin: 0 0 8px; }
  .banner { display:flex; gap:14px; flex-wrap:wrap; align-items:center; background:var(--panel); padding:10px 14px; border-radius:10px; margin-bottom:12px; font-size:13px; }
  .controls { display:flex; gap:8px; align-items:center; margin-bottom:12px; }
  button { background:#334155; color:#fff; border:none; border-radius:6px; padding:6px 12px; cursor:pointer; font-weight:600; }
  button:hover { background:#475569; }
  input[type=range] { flex:1; }
  .grid { display:grid; grid-template-columns: 1fr 290px; gap:14px; }
  .panel { background:var(--panel); border-radius:10px; padding:12px; }
  .row { display:flex; gap:8px; margin-bottom:8px; align-items:center; }
  .tier-lbl { width:26px; font-size:12px; color:var(--muted); font-weight:700; }
  .card { flex:1; min-height:76px; background:var(--card); border:1px solid #334155; border-radius:8px; padding:6px 8px; display:flex; flex-direction:column; justify-content:space-between; }
  .card.empty { opacity:0.35; justify-content:center; align-items:center; font-size:12px; color:var(--muted); }
  .card-top { display:flex; justify-content:space-between; align-items:center; font-weight:700; }
  .pts { font-size:16px; color:#facc15; }
  .costs { display:flex; gap:4px; flex-wrap:wrap; margin-top:6px; }
  .pip { display:inline-flex; align-items:center; justify-content:center; width:20px; height:20px; border-radius:999px; font-size:11px; font-weight:700; border:1px solid rgba(255,255,255,0.25); }
  .c0 { background:#f8fafc; color:#0f172a; }
  .c1 { background:#2563eb; color:#fff; }
  .c2 { background:#16a34a; color:#fff; }
  .c3 { background:#dc2626; color:#fff; }
  .c4 { background:#334155; color:#f8fafc; }
  .c5 { background:#eab308; color:#0f172a; }
  .nobles { display:flex; gap:8px; margin-bottom:10px; }
  .noble { flex:1; background:#172033; border:1px solid #a16207; border-radius:8px; padding:6px 8px; }
  .bank { display:flex; gap:8px; align-items:center; margin-bottom:10px; font-size:13px; }
  .stat-box { background:var(--card); border-radius:8px; padding:10px; margin-bottom:10px; font-size:13px; }
  .stat-box h3 { margin:0 0 6px; font-size:14px; display:flex; justify-content:space-between; }
  .log { max-height:240px; overflow:auto; font-size:12px; background:var(--card); border-radius:8px; padding:8px; }
  .log-item { padding:3px 5px; border-radius:4px; cursor:pointer; }
  .log-item.active { background:#1e3a5f; color:#7dd3fc; font-weight:600; }
</style>
</head>
<body>
<div class="wrap">
  <h1>__TITLE__</h1>
  <div class="banner" id="banner"></div>
  <div class="controls">
    <button id="prevBtn">&larr; Prev</button>
    <button id="playBtn">Play</button>
    <button id="nextBtn">Next &rarr;</button>
    <input id="scrubber" type="range" min="0" max="0" value="0" />
    <span id="stepLbl" style="min-width:90px;text-align:right;font-size:13px;"></span>
  </div>
  <div class="grid">
    <div class="panel">
      <div class="bank" id="bank"></div>
      <div class="nobles" id="nobles"></div>
      <div id="board"></div>
    </div>
    <div class="panel">
      <div class="stat-box" id="selfBox"></div>
      <div class="stat-box" id="oppBox"></div>
      <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">Learner Decision Log</div>
      <div class="log" id="log"></div>
      <div style="font-size:12px;color:var(--muted);margin:8px 0 4px;">Full Move Trace (Both Seats)</div>
      <div class="log" id="traceLog" style="max-height:150px;"></div>
    </div>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;
const NAMES = ["W","U","G","R","B","Au"];
let idx = 0, timer = null;
const scrubber = document.getElementById("scrubber");
scrubber.max = Math.max(0, DATA.frames.length - 1);

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function pip(c, v) { return `<span class="pip c${c}" title="${NAMES[c]}">${v}</span>`; }

function render() {
  const f = DATA.frames[idx];
  const o = DATA.outcome || {};
  const verdict = o.win ? "WIN" : (o.draw ? "DRAW" : "LOSS");
  document.getElementById("banner").innerHTML =
    `<strong>Result: ${verdict}</strong>` +
    `<span>Score: ${o.points_self ?? "?"} - ${o.points_opp ?? "?"}</span>` +
    `<span>Round: ${f.meta.round}${f.meta.is_last_round ? " (FINAL)" : ""}</span>` +
    `<span>Phase: ${f.meta.is_discard ? "DISCARD" : (f.meta.is_pick_noble ? "PICK NOBLE" : (f.meta.is_pay_gold ? "PAY GOLD" : "MAIN"))}</span>` +
    `<span>Action: <strong>${f.action_text}</strong></span>` +
    (f.value_est !== null ? `<span>V(s): ${f.value_est.toFixed(3)}</span>` : "") +
    (o.cap_hit ? `<span style="color:#f87171;">100-round cap hit</span>` : "");

  document.getElementById("stepLbl").textContent = `Step ${idx}/${DATA.frames.length - 1}`;
  scrubber.value = idx;

  document.getElementById("bank").innerHTML =
    `<strong>Bank:</strong> ` + f.bank.map((v, c) => pip(c, v)).join(" ");

  document.getElementById("nobles").innerHTML = f.nobles.map((n, i) => {
    if (!n) return `<div class="noble" style="opacity:.35">Noble ${i+1} claimed</div>`;
    const reqs = n.req.map((v, c) => v > 0 ? pip(c, v) : "").join(" ");
    return `<div class="noble"><div class="card-top"><span>Noble</span><span class="pts">3</span></div><div class="costs">${reqs}</div></div>`;
  }).join("");

  document.getElementById("board").innerHTML = [2, 1, 0].map(t => {
    const cards = f.board[t].map(card => {
      if (!card) return `<div class="card empty">Empty</div>`;
      const costs = card.cost.map((v, c) => v > 0 ? pip(c, v) : "").join("");
      return `<div class="card"><div class="card-top">${pip(card.bonus, NAMES[card.bonus])}<span class="pts">${card.pts || ""}</span></div><div class="costs">${costs}</div></div>`;
    }).join("");
    return `<div class="row"><div class="tier-lbl">T${t+1}</div>${cards}</div>`;
  }).join("");

  const s = f.self, op = f.opp;
  document.getElementById("selfBox").innerHTML =
    `<h3><span>${esc(DATA.label)} (Seat ${DATA.seat})</span><span class="pts">${s.pts} pts</span></h3>` +
    `<div>Gems: ${s.gems.map((v, c) => pip(c, v)).join(" ")}</div>` +
    `<div style="margin-top:4px">Bonuses: ${s.bonuses.map((v, c) => pip(c, v)).join(" ")}</div>` +
    `<div style="margin-top:4px;color:var(--muted)">Cards: ${s.purchased} | Reserved: ${s.reserved.length}</div>`;

  document.getElementById("oppBox").innerHTML =
    `<h3><span>${esc(DATA.opponent)}Bot</span><span class="pts">${op.pts} pts</span></h3>` +
    `<div>Gems: ${op.gems.map((v, c) => pip(c, v)).join(" ")}</div>` +
    `<div style="margin-top:4px">Bonuses: ${op.bonuses.map((v, c) => pip(c, v)).join(" ")}</div>` +
    `<div style="margin-top:4px;color:var(--muted)">Cards: ${op.purchased} | Reserved: ${op.num_reserved}</div>`;

  document.getElementById("log").innerHTML = DATA.frames.map((fr, i) =>
    `<div class="log-item ${i === idx ? "active" : ""}" onclick="go(${i})">#${i} [R${fr.meta.round}] ${esc(fr.action_text)}</div>`
  ).join("");

  document.getElementById("traceLog").innerHTML = (DATA.trace || []).map((tr, i) => {
    const p = tr.player !== undefined ? tr.player : tr.seat;
    const who = p === DATA.seat ? esc(DATA.label) : esc(DATA.opponent) + "Bot";
    return `<div class="log-item">#${i} [S${p} ${who}] ${esc(tr.action_text || tr.action)}</div>`;
  }).join("");
}

function go(i) { idx = Math.max(0, Math.min(DATA.frames.length - 1, i)); render(); }
document.getElementById("prevBtn").onclick = () => go(idx - 1);
document.getElementById("nextBtn").onclick = () => go(idx + 1);
scrubber.oninput = (e) => go(parseInt(e.target.value, 10));
document.getElementById("playBtn").onclick = () => {
  if (timer) { clearInterval(timer); timer = null; document.getElementById("playBtn").textContent = "Play"; return; }
  document.getElementById("playBtn").textContent = "Pause";
  timer = setInterval(() => { if (idx >= DATA.frames.length - 1) { clearInterval(timer); timer = null; document.getElementById("playBtn").textContent = "Play"; } else { go(idx + 1); } }, 450);
};
render();
</script>
</body>
</html>
"""


def render_html(replay_data: dict[str, Any]) -> str:
    title = html.escape(replay_data["title"])
    data_json = json.dumps(replay_data).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__TITLE__", title).replace("__DATA_JSON__", data_json)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate self-contained HTML/SVG Splendor replay.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Policy checkpoint (omit for random legal player)")
    parser.add_argument("--label", type=str, default="Policy")
    parser.add_argument("--opponent", choices=["greedy", "random", "mcts"], default="greedy")
    parser.add_argument("--mcts-sims", type=int, default=64)
    parser.add_argument("--deal-seed", type=int, default=100_000)
    parser.add_argument("--seat", type=int, choices=[0, 1], default=0)
    parser.add_argument("--out", type=Path, required=True, help="Output HTML file path")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON dump path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label = args.label if args.ckpt is not None else "RandomLegal"
    data = record_match(
        ckpt_path=args.ckpt,
        opponent=args.opponent,
        deal_seed=args.deal_seed,
        seat=args.seat,
        label=label,
        mcts_sims=args.mcts_sims,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_html(data), encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    o = data["outcome"]
    print(
        f"[REPLAY OK] out={args.out} frames={len(data['frames'])} "
        f"win={o.get('win')} draw={o.get('draw')} pts={o.get('points_self')}-{o.get('points_opp')}"
    )


if __name__ == "__main__":
    main()
