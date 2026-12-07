"""IMMUTABLE paired seat-swapped deal evaluator for 2-player Splendor.

Do NOT modify this file during autoresearch trials.

Contract:
  - Separate untouched `dev` and `holdout` deal seed ranges:
      dev:     [100_000, 100_000 + num_deals)
      holdout: [1_000_000, 1_000_000 + num_deals)
  - Every deal `d` is played twice: once as Seat 0 and once as Seat 1.
  - Draws count as 0.5.
  - Reports winrate, 100-round cap rate by opponent and seat, episode length,
    and per-deal outcomes.
  - Computes paired difference and 95% confidence interval clustered by deal
    between candidate and baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env.splendor_env import SplendorEnv
import policy as policy_mod
from wrapper import NUM_ACTIONS, MaskedPolicyWrapper, state_dict_sha256

DEV_SEED_BASE: int = 100_000
HOLDOUT_SEED_BASE: int = 1_000_000

# Two-sided 95% Student-t critical values for small df; normal 1.95996 for df >= 60.
_T_CRIT_95: dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    25: 2.0595, 30: 2.0423, 40: 2.0211, 50: 2.0086, 60: 2.0003,
}


def t_crit_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 60:
        return 1.959963984540054
    keys = sorted(_T_CRIT_95.keys())
    for lo, hi in zip(keys, keys[1:]):
        if lo < df < hi:
            w = (df - lo) / (hi - lo)
            return _T_CRIT_95[lo] * (1.0 - w) + _T_CRIT_95[hi] * w
    return 1.959963984540054


def get_deal_seeds(split: str, num_deals: int) -> list[int]:
    if split == "dev":
        base = DEV_SEED_BASE
        if base + num_deals > HOLDOUT_SEED_BASE:
            raise ValueError(
                f"dev num_deals={num_deals} overlaps HOLDOUT_SEED_BASE={HOLDOUT_SEED_BASE}"
            )
    elif split == "holdout":
        base = HOLDOUT_SEED_BASE
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'holdout'.")
    if num_deals <= 0:
        raise ValueError(f"num_deals must be > 0, got {num_deals}")
    return [base + i for i in range(num_deals)]


def _load_policy_module_from_source(source: str, label: str) -> types.ModuleType:
    mod_name = f"_splendor_policy_snapshot_{abs(hash(label))}"
    mod = types.ModuleType(mod_name)
    sys.modules[mod_name] = mod
    exec(compile(source, f"<ckpt:{label}>", "exec"), mod.__dict__)
    return mod


def load_wrapped_policy(ckpt_path: Path, obs_dim: int, device: str = "cpu") -> tuple[MaskedPolicyWrapper, str]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        policy_cfg = payload.get("policy_config", {})
        ckpt_obs_dim = int(payload.get("obs_dim", obs_dim))
        policy_source = payload.get("policy_source")
    else:
        state_dict = payload
        policy_cfg = {}
        ckpt_obs_dim = obs_dim
        policy_source = None

    mod = (
        _load_policy_module_from_source(policy_source, str(ckpt_path))
        if isinstance(policy_source, str) and policy_source.strip()
        else policy_mod
    )
    base_policy = mod.build_policy(
        obs_dim=ckpt_obs_dim, num_actions=NUM_ACTIONS, **policy_cfg
    )
    wrapped = MaskedPolicyWrapper(base_policy, num_actions=NUM_ACTIONS).to(device)
    wrapped.load_state_dict(state_dict)
    wrapped.eval()
    return wrapped, state_dict_sha256(wrapped)


def _score_from_info(info: dict[str, Any]) -> float:
    if info.get("win", 0):
        return 1.0
    if info.get("draw", 0):
        return 0.5
    return 0.0


def evaluate_opponent(
    wrapped_policy: MaskedPolicyWrapper,
    opponent: str,
    deal_seeds: list[int],
    batch_size: int = 64,
    device: str = "cpu",
    stochastic: bool = False,
    eval_seed: int = 0,
    mcts_sims: int = 64,
) -> dict[str, Any]:
    """Run paired seat-swapped evaluation on all `deal_seeds` against `opponent`."""
    jobs: list[tuple[int, int]] = []
    for d in deal_seeds:
        jobs.append((d, 0))
        jobs.append((d, 1))

    n_lanes = min(batch_size, len(jobs))
    env_kwargs: dict[str, Any] = dict(
        num_envs=n_lanes,
        opponent=opponent,
        seat_mode="balanced",
        log_interval=100_000,
        auto_reset=True,
    )
    if opponent == "mcts":
        env_kwargs["mcts_sims"] = int(mcts_sims)
    env = SplendorEnv(**env_kwargs)
    gen = torch.Generator(device=device).manual_seed(int(eval_seed)) if stochastic else None

    per_job: dict[tuple[int, int], dict[str, Any]] = {}
    try:
        for start in range(0, len(jobs), n_lanes):
            chunk = jobs[start : start + n_lanes]
            k = len(chunk)
            pad_deals = [c[0] for c in chunk] + [chunk[-1][0]] * (n_lanes - k)
            pad_seats = [c[1] for c in chunk] + [chunk[-1][1]] * (n_lanes - k)

            obs, _ = env.reset_deals(pad_deals, seats=pad_seats)
            active = [i < k for i in range(n_lanes)]

            while any(active):
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                with torch.no_grad():
                    if stochastic:
                        logits, _ = wrapped_policy.forward_eval(obs_t)
                        probs = torch.softmax(logits, dim=-1)
                        actions = (
                            torch.multinomial(probs, 1, generator=gen)
                            .squeeze(-1)
                            .cpu()
                            .numpy()
                            .astype(np.int32)
                        )
                    else:
                        actions = wrapped_policy.act_greedy(obs_t).cpu().numpy().astype(np.int32)

                obs, _rewards, terminals, truncations, _infos = env.step(actions)
                for i in range(k):
                    if active[i] and (terminals[i] or truncations[i]):
                        ep = env.get_last_episode_info(i)
                        per_job[chunk[i]] = ep
                        active[i] = False
    finally:
        env.close()

    per_deal: list[dict[str, Any]] = []
    seat0_scores: list[float] = []
    seat1_scores: list[float] = []
    seat0_caps: list[int] = []
    seat1_caps: list[int] = []
    ep_lengths: list[int] = []
    half_turns: list[int] = []
    wins = 0
    draws = 0
    losses = 0

    for d in deal_seeds:
        e0 = per_job[(d, 0)]
        e1 = per_job[(d, 1)]
        s0 = _score_from_info(e0)
        s1 = _score_from_info(e1)
        c0 = int(bool(e0.get("cap_hit", 0)))
        c1 = int(bool(e1.get("cap_hit", 0)))

        for e in (e0, e1):
            wins += int(bool(e.get("win", 0)))
            draws += int(bool(e.get("draw", 0)))
            losses += int(bool(e.get("loss", 0)))
            ep_lengths.append(int(e.get("episode_length", 0)))
            half_turns.append(int(e.get("half_turns", 0)))

        seat0_scores.append(s0)
        seat1_scores.append(s1)
        seat0_caps.append(c0)
        seat1_caps.append(c1)

        per_deal.append(
            {
                "deal_seed": int(d),
                "seat0_score": s0,
                "seat1_score": s1,
                "deal_score": 0.5 * (s0 + s1),
                "seat0_cap_hit": c0,
                "seat1_cap_hit": c1,
                "seat0_len": int(e0.get("episode_length", 0)),
                "seat1_len": int(e1.get("episode_length", 0)),
            }
        )

    deal_scores = np.array([row["deal_score"] for row in per_deal], dtype=np.float64)
    return {
        "opponent": opponent,
        "num_deals": len(deal_seeds),
        "num_games": 2 * len(deal_seeds),
        "winrate": float(deal_scores.mean()),
        "seat0_winrate": float(np.mean(seat0_scores)),
        "seat1_winrate": float(np.mean(seat1_scores)),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "cap_rate": float(np.mean(seat0_caps + seat1_caps)),
        "seat0_cap_rate": float(np.mean(seat0_caps)),
        "seat1_cap_rate": float(np.mean(seat1_caps)),
        "mean_episode_length": float(np.mean(ep_lengths)),
        "mean_half_turns": float(np.mean(half_turns)),
        "per_deal": per_deal,
    }


def compute_paired_comparison(
    cand_opp_result: dict[str, Any],
    base_opp_result: dict[str, Any],
) -> dict[str, float | int]:
    """Paired difference + 95% CI clustered by deal (each deal = mean of Seat 0 & Seat 1)."""
    cand_map = {int(r["deal_seed"]): float(r["deal_score"]) for r in cand_opp_result["per_deal"]}
    base_map = {int(r["deal_seed"]): float(r["deal_score"]) for r in base_opp_result["per_deal"]}
    if set(cand_map.keys()) != set(base_map.keys()):
        raise ValueError(
            f"Deal-set mismatch between candidate ({len(cand_map)} deals) "
            f"and baseline ({len(base_map)} deals)."
        )
    common_deals = sorted(cand_map.keys())
    n = len(common_deals)
    if n < 2:
        raise ValueError(f"Paired CI requires at least 2 deals, got {n}.")

    diffs = np.array([cand_map[d] - base_map[d] for d in common_deals], dtype=np.float64)
    mean_diff = float(diffs.mean())
    se = float(diffs.std(ddof=1) / math.sqrt(n))
    half = float(t_crit_95(n - 1) * se)

    return {
        "num_deals": n,
        "paired_delta": mean_diff,
        "se": se,
        "ci_95_half": half,
        "ci_95_low": mean_diff - half,
        "ci_95_high": mean_diff + half,
        "cand_winrate": float(cand_opp_result["winrate"]),
        "base_winrate": float(base_opp_result["winrate"]),
    }


def evaluate_checkpoint(
    ckpt_path: Path,
    split: str = "dev",
    num_deals: int = 256,
    opponents: tuple[str, ...] = ("random", "greedy"),
    batch_size: int = 64,
    device: str = "cpu",
    stochastic: bool = False,
    eval_seed: int = 0,
    mcts_sims: int = 64,
) -> dict[str, Any]:
    t0 = time.monotonic()
    deal_seeds = get_deal_seeds(split, num_deals)

    # Probe obs_dim from env
    probe = SplendorEnv(num_envs=1)
    obs_dim = int(probe.single_observation_space.shape[0])
    probe.close()

    wrapped, state_sha = load_wrapped_policy(ckpt_path, obs_dim=obs_dim, device=device)

    results_by_opp: dict[str, Any] = {}
    for opp in opponents:
        results_by_opp[opp] = evaluate_opponent(
            wrapped_policy=wrapped,
            opponent=opp,
            deal_seeds=deal_seeds,
            batch_size=batch_size,
            device=device,
            stochastic=stochastic,
            eval_seed=eval_seed,
            mcts_sims=mcts_sims,
        )

    eval_sec = time.monotonic() - t0
    report: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "state_sha256": state_sha,
        "split": split,
        "num_deals": num_deals,
        "seed_base": DEV_SEED_BASE if split == "dev" else HOLDOUT_SEED_BASE,
        "stochastic": bool(stochastic),
        "eval_seed": int(eval_seed),
        "eval_sec": round(eval_sec, 4),
        "opponents": results_by_opp,
    }
    if "mcts" in opponents:
        report["mcts_sims"] = int(mcts_sims)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired seat-swapped Splendor evaluator.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Candidate checkpoint path")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--num-deals", type=int, default=256)
    parser.add_argument(
        "--opponents",
        nargs="+",
        choices=["random", "greedy", "mcts", "noble", "midrow", "toprow"],
        default=["random", "greedy"],
    )
    parser.add_argument("--include-mcts", action="store_true", default=False, help="Append mcts to opponents")
    parser.add_argument("--mcts-sims", type=int, default=64, help="MCTS simulations per move when evaluating mcts")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--stochastic", action="store_true", default=False)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--baseline-eval", type=Path, default=None, help="Existing baseline eval JSON")
    parser.add_argument("--baseline-ckpt", type=Path, default=None, help="Baseline checkpoint to evaluate on same deals")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    opponents = list(args.opponents)
    if args.include_mcts and "mcts" not in opponents:
        opponents.append("mcts")
    report = evaluate_checkpoint(
        ckpt_path=args.ckpt,
        split=args.split,
        num_deals=args.num_deals,
        opponents=tuple(opponents),
        batch_size=args.batch_size,
        device=args.device,
        stochastic=args.stochastic,
        eval_seed=args.eval_seed,
        mcts_sims=args.mcts_sims,
    )

    base_report: dict[str, Any] | None = None
    if args.baseline_eval is not None:
        base_report = json.loads(args.baseline_eval.read_text(encoding="utf-8"))
        if base_report.get("split") != report["split"]:
            raise ValueError(
                f"Split mismatch: candidate={report['split']} vs baseline={base_report.get('split')}"
            )
        if bool(base_report.get("stochastic")) != bool(report["stochastic"]):
            raise ValueError(
                f"Stochastic flag mismatch: candidate={report['stochastic']} vs baseline={base_report.get('stochastic')}"
            )
    elif args.baseline_ckpt is not None:
        base_report = evaluate_checkpoint(
            ckpt_path=args.baseline_ckpt,
            split=args.split,
            num_deals=args.num_deals,
            opponents=tuple(opponents),
            batch_size=args.batch_size,
            device=args.device,
            stochastic=args.stochastic,
            eval_seed=args.eval_seed,
            mcts_sims=args.mcts_sims,
        )

    if base_report is not None:
        paired: dict[str, Any] = {}
        for opp in opponents:
            if opp in base_report.get("opponents", {}):
                paired[opp] = compute_paired_comparison(
                    report["opponents"][opp], base_report["opponents"][opp]
                )
        report["paired_vs_baseline"] = paired
        report["baseline_ckpt"] = base_report.get("ckpt")
        report["baseline_state_sha256"] = base_report.get("state_sha256")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    parts = [f"[EVAL {args.split}] deals={args.num_deals} sec={report['eval_sec']:.2f}"]
    for opp in opponents:
        r = report["opponents"][opp]
        parts.append(
            f"{opp}: wr={r['winrate']:.4f} (s0={r['seat0_winrate']:.4f}, s1={r['seat1_winrate']:.4f}, "
            f"cap={r['cap_rate']:.4f})"
        )
    if "paired_vs_baseline" in report:
        for opp in ("greedy", "mcts"):
            if opp in report["paired_vs_baseline"]:
                p = report["paired_vs_baseline"][opp]
                parts.append(
                    f"delta_{opp}={p['paired_delta']:+.4f} ± {p['ci_95_half']:.4f} "
                    f"[{p['ci_95_low']:+.4f}, {p['ci_95_high']:+.4f}]"
                )
    print(" | ".join(parts))


if __name__ == "__main__":
    main()
