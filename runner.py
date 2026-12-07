"""IMMUTABLE outer autoresearch ratchet for 2-player Splendor.

Do NOT modify this file during autoresearch trials.

Enforces:
  1. Hard wall-clock timeout per trial (external to mutable train.py).
  2. Fresh random initialization per trial from `--seed` (no silent resume).
  3. Exact SHA-256 hashing of init and end checkpoints + mutable code diff.
  4. Fresh-process paired seat-swapped dev evaluation via immutable `eval.py`.
  5. Structured ledger logging to `results.tsv` with all Section 6 columns.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from wrapper import file_sha256, raw_state_dict_sha256

ROOT = Path(__file__).resolve().parent
RESULTS_TSV = ROOT / "results.tsv"

TSV_COLUMNS = [
    "trial_id",
    "git_diff_hash",
    "init_ckpt",
    "end_ckpt",
    "seed",
    "updates",
    "learner_decisions",
    "completed_games",
    "train_sec",
    "eval_sec",
    "wr_random",
    "wr_greedy",
    "paired_delta_vs_base",
    "ci_95",
    "cap_rate",
    "status",
]


def compute_mutable_diff_hash() -> str:
    """Deterministic 16-char SHA-256 of mutable files (policy.py, train.py) + git diff if available."""
    h = hashlib.sha256()
    try:
        in_git = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if in_git.returncode == 0 and in_git.stdout.strip() == "true":
            head = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if head.returncode == 0:
                h.update(b"HEAD:" + head.stdout.strip().encode("utf-8") + b"\n")
            diff = subprocess.run(
                ["git", "diff", "HEAD", "--", "policy.py", "train.py"],
                cwd=ROOT,
                capture_output=True,
                timeout=5,
            )
            if diff.returncode == 0:
                h.update(b"DIFF:" + diff.stdout + b"\n")
    except Exception:
        pass

    for fname in ("policy.py", "train.py"):
        fpath = ROOT / fname
        h.update(f"FILE:{fname}\n".encode("utf-8"))
        if fpath.exists():
            h.update(fpath.read_bytes())
        h.update(b"\n")
    return h.hexdigest()[:16]


def ensure_tsv_header(tsv_path: Path) -> None:
    if not tsv_path.exists() or tsv_path.stat().st_size == 0:
        tsv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tsv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(TSV_COLUMNS)


def append_tsv_row(tsv_path: Path, row: dict[str, Any]) -> None:
    ensure_tsv_header(tsv_path)
    with open(tsv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow([row.get(col, "NA") for col in TSV_COLUMNS])


def run_with_hard_timeout(
    cmd: list[str],
    timeout_sec: float,
    cwd: Path,
    log_path: Path,
) -> tuple[int, bool, float]:
    """Run subprocess in its own process group with a hard wall-clock timeout."""
    t0 = time.monotonic()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # Always SIGKILL the entire process group to clean up orphaned children.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            rc = -9
    return rc, timed_out, time.monotonic() - t0


def _load_ckpt_state_sha256(path: Path) -> str:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    return raw_state_dict_sha256(state)


def _rel_with_hash(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    try:
        rel = str(path.relative_to(ROOT))
    except ValueError:
        rel = str(path)
    return f"{rel}:{file_sha256(path)[:12]}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Immutable Splendor autoresearch runner.")
    parser.add_argument("--trial-id", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget-sec", type=float, default=120.0, help="Soft training budget passed to train.py")
    parser.add_argument("--timeout-grace-sec", type=float, default=30.0, help="Extra grace before hard kill")
    parser.add_argument("--eval-timeout-sec", type=float, default=300.0)
    parser.add_argument("--opponent", type=str, choices=["greedy", "random"], default="greedy")
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--dev-deals", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--results-tsv", type=Path, default=RESULTS_TSV)
    parser.add_argument("--baseline-eval", type=Path, default=None)
    parser.add_argument("--set-baseline", action="store_true", default=False)
    parser.add_argument("--overwrite", action="store_true", default=False, help="Wipe existing trial dir before running")
    parser.add_argument("--max-cap-rate", type=float, default=0.15)
    parser.add_argument("--min-wr-random", type=float, default=0.50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.trial_id) or args.trial_id in (".", ".."):
        raise ValueError(
            f"Invalid --trial-id {args.trial_id!r}: must match [A-Za-z0-9._-]+ and not be '.' or '..'."
        )
    trial_dir = args.runs_dir / args.trial_id
    if trial_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Trial dir already exists: {trial_dir}. Use a new --trial-id or pass --overwrite."
            )
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    diff_hash = compute_mutable_diff_hash()
    train_log = trial_dir / "train.log"
    eval_log = trial_dir / "eval_dev.log"
    eval_out = trial_dir / "eval_dev.json"
    init_ckpt = trial_dir / "init.pt"
    end_ckpt = trial_dir / "final.pt"
    stats_path = trial_dir / "train_stats.json"

    train_cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--seed",
        str(args.seed),
        "--budget-sec",
        str(args.budget_sec),
        "--out-dir",
        str(trial_dir),
        "--opponent",
        str(args.opponent),
    ]
    if args.max_updates is not None:
        train_cmd.extend(["--max-updates", str(args.max_updates)])

    hard_timeout = float(args.budget_sec) + float(args.timeout_grace_sec)
    rc, timed_out, wall_train_sec = run_with_hard_timeout(
        train_cmd, timeout_sec=hard_timeout, cwd=ROOT, log_path=train_log
    )

    row: dict[str, Any] = {
        "trial_id": args.trial_id,
        "git_diff_hash": diff_hash,
        "init_ckpt": _rel_with_hash(init_ckpt),
        "end_ckpt": _rel_with_hash(end_ckpt),
        "seed": args.seed,
        "updates": 0,
        "learner_decisions": 0,
        "completed_games": 0,
        "train_sec": f"{wall_train_sec:.2f}",
        "eval_sec": "0.00",
        "wr_random": "NA",
        "wr_greedy": "NA",
        "paired_delta_vs_base": "NA",
        "ci_95": "NA",
        "cap_rate": "NA",
        "status": "error",
    }

    if timed_out:
        row["status"] = "timeout"
        append_tsv_row(args.results_tsv, row)
        print(f"[RUNNER TIMEOUT] trial={args.trial_id} hard_timeout={hard_timeout:.1f}s log={train_log}")
        sys.exit(124)

    if rc != 0 or not stats_path.exists() or not end_ckpt.exists() or not init_ckpt.exists():
        row["status"] = "error"
        append_tsv_row(args.results_tsv, row)
        print(f"[RUNNER ERROR] trial={args.trial_id} train_rc={rc} log={train_log}")
        sys.exit(rc if rc != 0 else 1)

    train_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    row["updates"] = int(train_stats.get("updates", 0))
    row["learner_decisions"] = int(train_stats.get("learner_decisions", 0))
    row["completed_games"] = int(train_stats.get("completed_games", 0))
    # Keep external wall-clock train_sec measured by runner.py (never trust child-reported time).

    if row["updates"] <= 0:
        row["status"] = "error_zero_updates"
        append_tsv_row(args.results_tsv, row)
        print(f"[RUNNER ERROR] trial={args.trial_id} zero updates completed!")
        sys.exit(1)

    # Independently verify init.pt and final.pt state hashes (do not trust train_stats.json alone).
    init_state_sha = _load_ckpt_state_sha256(init_ckpt)
    end_state_sha = _load_ckpt_state_sha256(end_ckpt)
    if init_state_sha == end_state_sha:
        row["status"] = "error_no_weight_change"
        append_tsv_row(args.results_tsv, row)
        print(f"[RUNNER ERROR] trial={args.trial_id} weights unchanged after {row['updates']} updates!")
        sys.exit(1)

    eval_cmd = [
        sys.executable,
        str(ROOT / "eval.py"),
        "--ckpt",
        str(end_ckpt),
        "--split",
        "dev",
        "--num-deals",
        str(args.dev_deals),
        "--batch-size",
        str(args.eval_batch_size),
        "--out",
        str(eval_out),
    ]
    if args.baseline_eval is not None:
        eval_cmd.extend(["--baseline-eval", str(args.baseline_eval)])

    eval_rc, eval_timed_out, wall_eval_sec = run_with_hard_timeout(
        eval_cmd, timeout_sec=args.eval_timeout_sec, cwd=ROOT, log_path=eval_log
    )
    row["eval_sec"] = f"{wall_eval_sec:.2f}"

    if eval_timed_out or eval_rc != 0 or not eval_out.exists():
        row["status"] = "eval_timeout" if eval_timed_out else "eval_error"
        append_tsv_row(args.results_tsv, row)
        print(f"[RUNNER EVAL ERROR] trial={args.trial_id} eval_rc={eval_rc} log={eval_log}")
        sys.exit(1)

    eval_report = json.loads(eval_out.read_text(encoding="utf-8"))
    wr_random = float(eval_report["opponents"]["random"]["winrate"])
    wr_greedy = float(eval_report["opponents"]["greedy"]["winrate"])
    cap_rate = float(eval_report["opponents"]["greedy"]["cap_rate"])

    # Keep external wall-clock eval_sec measured by runner.py.
    row["wr_random"] = f"{wr_random:.4f}"
    row["wr_greedy"] = f"{wr_greedy:.4f}"
    row["cap_rate"] = f"{cap_rate:.4f}"

    if args.set_baseline:
        row["status"] = "baseline"
    elif "paired_vs_baseline" in eval_report and "greedy" in eval_report["paired_vs_baseline"]:
        p = eval_report["paired_vs_baseline"]["greedy"]
        delta = float(p["paired_delta"])
        lo = float(p["ci_95_low"])
        hi = float(p["ci_95_high"])
        row["paired_delta_vs_base"] = f"{delta:+.4f}"
        row["ci_95"] = f"[{lo:+.4f},{hi:+.4f}]"
        min_wr_rand = float(args.min_wr_random)
        if "random" in eval_report["paired_vs_baseline"]:
            base_wr_rand = float(eval_report["paired_vs_baseline"]["random"]["base_winrate"])
            min_wr_rand = max(min_wr_rand, base_wr_rand - 0.05)
        if lo > 0.0 and cap_rate <= args.max_cap_rate and wr_random >= min_wr_rand:
            row["status"] = "keep"
        else:
            row["status"] = "revert"
    else:
        row["status"] = "completed"

    append_tsv_row(args.results_tsv, row)
    print(
        f"[RUNNER {row['status'].upper()}] trial={args.trial_id} diff={diff_hash} "
        f"updates={row['updates']} games={row['completed_games']} "
        f"wr_rand={row['wr_random']} wr_greedy={row['wr_greedy']} "
        f"delta={row['paired_delta_vs_base']} ci95={row['ci_95']} cap={row['cap_rate']}"
    )


if __name__ == "__main__":
    main()
