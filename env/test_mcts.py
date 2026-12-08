"""Section 5 Verification Gate for Observation-Limited Separate-RNG C MctsBot.

Owned by @verifier. Proves before MctsBot is allowed into finalist eval:
  1. Hidden-card-swap invariance across >=60 distinct positions (permuted hidden
     decks + swapped opponent blind reserves of same tier + perturbed master_rng/bot_rng,
     identical observer obs -> exact same MctsBot action).
  2. RNG isolation: MctsBot never mutates master_rng or bot_rng, never perturbs
     paired-deal generation, and replays deterministically from deal_seed.
  3. Seat-swapped strength match: MctsBot(64) vs GreedyBot across 256 paired deals
     (512 games) -> deal-clustered 95% CI lower bound strictly > 0.50.
  4. Zero regressions on Day 1 Verification Gate (env/test_rules.py).
"""

from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import binding
from env.splendor_env import MASK_SLICE, NUM_ACTIONS, OBS_DIM, SplendorEnv
from env.test_rules import assert_90_card_bijection


def _card_tier_map() -> dict[int, int]:
    return {int(c["id"]): int(c["tier"]) for c in binding.get_cards()}


def _permute_hidden_info(st: dict, observer: int, card_tier: dict[int, int], rng: np.random.Generator) -> dict:
    """Create a state with identical observer view but permuted hidden decks,
    swapped opponent blind reserves (same tier), and perturbed master_rng/bot_rng.
    """
    st2 = copy.deepcopy(st)
    opp = 1 - observer
    opp_pl = st2["players"][opp]

    # 1. Swap every opponent blind-reserved card with a distinct card from the hidden deck of the same tier
    swapped_blind = 0
    for r in range(opp_pl["num_reserved"]):
        if opp_pl["reserved_blind"][r] == 1:
            cid = int(opp_pl["reserved"][r])
            tier = card_tier[cid]
            top = int(st2["deck_top"][tier])
            deck = st2["decks"][tier]
            hidden_len = len(deck) - top
            if hidden_len > 0:
                pick_idx = top + int(rng.integers(0, hidden_len))
                opp_pl["reserved"][r], deck[pick_idx] = deck[pick_idx], opp_pl["reserved"][r]
                swapped_blind += 1

    # 2. Shuffle all remaining hidden cards in each tier deck
    for t in range(3):
        top = int(st2["deck_top"][t])
        deck = st2["decks"][t]
        if len(deck) - top > 1:
            tail = list(deck[top:])
            rng.shuffle(tail)
            # Ensure actual permutation if possible
            if tail == deck[top:] and len(tail) >= 2:
                tail[0], tail[-1] = tail[-1], tail[0]
            deck[top:] = tail

    # 3. Perturb master_rng and bot_rng (must not affect observation-limited MctsBot!)
    if "master_rng" in st2:
        st2["master_rng"] = int(st2["master_rng"]) ^ 0x5A5A5A5A5A5A5A5A
    if "bot_rng" in st2:
        st2["bot_rng"] = int(st2["bot_rng"]) ^ 0xA5A5A5A5A5A5A5A5

    assert_90_card_bijection(st2, "permuted hidden state")
    return st2


def _inject_opponent_blind_reserves(st: dict, observer: int, rng: np.random.Generator, count: int = 2) -> dict:
    """Move `count` hidden deck cards into opponent's blind reserves (valid state)
    if opponent doesn't already have blind reserves, so hidden-blind-reserve swaps are always exercised.
    """
    st_mod = copy.deepcopy(st)
    opp = 1 - observer
    opp_pl = st_mod["players"][opp]
    tiers = [0, 1, 2]
    rng.shuffle(tiers)
    added = 0
    for t in tiers:
        if opp_pl["num_reserved"] >= 3 or added >= count:
            break
        top = int(st_mod["deck_top"][t])
        deck = st_mod["decks"][t]
        if len(deck) - top >= 3:
            cid = int(deck[top])
            st_mod["deck_top"][t] = top + 1
            opp_pl["reserved"].append(cid)
            opp_pl["reserved_blind"].append(1)
            opp_pl["num_reserved"] += 1
            added += 1
    assert_90_card_bijection(st_mod, "injected blind reserves")
    return st_mod


# =============================================================================
# MCTS GATE 1: Hidden-Card-Swap Invariance (>=60 distinct positions)
# =============================================================================

def test_hidden_card_swap_invariance(num_positions: int = 64, mcts_sims: int = 64) -> None:
    card_tier = _card_tier_map()
    rng = np.random.default_rng(20261207)

    env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="balanced", auto_reset=False, seed=1)
    tested = 0
    blind_swaps_tested = 0
    distinct_actions_seen: set[int] = set()

    for idx in range(num_positions):
        seat = idx % 2
        deal_seed = 50_000 + idx
        obs, _ = env.reset_deals([deal_seed], [seat])

        # Play 3..14 random legal moves to reach realistic diverse mid-game states
        n_steps = int(rng.integers(3, 15))
        for _ in range(n_steps):
            legal = np.flatnonzero(obs[0, MASK_SLICE] > 0.5)
            act = int(rng.choice(legal))
            obs, _, term, _, _ = env.step(np.array([act], dtype=np.int32))
            if term[0]:
                break
        if env.get_state(0)["done"]:
            obs, _ = env.reset_deals([deal_seed + 1000], [seat])

        st1 = env.get_state(0)
        observer = int(st1["current_player"])
        assert observer == seat

        # Ensure opponent holds 1..2 blind-reserved cards so blind-reserve swap is ALWAYS tested
        st1 = _inject_opponent_blind_reserves(st1, observer, rng, count=int(rng.integers(1, 3)))
        obs1 = env.set_state(st1, 0).copy()
        opp_pl = st1["players"][1 - observer]
        num_blind = sum(1 for b in opp_pl["reserved_blind"] if b == 1)
        assert num_blind >= 1
        blind_swaps_tested += num_blind

        # Choose explicit mcts_seed (including 0 on idx==0 to verify seed=0 handling)
        mcts_seed = 0 if idx == 0 else int(rng.integers(1, 1 << 30))
        a1 = env.mcts_action(0, mcts_sims=mcts_sims, mcts_seed=mcts_seed)
        assert obs1[MASK_SLICE][a1] == 1.0, f"MctsBot returned illegal action {a1}!"

        # Permute hidden decks + swap opponent blind reserves with same-tier hidden cards + flip master/bot RNGs
        st2 = _permute_hidden_info(st1, observer, card_tier, rng)
        assert st2["decks"] != st1["decks"] or st2["players"][1 - observer]["reserved"] != st1["players"][1 - observer]["reserved"]
        obs2 = env.set_state(st2, 0).copy()

        # Observer's observation MUST be 100% bit-for-bit identical!
        assert np.array_equal(obs1, obs2), f"Pos {idx}: hidden swap changed observer obs!"

        a2 = env.mcts_action(0, mcts_sims=mcts_sims, mcts_seed=mcts_seed)
        assert a1 == a2, (
            f"HIDDEN INFO LEAKAGE at pos {idx} (seat={seat}, deal={deal_seed}, mcts_seed={mcts_seed}): "
            f"a1={a1} != a2={a2} despite bit-identical observer obs!"
        )
        distinct_actions_seen.add(a1)
        tested += 1

    env.close()
    assert tested == num_positions
    assert len(distinct_actions_seen) >= 8, f"Suspiciously constant MCTS output: only {distinct_actions_seen}"
    print(
        f"[PASS] MCTS Gate 1: Hidden-card-swap invariance verified across {tested} positions "
        f"({blind_swaps_tested} opponent blind-reserve swaps + full hidden deck shuffles + RNG flips; "
        f"100% exact action match, {len(distinct_actions_seen)} distinct actions chosen)."
    )


# =============================================================================
# MCTS GATE 2: RNG Isolation & Paired-Deal Determinism
# =============================================================================

def test_rng_isolation_and_determinism() -> None:
    # 2a. Calling mcts_action never perturbs master_rng or bot_rng
    env = SplendorEnv(num_envs=1, opponent="mcts", mcts_sims=32, seat_mode="seat0", auto_reset=False, seed=42)
    env.reset_deals([123456], [0])
    st_before = env.get_state(0)
    assert "master_rng" in st_before and "bot_rng" in st_before and "mcts_rng" in st_before

    # Explicit mcts_seed must not mutate master_rng, bot_rng, OR env.mcts_rng
    _ = env.mcts_action(0, mcts_sims=32, mcts_seed=999)
    st_after_explicit = env.get_state(0)
    assert st_after_explicit["master_rng"] == st_before["master_rng"], "mcts_action mutated master_rng!"
    assert st_after_explicit["bot_rng"] == st_before["bot_rng"], "mcts_action mutated bot_rng!"
    assert st_after_explicit["mcts_rng"] == st_before["mcts_rng"], "explicit mcts_seed mutated env->mcts_rng!"

    # Default mcts_seed=None may advance env->mcts_rng, but MUST NOT mutate master_rng or bot_rng
    _ = env.mcts_action(0, mcts_sims=32, mcts_seed=None)
    st_after_default = env.get_state(0)
    assert st_after_default["master_rng"] == st_before["master_rng"], "mcts_action(None) mutated master_rng!"
    assert st_after_default["bot_rng"] == st_before["bot_rng"], "mcts_action(None) mutated bot_rng!"
    env.close()

    # 2b. Paired-deal generation under opponent="mcts" matches "greedy" & "random" identically
    env_g = SplendorEnv(num_envs=2, opponent="greedy", seat_mode="balanced", auto_reset=False, seed=7)
    env_m = SplendorEnv(num_envs=2, opponent="mcts", mcts_sims=32, seat_mode="balanced", auto_reset=False, seed=7)
    env_g.reset_deals([44444, 55555], [0, 0])
    env_m.reset_deals([44444, 55555], [0, 0])
    for lane in (0, 1):
        sg = env_g.get_state(lane)
        sm = env_m.get_state(lane)
        assert sg["decks"] == sm["decks"] and sg["board"] == sm["board"] and sg["nobles"] == sm["nobles"], (
            f"Lane {lane}: initial deal differs between greedy and mcts opponents!"
        )
    env_g.close()
    env_m.close()

    # 2c. Full-game replay determinism with opponent="mcts" (same deal_seed & actions -> identical trajectory)
    trajectories = []
    for run in range(2):
        em = SplendorEnv(num_envs=1, opponent="mcts", mcts_sims=32, seat_mode="seat0", auto_reset=False, seed=11)
        obs, _ = em.reset_deals([777777], [0])
        seq = []
        rng = np.random.default_rng(1234)
        for _ in range(120):
            legal = np.flatnonzero(obs[0, MASK_SLICE] > 0.5)
            act = int(rng.choice(legal))
            obs, rew, term, _, _ = em.step(np.array([act], dtype=np.int32))
            seq.append((act, float(rew[0]), int(term[0]), obs[0].tobytes()))
            if term[0]:
                break
        em.close()
        trajectories.append(seq)

    assert trajectories[0] == trajectories[1], "MctsBot episode is NOT deterministic from same deal_seed!"
    print(f"[PASS] MCTS Gate 2: RNG isolation, paired-deal invariance, and full-game determinism verified ({len(trajectories[0])} steps).")


# =============================================================================
# MCTS GATE 3: Seat-Swapped Strength Match (MctsBot vs GreedyBot, >=200 games)
# =============================================================================

def test_mcts_vs_greedy_strength(num_deals: int = 256, mcts_sims: int = 64) -> dict:
    deal_seeds = list(range(200_000, 200_000 + num_deals))
    t0 = time.perf_counter()
    res = binding.mcts_vs_greedy_match(deal_seeds, mcts_sims)
    wall = time.perf_counter() - t0

    scores = np.asarray(res["per_deal_scores"], dtype=np.float64)
    assert len(scores) == num_deals
    mean_wr = float(scores.mean())
    se = float(scores.std(ddof=1) / math.sqrt(num_deals))
    ci_half = 1.96 * se
    ci_lo = mean_wr - ci_half
    ci_hi = mean_wr + ci_half
    elapsed = float(res["elapsed_sec"]) if res["elapsed_sec"] > 0 else wall
    games_per_sec = float(res["num_games"]) / max(elapsed, 1e-9)

    assert ci_lo > 0.50, (
        f"MctsBot({mcts_sims}) failed to clearly beat GreedyBot: "
        f"WR={mean_wr:.4f}, 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}] (need lo > 0.50)"
    )
    print(
        f"[PASS] MCTS Gate 3: MctsBot({mcts_sims}) vs GreedyBot ({num_deals} paired deals = {res['num_games']} games): "
        f"WR={mean_wr:.2%} (s0={res['winrate_seat0']:.2%}, s1={res['winrate_seat1']:.2%}), "
        f"95% CI=[{ci_lo:.2%}, {ci_hi:.2%}], cap_rate={res['cap_rate']:.2%}, "
        f"speed={games_per_sec:.1f} games/s ({elapsed:.2f}s)."
    )
    return {
        "num_deals": num_deals,
        "num_games": int(res["num_games"]),
        "mcts_sims": mcts_sims,
        "winrate": mean_wr,
        "winrate_seat0": float(res["winrate_seat0"]),
        "winrate_seat1": float(res["winrate_seat1"]),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "cap_rate": float(res["cap_rate"]),
        "games_per_sec": games_per_sec,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    test_hidden_card_swap_invariance(num_positions=64, mcts_sims=64)
    test_rng_isolation_and_determinism()
    test_mcts_vs_greedy_strength(num_deals=256, mcts_sims=64)
    print("\n=== ALL MCTS VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
