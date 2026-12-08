"""Independent Verification Gate for Splendor PufferLib Ocean Environment.

Owned by @verifier. Covers Section 4 of splendor-puffer-autoresearch-plan.md:
  1. Official 90-card & 10-noble table verification + 90-card ID conservation on every step
  2. Gem conservation across 10,000 random rollouts
  3. All 7 golden-position unit fixtures (independent expected legal-action set + successor state)
  4. Scalar-vs-vector parity (2 lanes: lane 0 terminating + auto-resetting while lane 1 is in 1-action discard)
  5. PPO ratio == 1.0 +/- 1e-5 before any optimizer step through wrapper.py + PuffeRL
"""

from __future__ import annotations

import itertools
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.splendor_env import MASK_SLICE, NUM_ACTIONS, OBS_DIM, OBS_IS_PLAYER_2_IDX

# Color order: 0=White(Diamond), 1=Blue(Sapphire), 2=Green(Emerald), 3=Red(Ruby), 4=Black(Onyx), 5=Gold
# Each card tuple: (tier_0_based, bonus_color, points, (cost_W, cost_U, cost_G, cost_R, cost_B))
# Independently compiled & cross-verified against official Space Cowboys Splendor base deck.
OFFICIAL_90_CARDS: list[tuple[int, int, int, tuple[int, int, int, int, int]]] = [
    # Tier 0 (Level 1): 40 cards, 8 per color, 5 total points
    (0, 0, 0, (0, 0, 0, 2, 1)),
    (0, 0, 0, (0, 1, 1, 1, 1)),
    (0, 0, 0, (0, 1, 2, 1, 1)),
    (0, 0, 0, (0, 2, 0, 0, 2)),
    (0, 0, 0, (0, 2, 2, 0, 1)),
    (0, 0, 0, (0, 3, 0, 0, 0)),
    (0, 0, 0, (3, 1, 0, 0, 1)),
    (0, 0, 1, (0, 0, 4, 0, 0)),
    (0, 1, 0, (0, 0, 0, 0, 3)),
    (0, 1, 0, (0, 0, 2, 0, 2)),
    (0, 1, 0, (0, 1, 3, 1, 0)),
    (0, 1, 0, (1, 0, 0, 0, 2)),
    (0, 1, 0, (1, 0, 1, 1, 1)),
    (0, 1, 0, (1, 0, 1, 2, 1)),
    (0, 1, 0, (1, 0, 2, 2, 0)),
    (0, 1, 1, (0, 0, 0, 4, 0)),
    (0, 2, 0, (0, 0, 0, 3, 0)),
    (0, 2, 0, (0, 1, 0, 2, 2)),
    (0, 2, 0, (0, 2, 0, 2, 0)),
    (0, 2, 0, (1, 1, 0, 1, 1)),
    (0, 2, 0, (1, 1, 0, 1, 2)),
    (0, 2, 0, (1, 3, 1, 0, 0)),
    (0, 2, 0, (2, 1, 0, 0, 0)),
    (0, 2, 1, (0, 0, 0, 0, 4)),
    (0, 3, 0, (0, 2, 1, 0, 0)),
    (0, 3, 0, (1, 0, 0, 1, 3)),
    (0, 3, 0, (1, 1, 1, 0, 1)),
    (0, 3, 0, (2, 0, 0, 2, 0)),
    (0, 3, 0, (2, 0, 1, 0, 2)),
    (0, 3, 0, (2, 1, 1, 0, 1)),
    (0, 3, 0, (3, 0, 0, 0, 0)),
    (0, 3, 1, (4, 0, 0, 0, 0)),
    (0, 4, 0, (0, 0, 1, 3, 1)),
    (0, 4, 0, (0, 0, 2, 1, 0)),
    (0, 4, 0, (0, 0, 3, 0, 0)),
    (0, 4, 0, (1, 1, 1, 1, 0)),
    (0, 4, 0, (1, 2, 1, 1, 0)),
    (0, 4, 0, (2, 0, 2, 0, 0)),
    (0, 4, 0, (2, 2, 0, 1, 0)),
    (0, 4, 1, (0, 4, 0, 0, 0)),
    # Tier 1 (Level 2): 30 cards, 6 per color, 55 total points
    (1, 0, 1, (0, 0, 3, 2, 2)),
    (1, 0, 1, (2, 3, 0, 3, 0)),
    (1, 0, 2, (0, 0, 0, 5, 0)),
    (1, 0, 2, (0, 0, 0, 5, 3)),
    (1, 0, 2, (0, 0, 1, 4, 2)),
    (1, 0, 3, (6, 0, 0, 0, 0)),
    (1, 1, 1, (0, 2, 2, 3, 0)),
    (1, 1, 1, (0, 2, 3, 0, 3)),
    (1, 1, 2, (0, 5, 0, 0, 0)),
    (1, 1, 2, (2, 0, 0, 1, 4)),
    (1, 1, 2, (5, 3, 0, 0, 0)),
    (1, 1, 3, (0, 6, 0, 0, 0)),
    (1, 2, 1, (2, 3, 0, 0, 2)),
    (1, 2, 1, (3, 0, 2, 3, 0)),
    (1, 2, 2, (0, 0, 5, 0, 0)),
    (1, 2, 2, (0, 5, 3, 0, 0)),
    (1, 2, 2, (4, 2, 0, 0, 1)),
    (1, 2, 3, (0, 0, 6, 0, 0)),
    (1, 3, 1, (0, 3, 0, 2, 3)),
    (1, 3, 1, (2, 0, 0, 2, 3)),
    (1, 3, 2, (0, 0, 0, 0, 5)),
    (1, 3, 2, (1, 4, 2, 0, 0)),
    (1, 3, 2, (3, 0, 0, 0, 5)),
    (1, 3, 3, (0, 0, 0, 6, 0)),
    (1, 4, 1, (3, 0, 3, 0, 2)),
    (1, 4, 1, (3, 2, 2, 0, 0)),
    (1, 4, 2, (0, 0, 5, 3, 0)),
    (1, 4, 2, (0, 1, 4, 2, 0)),
    (1, 4, 2, (5, 0, 0, 0, 0)),
    (1, 4, 3, (0, 0, 0, 0, 6)),
    # Tier 2 (Level 3): 20 cards, 4 per color, 80 total points
    (2, 0, 3, (0, 3, 3, 5, 3)),
    (2, 0, 4, (0, 0, 0, 0, 7)),
    (2, 0, 4, (3, 0, 0, 3, 6)),
    (2, 0, 5, (3, 0, 0, 0, 7)),
    (2, 1, 3, (3, 0, 3, 3, 5)),
    (2, 1, 4, (6, 3, 0, 0, 3)),
    (2, 1, 4, (7, 0, 0, 0, 0)),
    (2, 1, 5, (7, 3, 0, 0, 0)),
    (2, 2, 3, (5, 3, 0, 3, 3)),
    (2, 2, 4, (0, 7, 0, 0, 0)),
    (2, 2, 4, (3, 6, 3, 0, 0)),
    (2, 2, 5, (0, 7, 3, 0, 0)),
    (2, 3, 3, (3, 5, 3, 0, 3)),
    (2, 3, 4, (0, 0, 7, 0, 0)),
    (2, 3, 4, (0, 3, 6, 3, 0)),
    (2, 3, 5, (0, 0, 7, 3, 0)),
    (2, 4, 3, (3, 3, 5, 3, 0)),
    (2, 4, 4, (0, 0, 0, 7, 0)),
    (2, 4, 4, (0, 0, 3, 6, 3)),
    (2, 4, 5, (0, 0, 0, 7, 3)),
]

# 10 official nobles: (points, (req_W, req_U, req_G, req_R, req_B))
OFFICIAL_10_NOBLES: list[tuple[int, tuple[int, int, int, int, int]]] = [
    (3, (4, 4, 0, 0, 0)),
    (3, (0, 4, 4, 0, 0)),
    (3, (0, 0, 4, 4, 0)),
    (3, (0, 0, 0, 4, 4)),
    (3, (4, 0, 0, 0, 4)),
    (3, (3, 3, 3, 0, 0)),
    (3, (0, 3, 3, 3, 0)),
    (3, (0, 0, 3, 3, 3)),
    (3, (3, 0, 0, 3, 3)),
    (3, (3, 3, 0, 0, 3)),
]

TAKE3_COMBOS = list(itertools.combinations(range(5), 3))  # actions 0..9
TAKE2_COMBOS = list(itertools.combinations(range(5), 2))  # actions 10..19


def _legal_set(mask) -> set[int]:
    return {i for i, v in enumerate(mask) if v > 0.5}


def _find_card_id(cards: list[dict], *, tier: int | None = None, color: int | None = None, points: int | None = None, cost: tuple[int, ...] | None = None) -> int:
    for c in cards:
        if tier is not None and c["tier"] != tier:
            continue
        if color is not None and c["color"] != color:
            continue
        if points is not None and c["points"] != points:
            continue
        if cost is not None and tuple(c["cost"]) != cost:
            continue
        return int(c["id"])
    raise LookupError(f"No matching card for tier={tier}, color={color}, points={points}, cost={cost}")


def _make_clean_state(
    env,
    *,
    bank: list[int],
    p0_gems: list[int] | None = None,
    p1_gems: list[int] | None = None,
    p0_bonuses: list[int] | None = None,
    p1_bonuses: list[int] | None = None,
    p0_points: int = 0,
    p1_points: int = 0,
    p0_purchased: list[int] | None = None,
    p1_purchased: list[int] | None = None,
    p0_reserved: list[int] | None = None,
    p1_reserved: list[int] | None = None,
    board: list[list[int]] | None = None,
    deck_top: list[int] | None = None,
    nobles: list[int] | None = None,
    current_player: int = 0,
    learner_seat: int = 0,
    phase: int = 0,
    half_turns: int = 0,
    final_round: int = 0,
) -> dict:
    """Build a valid, card-conserving state_dict starting from a fresh env state."""
    st = env.get_state(0)
    st["bank"] = list(bank)
    st["nobles"] = list(nobles) if nobles is not None else [0, 1, 2]
    st["current_player"] = current_player
    st["learner_seat"] = learner_seat
    st["phase"] = phase
    st["half_turns"] = half_turns
    st["final_round"] = final_round
    st["done"] = 0
    st["learner_steps"] = 0

    for idx, (gems, bonuses, pts, pur, res) in enumerate([
        (p0_gems, p0_bonuses, p0_points, p0_purchased, p0_reserved),
        (p1_gems, p1_bonuses, p1_points, p1_purchased, p1_reserved),
    ]):
        pl = st["players"][idx]
        pl["gems"] = list(gems) if gems is not None else [0, 0, 0, 0, 0, 0]
        pl["bonuses"] = list(bonuses) if bonuses is not None else [0, 0, 0, 0, 0]
        pl["points"] = int(pts)
        pl["purchased"] = list(pur) if pur is not None else []
        pl["num_purchased"] = len(pl["purchased"])
        pl["reserved"] = list(res) if res is not None else []
        pl["num_reserved"] = len(pl["reserved"])
        pl["reserved_blind"] = [0] * pl["num_reserved"]
        pl["nobles_claimed"] = []

    if board is not None:
        st["board"] = [list(row) for row in board]
    if deck_top is not None:
        st["deck_top"] = list(deck_top)

    return st


# =============================================================================
# GATE 1: Official 90-Card & 10-Noble Verification + 90-Card ID Conservation
# =============================================================================

def test_official_cards_and_nobles() -> None:
    from env import binding

    c_cards = binding.get_cards()
    c_nobles = binding.get_nobles()

    assert len(c_cards) == 90, f"Expected 90 cards, got {len(c_cards)}"
    assert [c["id"] for c in c_cards] == list(range(90)), "Card IDs must be 0..89 in order"

    c_card_tuples = sorted(
        (int(c["tier"]), int(c["color"]), int(c["points"]), tuple(int(x) for x in c["cost"]))
        for c in c_cards
    )
    ref_sorted = sorted(OFFICIAL_90_CARDS)
    assert c_card_tuples == ref_sorted, (
        f"90-card table mismatch!\n"
        f"In C not official: {set(c_card_tuples) - set(ref_sorted)}\n"
        f"In official not C: {set(ref_sorted) - set(c_card_tuples)}"
    )

    # Tier / color / points / cost checksums
    assert Counter(c["tier"] for c in c_cards) == {0: 40, 1: 30, 2: 20}
    assert sum(c["points"] for c in c_cards if c["tier"] == 0) == 5
    assert sum(c["points"] for c in c_cards if c["tier"] == 1) == 55
    assert sum(c["points"] for c in c_cards if c["tier"] == 2) == 80
    assert [sum(c["cost"][i] for c in c_cards) for i in range(5)] == [117] * 5

    # Nobles
    assert len(c_nobles) == 10, f"Expected 10 nobles, got {len(c_nobles)}"
    assert [n["id"] for n in c_nobles] == list(range(10)), "Noble IDs must be 0..9 in order"
    c_noble_tuples = sorted((int(n["points"]), tuple(int(x) for x in n["req"])) for n in c_nobles)
    assert c_noble_tuples == sorted(OFFICIAL_10_NOBLES), (
        f"10-noble table mismatch!\n"
        f"In C not official: {set(c_noble_tuples) - set(OFFICIAL_10_NOBLES)}\n"
        f"In official not C: {set(OFFICIAL_10_NOBLES) - set(c_noble_tuples)}"
    )
    print("[PASS] Gate 1a: Official 90-card & 10-noble tables exact match + checksums verified.")


def assert_90_card_bijection(st: dict, context: str = "") -> None:
    """Assert all 90 unique card IDs (0..89) are conserved with zero duplicates or losses."""
    seen: list[int] = []
    # Remaining in decks
    for t in range(3):
        top = int(st["deck_top"][t])
        deck = st["decks"][t]
        assert 0 <= top <= len(deck), f"{context}: deck_top[{t}]={top} out of range"
        seen.extend(int(cid) for cid in deck[top:])
    # Face-up board
    for t in range(3):
        for cid in st["board"][t]:
            if cid != -1:
                seen.append(int(cid))
    # Players' reserved + purchased
    for p in range(2):
        pl = st["players"][p]
        assert len(pl["reserved"]) == pl["num_reserved"]
        assert len(pl["purchased"]) == pl["num_purchased"]
        seen.extend(int(cid) for cid in pl["reserved"])
        seen.extend(int(cid) for cid in pl["purchased"])

    assert len(seen) == 90, f"{context}: expected 90 cards total, found {len(seen)}"
    assert len(set(seen)) == 90, f"{context}: duplicate card IDs found! counts={Counter(seen).most_common(5)}"
    assert set(seen) == set(range(90)), f"{context}: card ID set != 0..89"


def test_card_id_conservation() -> None:
    from env.splendor_env import SplendorEnv

    rng = np.random.default_rng(2026)
    total_steps = 0
    for opp in ("random", "greedy"):
        env = SplendorEnv(num_envs=1, opponent=opp, seat_mode="balanced", auto_reset=False, seed=7)
        for ep in range(50):
            seat = ep % 2
            obs, _ = env.reset_deals([1000 + ep], [seat])
            st = env.get_state(0)
            assert_90_card_bijection(st, f"opp={opp} ep={ep} init")
            while True:
                mask = obs[0, MASK_SLICE]
                legal = np.flatnonzero(mask > 0.5)
                assert legal.size >= 1
                act = int(rng.choice(legal))
                obs, rewards, terminals, truncations, _ = env.step(np.array([act], dtype=np.int32))
                total_steps += 1
                st = env.get_state(0)
                assert_90_card_bijection(st, f"opp={opp} ep={ep} step={total_steps}")
                if terminals[0]:
                    break
        env.close()
    print(f"[PASS] Gate 1b: 90-card ID conservation verified on every step ({total_steps:,} steps across 100 full games).")


# =============================================================================
# GATE 2: Gem Conservation Over 10,000 Random Rollouts
# =============================================================================

def assert_state_gem_invariants(st: dict, context: str = "") -> None:
    bank = st["bank"]
    p0 = st["players"][0]["gems"]
    p1 = st["players"][1]["gems"]
    for c in range(5):
        assert bank[c] >= 0 and p0[c] >= 0 and p1[c] >= 0, f"{context}: negative gem color {c}"
        assert bank[c] + p0[c] + p1[c] == 4, (
            f"{context}: color {c} sum={bank[c]+p0[c]+p1[c]} != 4 "
            f"(bank={bank[c]}, p0={p0[c]}, p1={p1[c]})"
        )
    assert bank[5] >= 0 and p0[5] >= 0 and p1[5] >= 0, f"{context}: negative gold"
    assert bank[5] + p0[5] + p1[5] == 5, (
        f"{context}: gold sum={bank[5]+p0[5]+p1[5]} != 5 "
        f"(bank={bank[5]}, p0={p0[5]}, p1={p1[5]})"
    )
    if st["phase"] != 1:
        assert sum(p0) <= 10, f"{context}: p0 gems={sum(p0)} > 10 in non-discard phase {st['phase']}"
        assert sum(p1) <= 10, f"{context}: p1 gems={sum(p1)} > 10 in non-discard phase {st['phase']}"
    else:
        cp = st["current_player"]
        assert sum(st["players"][cp]["gems"]) > 10, f"{context}: discard phase with <=10 gems"


def test_gem_conservation_10k_rollouts() -> None:
    from env.splendor_env import SplendorEnv

    target_games = 10_000
    num_envs = 64
    scale = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 5.0], dtype=np.float32)
    expected_totals = np.array([4, 4, 4, 4, 4, 5], dtype=np.int32)

    rng = np.random.default_rng(314159)
    total_games = 0
    total_steps = 0

    for opp, games_quota in (("random", 5000), ("greedy", 5000)):
        env = SplendorEnv(num_envs=num_envs, opponent=opp, seat_mode="balanced", log_interval=100_000, seed=42)
        obs, _ = env.reset(seed=42 if opp == "random" else 99)
        games_done = 0
        step_idx = 0

        while games_done < games_quota:
            # Verify gem conservation on EVERY lane on EVERY step directly from obs
            bank = np.rint(obs[:, 0:6] * scale).astype(np.int32)
            self_g = np.rint(obs[:, 168:174] * scale).astype(np.int32)
            opp_g = np.rint(obs[:, 217:223] * scale).astype(np.int32)
            is_discard = obs[:, 249] > 0.5

            assert np.all(bank >= 0) and np.all(self_g >= 0) and np.all(opp_g >= 0), "Negative gems in obs"
            totals = bank + self_g + opp_g
            assert np.all(totals == expected_totals), (
                f"Gem conservation violated (opp={opp}, step={step_idx}): {totals[np.any(totals != expected_totals, axis=1)][:3]}"
            )
            non_disc = ~is_discard
            if np.any(non_disc):
                assert np.all(self_g[non_disc].sum(axis=1) <= 10), "self gems > 10 in non-discard turn"
                assert np.all(opp_g[non_disc].sum(axis=1) <= 10), "opp gems > 10 in non-discard turn"
            if np.any(is_discard):
                assert np.all(self_g[is_discard].sum(axis=1) > 10), "self gems <= 10 during discard phase"

            # Periodically cross-check raw C get_state() on lane 0 & 1
            if step_idx % 20 == 0:
                assert_state_gem_invariants(env.get_state(0), f"opp={opp} step={step_idx} lane=0")
                assert_state_gem_invariants(env.get_state(1), f"opp={opp} step={step_idx} lane=1")

            mask = obs[:, MASK_SLICE]
            assert np.all(mask.sum(axis=1) >= 1.0), "Zero legal actions encountered!"
            scores = rng.random(mask.shape, dtype=np.float32) * mask - (1.0 - mask) * 1e9
            actions = scores.argmax(axis=-1).astype(np.int32)
            obs, rewards, terminals, truncations, _ = env.step(actions)
            step_idx += 1
            total_steps += num_envs
            games_done += int(np.sum(terminals))

        total_games += games_done
        env.close()

    assert total_games >= target_games
    print(f"[PASS] Gate 2: Gem conservation & <=10-gem invariant verified across {total_games:,} rollouts ({total_steps:,} steps).")


# =============================================================================
# GATE 3: All 7 Golden-Position Unit Fixtures
# =============================================================================

def test_fixture_1_take1_when_2_colors_remain() -> None:
    """Take-1 is legal when <=2 colors remain in bank, and ILLEGAL when >=3 colors remain."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    # Pick expensive tier-2 cards so nothing on board is affordable with 0 gems
    t2_ids = [c["id"] for c in cards if c["tier"] == 2][:12]

    env = SplendorEnv(num_envs=1, opponent="random", seat_mode="seat0", auto_reset=False, seed=1)
    env.reset(seed=1)

    # Sub-case A: 2 colors remain in bank: bank = [3, 2, 0, 0, 0, 0]
    # Player has 3 reserves already so reserve actions 45..59 are blocked -> clean exact legal set!
    st = _make_clean_state(
        env,
        bank=[3, 2, 0, 0, 0, 0],
        p0_gems=[0, 0, 2, 2, 2, 2],  # sum = 8
        p1_gems=[1, 2, 2, 2, 2, 3],
        p0_reserved=t2_ids[0:3],
        board=[t2_ids[3:7], t2_ids[7:11], [t2_ids[11], -1, -1, -1]],
        deck_top=[40, 30, 20],
        current_player=0,
        learner_seat=0,
    )
    obs = env.set_state(st, 0)
    legal = _legal_set(obs[MASK_SLICE])
    # Expected: take-2-distinct (0,1) = action 10, take-1 color 0 = action 20, take-1 color 1 = action 21
    expected_legal = {10, 20, 21}
    assert legal == expected_legal, f"Fixture 1A legal mismatch: got {sorted(legal)}, expected {sorted(expected_legal)}"

    # Execute take-1 color 0 (action 20): p0_gems[0] becomes 1, bank[0] becomes 2 (before opp acts).
    # Make opponent forced to pass by giving opponent 3 reserves, unaffordable board, and bank=[2,0,0,0,0,0]?
    # Better: verify take-1 successor directly by putting p0 at 10 gems so taking 1 triggers discard (keeps learner turn!)
    st2 = _make_clean_state(
        env,
        bank=[2, 2, 0, 0, 0, 0],
        p0_gems=[1, 1, 2, 2, 2, 2],  # sum = 10
        p1_gems=[1, 1, 2, 2, 2, 3],
        p0_reserved=t2_ids[0:3],
        board=[t2_ids[3:7], t2_ids[7:11], [t2_ids[11], -1, -1, -1]],
        deck_top=[40, 30, 20],
        current_player=0,
        learner_seat=0,
    )
    obs = env.set_state(st2, 0)
    assert _legal_set(obs[MASK_SLICE]) == {10, 20, 21}
    obs, rew, term, _, _ = env.step(np.array([20], dtype=np.int32))
    st_after = env.get_state(0)
    assert st_after["phase"] == 1 and st_after["current_player"] == 0
    assert st_after["bank"] == [1, 2, 0, 0, 0, 0], f"Unexpected bank after take-1: {st_after['bank']}"
    assert st_after["players"][0]["gems"] == [2, 1, 2, 2, 2, 2], f"Unexpected p0 gems: {st_after['players'][0]['gems']}"

    # Sub-case B: 3 colors remain in bank -> take-1 (20..24) and take-2-distinct (10..19) MUST be illegal!
    st3 = _make_clean_state(
        env,
        bank=[2, 2, 2, 0, 0, 0],
        p0_gems=[1, 1, 1, 2, 2, 2],
        p1_gems=[1, 1, 1, 2, 2, 3],
        p0_reserved=t2_ids[0:3],
        board=[t2_ids[3:7], t2_ids[7:11], [t2_ids[11], -1, -1, -1]],
        deck_top=[40, 30, 20],
        current_player=0,
        learner_seat=0,
    )
    obs3 = env.set_state(st3, 0)
    legal3 = _legal_set(obs3[MASK_SLICE])
    assert legal3 == {0}, f"Fixture 1B (3 colors in bank): expected only action 0 (take W,U,G), got {sorted(legal3)}"
    env.close()
    print("[PASS] Gate 3.1: Fixture 1 (Take-1 when 2 colors remain, illegal when 3 remain).")


def test_fixture_2_zero_gold_reserve_and_3_reserve_cap() -> None:
    """Zero-gold reservation is legal & yields 0 gold; 3-reserve cap blocks all actions 45..59."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    # Pick Tier-2 3-pt cards costing 14 total gems (5,3,3,3) so neither player with <=10 gems can afford them
    t2_14 = [c["id"] for c in cards if c["tier"] == 2 and sum(c["cost"]) == 14]
    t2_rest = [c["id"] for c in cards if c["tier"] == 2 and c["id"] not in t2_14]
    t2_ids = t2_14 + t2_rest

    env = SplendorEnv(num_envs=1, opponent="random", seat_mode="seat0", auto_reset=False, seed=2)
    env.reset(seed=2)

    # Bank has 0 gold, 0 colored gems -> ONLY reserve actions 45..59 are legal when num_reserved < 3
    # Neither player can afford any 14-cost card with <=10 gems and 0 bonuses.
    board = [[t2_ids[0], -1, -1, -1], [t2_ids[1], -1, -1, -1], [-1, -1, -1, -1]]
    st = _make_clean_state(
        env,
        bank=[0, 0, 0, 0, 0, 0],
        p0_gems=[2, 2, 2, 2, 2, 0],  # 10 gems, 0 gold
        p1_gems=[1, 1, 1, 1, 1, 5],  # 10 gems, holds all 5 gold, cannot afford 14-cost card
        p0_reserved=[t2_ids[2], t2_ids[3]],  # 2 reserves (can reserve 1 more)
        p1_reserved=[t2_ids[4], t2_ids[5], t2_ids[6]],  # p1 capped at 3 reserves -> must PASS
        board=board,
        deck_top=[40, 29, 20],  # only tier 1 deck has 1 card left
        current_player=0,
        learner_seat=0,
    )
    obs = env.set_state(st, 0)
    legal = _legal_set(obs[MASK_SLICE])
    # Expected legal: reserve board(0,0)=45, reserve board(1,0)=49, blind-reserve tier1=58
    assert legal == {45, 49, 58}, f"Fixture 2A legal mismatch: got {sorted(legal)}, expected [45, 49, 58]"

    # Reserve board(0,0) (action 45) with 0 gold in bank
    obs, rew, term, _, _ = env.step(np.array([45], dtype=np.int32))
    st_after = env.get_state(0)
    assert st_after["bank"][5] == 0
    assert st_after["players"][0]["gems"][5] == 0, "Should receive 0 gold when bank[gold]==0"
    assert st_after["players"][0]["num_reserved"] == 3
    assert t2_ids[0] in st_after["players"][0]["reserved"]
    assert st_after["board"][0][0] == -1, "Tier 0 deck exhausted so slot (0,0) must stay empty (-1)"

    # Now p0 has 3 reserves, bank is empty, board card t2_ids[1] is unaffordable -> ONLY PASS (66) is legal!
    legal_after = _legal_set(obs[0, MASK_SLICE])
    assert all(a not in legal_after for a in range(45, 60)), f"Reserve actions must be illegal at 3-reserve cap: {sorted(legal_after)}"
    assert legal_after == {66}, f"Fixture 2B expected only PASS (66), got {sorted(legal_after)}"
    env.close()
    print("[PASS] Gate 3.2: Fixture 2 (Zero-gold reservation & 3-reserve cap).")


def test_fixture_3_exhausted_tier_refill() -> None:
    """Buying/reserving from a tier with exhausted deck leaves slot empty (-1) and disables its actions."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    # Cheap tier-0 card: White bonus, 0 pts, cost (0,3,0,0,0)
    cheap_id = _find_card_id(cards, tier=0, color=0, points=0, cost=(0, 3, 0, 0, 0))
    t2_ids = [c["id"] for c in cards if c["tier"] == 2 and sum(c["cost"]) == 14][:4]

    env = SplendorEnv(num_envs=1, opponent="random", seat_mode="seat0", auto_reset=False, seed=3)
    env.reset(seed=3)

    st = _make_clean_state(
        env,
        bank=[0, 0, 0, 0, 0, 0],
        p0_gems=[0, 3, 0, 0, 0, 0],
        p1_gems=[2, 1, 2, 2, 2, 1],  # 10 gems, 3 reserves, cannot afford 14-cost cards
        p1_reserved=t2_ids[0:3],
        board=[[cheap_id, -1, -1, -1], [t2_ids[3], -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],  # ALL decks exhausted
        current_player=0,
        learner_seat=0,
    )
    obs = env.set_state(st, 0)
    legal = _legal_set(obs[MASK_SLICE])
    # Buy (0,0)=30, reserve (0,0)=45, reserve (1,0)=49. No blind reserves (57..59) because decks exhausted!
    assert legal == {30, 45, 49}, f"Fixture 3A legal mismatch: {sorted(legal)}"

    obs, rew, term, _, _ = env.step(np.array([30], dtype=np.int32))
    st_after = env.get_state(0)
    assert st_after["board"][0][0] == -1, "Exhausted tier 0 must leave slot (0,0) empty (-1)"
    assert st_after["deck_top"][0] == 40, "deck_top[0] must remain 40"
    assert cheap_id in st_after["players"][0]["purchased"]
    assert st_after["players"][0]["bonuses"][0] == 1
    assert st_after["players"][0]["gems"][1] == 0
    assert st_after["bank"][1] + st_after["players"][1]["gems"][1] == 4  # paid 3 blue back to bank (opp may take & discard)
    legal_after = _legal_set(obs[0, MASK_SLICE])
    assert 30 not in legal_after and 45 not in legal_after and 57 not in legal_after
    env.close()
    print("[PASS] Gate 3.3: Fixture 3 (Exhausted-tier refill & disabled empty-slot/blind-reserve actions).")


def test_fixture_4_discard_substep_retains_learner_turn() -> None:
    """Taking gems above 10 enters DISCARD sub-step, retains learner turn until back to 10, then opp acts."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    t2_ids = [c["id"] for c in cards if c["tier"] == 2][:6]

    env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="seat0", auto_reset=False, seed=4)
    env.reset(seed=4)

    # p0 has 9 gems ([0,0,3,3,3,0]), bank has [4,4,1,1,1,0], p1 has 5 gold + 3 reserves
    st = _make_clean_state(
        env,
        bank=[4, 4, 1, 1, 1, 0],
        p0_gems=[0, 0, 3, 3, 3, 0],  # 9 gems
        p1_gems=[0, 0, 0, 0, 0, 5],  # 5 gold
        p0_reserved=t2_ids[0:3],
        p1_reserved=t2_ids[3:6],
        board=[[-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        current_player=0,
        learner_seat=0,
        half_turns=10,
    )
    obs = env.set_state(st, 0)
    # Action 0 = take (0,1,2) -> p0 gets W,U,G -> 12 gems -> DISCARD phase!
    assert obs[MASK_SLICE][0] == 1.0
    obs, rew, term, _, _ = env.step(np.array([0], dtype=np.int32))
    st1 = env.get_state(0)
    assert st1["phase"] == 1, "Must enter DISCARD phase (1)"
    assert st1["current_player"] == 0, "Learner must retain turn during DISCARD"
    assert st1["half_turns"] == 10, "half_turns must not advance until discard finishes"
    assert st1["players"][0]["gems"] == [1, 1, 4, 3, 3, 0]
    assert st1["players"][1]["gems"] == [0, 0, 0, 0, 0, 5], "Opponent must NOT have acted yet!"
    assert obs[0, 249] == 1.0, "obs[249] (is_discard_phase) must be 1.0"
    # Legal actions: ONLY discard colors 0..4 (p0 holds 0 gold, so 65 is illegal)
    assert _legal_set(obs[0, MASK_SLICE]) == {60, 61, 62, 63, 64}, f"Expected discard 60..64, got {sorted(_legal_set(obs[0, MASK_SLICE]))}"

    # Discard 1 White (action 60) -> 11 gems -> STILL in DISCARD, learner retains turn, 60 now illegal!
    obs, rew, term, _, _ = env.step(np.array([60], dtype=np.int32))
    st2 = env.get_state(0)
    assert st2["phase"] == 1 and st2["current_player"] == 0
    assert st2["players"][0]["gems"] == [0, 1, 4, 3, 3, 0]
    assert st2["players"][1]["gems"] == [0, 0, 0, 0, 0, 5], "Opponent must STILL not have acted!"
    assert _legal_set(obs[0, MASK_SLICE]) == {61, 62, 63, 64}

    # Discard 1 Blue (action 61) -> 10 gems -> DISCARD ends, opponent plays synchronously, control returns to learner!
    obs, rew, term, _, _ = env.step(np.array([61], dtype=np.int32))
    st3 = env.get_state(0)
    assert st3["phase"] == 0 and st3["current_player"] == 0
    assert sum(st3["players"][0]["gems"]) == 10
    assert st3["half_turns"] == 12, f"Expected half_turns=12 (learner + opp), got {st3['half_turns']}"
    assert sum(st3["players"][1]["gems"]) > 5, "Opponent should have acted after learner finished discarding"
    assert obs[0, 249] == 0.0
    env.close()
    print("[PASS] Gate 3.4: Fixture 4 (Discard sub-step back to 10 retaining learner turn).")


def test_fixture_5_noble_pushes_across_15() -> None:
    """Single eligible noble auto-claims (skipping PICK_NOBLE) and pushes player across 15 points."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    white_0pt = _find_card_id(cards, tier=0, color=0, points=0, cost=(0, 3, 0, 0, 0))

    env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="seat1", auto_reset=False, seed=5)
    env.reset(seed=5)

    # Seat 1 has 12 pts, bonuses [3, 4, 0, 0, 0] -> buying 0-pt White card makes bonuses [4, 4, 0, 0, 0],
    # which satisfies ONLY noble 0 (4W,4U) on board [0, 2, 3] -> auto-claims noble 0 without entering PICK_NOBLE!
    st = _make_clean_state(
        env,
        bank=[4, 1, 4, 4, 4, 5],
        p0_gems=[0, 0, 0, 0, 0, 0],
        p1_gems=[0, 3, 0, 0, 0, 0],
        p0_points=10,
        p1_points=12,
        p1_bonuses=[3, 4, 0, 0, 0],
        board=[[white_0pt, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[0, 2, 3],
        current_player=1,
        learner_seat=1,
        half_turns=21,
    )
    obs = env.set_state(st, 0)
    assert obs[MASK_SLICE][30] == 1.0
    obs, rew, term, _, _ = env.step(np.array([30], dtype=np.int32))
    st_after = env.get_state(0)
    assert term[0] == 1, "Seat 1 reaching 15 via single eligible noble must auto-claim and terminate immediately!"
    assert rew[0] == 1.0, f"Expected reward +1.0, got {rew[0]}"
    assert st_after["players"][1]["points"] == 15, f"Expected 15 pts (12 + 0 + 3 noble), got {st_after['players'][1]['points']}"
    assert st_after["players"][1]["nobles_claimed"] == [0]
    assert st_after["nobles"][0] == -1 and st_after["nobles"][1] == 2
    env.close()
    print("[PASS] Gate 3.5: Fixture 5 (Single eligible noble auto-claims and pushes player across 15).")


def test_fixture_6_final_seat_cases() -> None:
    """Both final-seat cases: P1 triggers >=15 -> P2 replies and wins / loses / ties (with card-count tiebreak)."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    # Tier-2 5-pt White card: cost (3,0,0,0,7) -> free if player has bonuses (3,0,0,0,7)
    card_5pt = _find_card_id(cards, tier=2, color=0, points=5, cost=(3, 0, 0, 0, 7))
    # Tier-2 3-pt White card: cost (0,3,3,5,3)
    card_3pt = _find_card_id(cards, tier=2, color=0, points=3, cost=(0, 3, 3, 5, 3))
    # Tier-0 0-pt card: cost (0,3,0,0,0)
    card_0pt = _find_card_id(cards, tier=0, color=0, points=0, cost=(0, 3, 0, 0, 0))

    # --- Case 6A: Learner is Seat 0 (P1). P1 buys card_3pt to reach 15 -> P2 (GreedyBot) replies ---
    env0 = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="seat0", auto_reset=False, seed=6)
    env0.reset(seed=6)

    # 6A-i: P1 reaches 15, P2 buys card_5pt to reach 16 -> P1 LOSES (-1.0)
    st = _make_clean_state(
        env0,
        bank=[4, 4, 4, 4, 4, 5],
        p0_bonuses=[0, 3, 3, 5, 3],
        p0_points=12,
        p0_purchased=[0, 1, 2, 3],
        p1_bonuses=[3, 0, 0, 0, 7],
        p1_points=11,
        p1_purchased=[4, 5, 6, 7],
        board=[[card_3pt, card_5pt, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=0,
        learner_seat=0,
        half_turns=20,
    )
    env0.set_state(st, 0)
    _, rew, term, _, _ = env0.step(np.array([30], dtype=np.int32))  # P1 buys card_3pt -> 15 pts
    info = env0.get_last_episode_info(0)
    assert term[0] == 1 and rew[0] == -1.0, f"6A-i: P2 replied to 16 pts, expected -1.0, got rew={rew[0]} info={info}"
    assert info["points_self"] == 15 and info["points_opp"] == 16

    # 6A-ii: P1 reaches 15, P2 cannot reach 15 -> P1 WINS (+1.0)
    st["players"][1]["points"] = 8  # even buying card_5pt only reaches 13
    env0.set_state(st, 0)
    _, rew, term, _, _ = env0.step(np.array([30], dtype=np.int32))
    info = env0.get_last_episode_info(0)
    assert term[0] == 1 and rew[0] == 1.0, f"6A-ii: P2 only reached 13, expected +1.0, got rew={rew[0]} info={info}"

    # 6A-iii: Tie at 15 pts, P1 has FEWER cards (5 vs 6) -> P1 WINS (+1.0)
    st["players"][1]["points"] = 10  # P2 buys card_5pt -> 15 pts
    st["players"][0]["purchased"] = [0, 1, 2, 3]       # after buying: 5 cards
    st["players"][0]["num_purchased"] = 4
    st["players"][1]["purchased"] = [4, 5, 6, 7, 8]    # after buying: 6 cards
    st["players"][1]["num_purchased"] = 5
    env0.set_state(st, 0)
    _, rew, term, _, _ = env0.step(np.array([30], dtype=np.int32))
    info = env0.get_last_episode_info(0)
    assert term[0] == 1 and rew[0] == 1.0, f"6A-iii: 15-15 tie, P1 fewer cards (5<6), expected +1.0, got {rew[0]} info={info}"

    # 6A-iv: Tie at 15 pts, EQUAL cards (5 vs 5) -> DRAW (0.0)
    st["players"][1]["purchased"] = [4, 5, 6, 7]       # after buying: 5 cards
    st["players"][1]["num_purchased"] = 4
    env0.set_state(st, 0)
    _, rew, term, _, _ = env0.step(np.array([30], dtype=np.int32))
    info = env0.get_last_episode_info(0)
    assert term[0] == 1 and rew[0] == 0.0, f"6A-iv: 15-15 tie, equal cards (5==5), expected 0.0, got {rew[0]} info={info}"
    env0.close()

    # --- Case 6B: Learner is Seat 1 (P2), final_round==1 (P1 already triggered 15) ---
    env1 = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="seat1", auto_reset=False, seed=6)
    env1.reset(seed=6)

    st1 = _make_clean_state(
        env1,
        bank=[4, 4, 4, 4, 4, 5],
        p0_points=15,
        p0_purchased=[0, 1, 2, 3, 4],  # 5 cards
        p1_bonuses=[3, 3, 3, 5, 7],
        p1_points=12,
        p1_purchased=[5, 6, 7, 8],     # 4 cards -> after buying 1 card = 5 cards
        board=[[card_5pt, card_3pt, card_0pt, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=1,
        learner_seat=1,
        half_turns=21,
        final_round=1,
    )
    # P2 buys card_5pt (action 30) -> 17 vs 15 -> WIN (+1.0)
    env1.set_state(st1, 0)
    _, rew, term, _, _ = env1.step(np.array([30], dtype=np.int32))
    assert term[0] == 1 and rew[0] == 1.0, f"6B-win failed: term={term[0]} rew={rew[0]}"

    # P2 buys card_3pt (action 31) -> 15 vs 15, equal 5 cards -> DRAW (0.0)
    env1.set_state(st1, 0)
    _, rew, term, _, _ = env1.step(np.array([31], dtype=np.int32))
    assert term[0] == 1 and rew[0] == 0.0, f"6B-draw failed: term={term[0]} rew={rew[0]}"

    # P2 buys card_0pt (action 32) -> 12 vs 15 -> LOSS (-1.0)
    env1.set_state(st1, 0)
    _, rew, term, _, _ = env1.step(np.array([32], dtype=np.int32))
    assert term[0] == 1 and rew[0] == -1.0, f"6B-loss failed: term={term[0]} rew={rew[0]}"
    env1.close()
    print("[PASS] Gate 3.6: Fixture 6 (Both final-seat cases: P1 trigger -> P2 reply win/loss/tie & card tiebreak).")


def test_fixture_7_forced_win_and_loss_both_seats() -> None:
    """Forced win and forced loss from each seat (seat 0 and seat 1), verifying exact single terminal emission."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    card_5pt = _find_card_id(cards, tier=2, color=0, points=5, cost=(3, 0, 0, 0, 7))
    # Pick reserved cards that require >=6 of colors 1,2,3 so player with bonuses=[3,0,0,0,7] & 0 gems can't buy them
    t2_ids = [c["id"] for c in cards if c["tier"] == 2 and c["id"] != card_5pt and (c["cost"][1] + c["cost"][2] + c["cost"][3]) >= 7][:6]

    for seat, seat_mode in ((0, "seat0"), (1, "seat1")):
        env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode=seat_mode, auto_reset=False, seed=7)
        env.reset(seed=7)

        # Forced WIN: learner has 15+ pts after only legal move (buy card_5pt), opp has 0 pts and can't score
        st_win = _make_clean_state(
            env,
            bank=[0, 0, 0, 0, 0, 0],
            p0_gems=[0, 0, 0, 0, 0, 0],
            p1_gems=[0, 0, 0, 0, 0, 0],
            p0_bonuses=[3, 0, 0, 0, 7] if seat == 0 else [0, 0, 0, 0, 0],
            p1_bonuses=[0, 0, 0, 0, 0] if seat == 0 else [3, 0, 0, 0, 7],
            p0_points=12 if seat == 0 else 0,
            p1_points=0 if seat == 0 else 12,
            p0_reserved=t2_ids[0:3],
            p1_reserved=t2_ids[3:6],
            board=[[card_5pt, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
            deck_top=[40, 30, 20],
            nobles=[-1, -1, -1],
            current_player=seat,
            learner_seat=seat,
            half_turns=20 + seat,
            final_round=1 if seat == 1 else 0,
        )
        obs = env.set_state(st_win, 0)
        assert _legal_set(obs[MASK_SLICE]) == {30}, f"Forced win seat {seat}: expected only action 30, got {sorted(_legal_set(obs[MASK_SLICE]))}"
        _, rew, term, _, _ = env.step(np.array([30], dtype=np.int32))
        info = env.get_last_episode_info(0)
        assert term[0] == 1 and rew[0] == 1.0 and info["win"] == 1.0 and info["loss"] == 0.0 and info["learner_seat"] == seat
        # P0 regression: done==1 with auto_reset=False must keep PASS (66) legal (never all-zero mask)
        assert env.observations[0, MASK_SLICE][66] == 1.0 and env.observations[0, MASK_SLICE].sum() >= 1.0
        # P0 regression: explicit reset_deals must zero stale rewards & terminals
        env.reset_deals([99999], [seat])
        assert env.rewards[0] == 0.0 and env.terminals[0] == 0

        # Forced LOSS: bank empty, board empty, both 3 reserves -> learner must PASS (66),
        # and final_round==1 (or half_turns==198/199) with opp ahead 15-0
        st_loss = _make_clean_state(
            env,
            bank=[0, 0, 0, 0, 0, 0],
            p0_gems=[0, 0, 0, 0, 0, 0],
            p1_gems=[0, 0, 0, 0, 0, 0],
            p0_points=0 if seat == 0 else 15,
            p1_points=15 if seat == 0 else 0,
            p0_reserved=t2_ids[0:3],
            p1_reserved=t2_ids[3:6],
            board=[[-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
            deck_top=[40, 30, 20],
            nobles=[-1, -1, -1],
            current_player=seat,
            learner_seat=seat,
            half_turns=198 if seat == 0 else 21,
            final_round=0 if seat == 0 else 1,
        )
        obs = env.set_state(st_loss, 0)
        assert _legal_set(obs[MASK_SLICE]) == {66}, f"Forced loss seat {seat}: expected only PASS (66), got {sorted(_legal_set(obs[MASK_SLICE]))}"
        _, rew, term, _, _ = env.step(np.array([66], dtype=np.int32))
        info = env.get_last_episode_info(0)
        assert term[0] == 1 and rew[0] == -1.0 and info["loss"] == 1.0 and info["win"] == 0.0 and info["learner_seat"] == seat
        env.close()
    print("[PASS] Gate 3.7: Fixture 7 (Forced win & forced loss from both seat 0 and seat 1).")


def test_fixture_8_pay_gold_discretionary() -> None:
    """Official Space Cowboys PAY_GOLD sub-step: discretionary gold sub, confirm, auto-commit, & fast-path skip."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    # Tier-0 Green card, 0 pts, cost (2, 1, 0, 0, 0)
    card_2w1u = _find_card_id(cards, tier=0, color=2, points=0, cost=(2, 1, 0, 0, 0))
    t2_14 = [c["id"] for c in cards if c["tier"] == 2 and sum(c["cost"]) == 14][:6]

    env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="seat0", auto_reset=False, seed=8)
    env.reset(seed=8)

    # --- 8A: Discretionary PAY_GOLD (extra_gold = 2) -> sub 1 gold for White (70), then confirm (75) ---
    st = _make_clean_state(
        env,
        bank=[2, 2, 4, 4, 4, 3],
        p0_gems=[2, 2, 0, 0, 0, 2],  # 2W, 2U, 2 Gold -> buying (2W,1U) has base_pay=[2,1,0,0,0], min_gold=0, extra_gold=2
        p1_gems=[0, 0, 0, 0, 0, 0],
        p0_reserved=t2_14[0:3],
        p1_reserved=t2_14[3:6],
        board=[[card_2w1u, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=0,
        learner_seat=0,
        half_turns=10,
    )
    env.set_state(st, 0)
    obs, rew, term, _, _ = env.step(np.array([30], dtype=np.int32))
    st1 = env.get_state(0)
    assert st1["phase"] == 3, f"Expected PAY_GOLD phase (3), got {st1['phase']}"
    assert st1["current_player"] == 0, "Learner must retain turn during PAY_GOLD"
    assert st1["board"][0][0] == card_2w1u, "Card must stay on board until PAY_GOLD commits (conservation)"
    assert st1["bank"] == [2, 2, 4, 4, 4, 3] and st1["players"][0]["gems"] == [2, 2, 0, 0, 0, 2]
    assert st1["pending_pay"] == [2, 1, 0, 0, 0] and st1["pending_gold"] == 0
    assert obs[0, 251] == 1.0, "obs[251] (is_pay_gold_phase) must be 1.0"
    assert _legal_set(obs[0, MASK_SLICE]) == {70, 71, 75}, f"Expected {{70, 71, 75}}, got {sorted(_legal_set(obs[0, MASK_SLICE]))}"

    # Substitute 1 gold for White (70): pending_pay -> [1,1,0,0,0], pending_gold -> 1, still 1 spare gold left -> stay in PAY_GOLD
    obs, rew, term, _, _ = env.step(np.array([70], dtype=np.int32))
    st2 = env.get_state(0)
    assert st2["phase"] == 3 and st2["current_player"] == 0
    assert st2["pending_pay"] == [1, 1, 0, 0, 0] and st2["pending_gold"] == 1
    assert _legal_set(obs[0, MASK_SLICE]) == {70, 71, 75}

    # Confirm payment (75): returns [1W, 1U, 1 Gold] to bank, p0 keeps [1W, 1U, 1 Gold], card moves to purchased
    obs, rew, term, _, _ = env.step(np.array([75], dtype=np.int32))
    st3 = env.get_state(0)
    assert st3["phase"] == 0 and st3["current_player"] == 0
    assert st3["board"][0][0] == -1 and card_2w1u in st3["players"][0]["purchased"]
    assert st3["players"][0]["gems"] == [1, 1, 0, 0, 0, 1], f"Expected p0 gems [1,1,0,0,0,1], got {st3['players'][0]['gems']}"
    assert st3["players"][0]["bonuses"][2] == 1
    assert_state_gem_invariants(st3, "Fixture 8A after confirm")

    # --- 8B: Auto-commit when all spare gold is substituted (no extra confirm step needed) ---
    st_auto = _make_clean_state(
        env,
        bank=[2, 3, 4, 4, 4, 4],
        p0_gems=[2, 1, 0, 0, 0, 1],  # 1 spare gold
        p1_gems=[0, 0, 0, 0, 0, 0],
        p0_reserved=t2_14[0:3],
        p1_reserved=t2_14[3:6],
        board=[[card_2w1u, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=0,
        learner_seat=0,
        half_turns=10,
    )
    env.set_state(st_auto, 0)
    obs, _, _, _, _ = env.step(np.array([30], dtype=np.int32))
    assert env.get_state(0)["phase"] == 3 and _legal_set(obs[0, MASK_SLICE]) == {70, 71, 75}
    # Sub 1 gold for Blue (71) -> pending_gold == 1 == gems[GOLD] -> auto-commits immediately!
    obs, _, _, _, _ = env.step(np.array([71], dtype=np.int32))
    st_auto_after = env.get_state(0)
    assert st_auto_after["phase"] == 0 and st_auto_after["board"][0][0] == -1
    assert card_2w1u in st_auto_after["players"][0]["purchased"]
    assert st_auto_after["players"][0]["gems"] == [0, 1, 0, 0, 0, 0], f"Expected [0,1,0,0,0,0], got {st_auto_after['players'][0]['gems']}"
    assert_state_gem_invariants(st_auto_after, "Fixture 8B auto-commit")

    # --- 8C: Fast path (extra_gold == 0) skips PAY_GOLD directly ---
    st_fast = _make_clean_state(
        env,
        bank=[3, 3, 4, 4, 4, 4],
        p0_gems=[1, 1, 0, 0, 0, 1],  # needs all 1 gold to pay (2W,1U) -> extra_gold == 0!
        p1_gems=[0, 0, 0, 0, 0, 0],
        p0_reserved=t2_14[0:3],
        p1_reserved=t2_14[3:6],
        board=[[card_2w1u, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=0,
        learner_seat=0,
        half_turns=10,
    )
    env.set_state(st_fast, 0)
    obs, _, _, _, _ = env.step(np.array([30], dtype=np.int32))
    st_fast_after = env.get_state(0)
    assert st_fast_after["phase"] == 0, "Fast path (extra_gold==0) must skip PAY_GOLD!"
    assert card_2w1u in st_fast_after["players"][0]["purchased"]
    assert st_fast_after["players"][0]["gems"] == [0, 0, 0, 0, 0, 0]
    assert_state_gem_invariants(st_fast_after, "Fixture 8C fast path")
    env.close()
    print("[PASS] Gate 3.8: Fixture 8 (Official PAY_GOLD: discretionary sub+confirm, auto-commit, & fast-path skip).")


def test_fixture_9_pick_noble_choice() -> None:
    """Official Space Cowboys PICK_NOBLE sub-step: 2 eligible nobles -> choose HIGHER-index noble (+3 pts & endgame trigger)."""
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    white_0pt = _find_card_id(cards, tier=0, color=0, points=0, cost=(0, 3, 0, 0, 0))

    env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="seat0", auto_reset=False, seed=9)
    env.reset(seed=9)

    # Seat 0 has 12 pts, bonuses [3, 4, 0, 0, 4] -> buying 0-pt White card makes bonuses [4, 4, 0, 0, 4],
    # qualifying for BOTH slot 0 (noble 0: 4W,4U) and slot 1 (noble 4: 4W,4B), NOT slot 2 (noble 2: 4G,4R).
    st = _make_clean_state(
        env,
        bank=[4, 4, 4, 4, 4, 5],
        p0_gems=[0, 0, 0, 0, 0, 0],  # free via 4 Blue bonuses (no spare gold -> skips PAY_GOLD)
        p1_gems=[0, 0, 0, 0, 0, 0],
        p0_points=12,
        p1_points=8,
        p0_bonuses=[3, 4, 0, 0, 4],
        board=[[white_0pt, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[0, 4, 2],
        current_player=0,
        learner_seat=0,
        half_turns=20,
    )
    env.set_state(st, 0)
    obs, rew, term, _, _ = env.step(np.array([30], dtype=np.int32))
    st1 = env.get_state(0)
    assert st1["phase"] == 2, f"Expected PICK_NOBLE phase (2), got {st1['phase']}"
    assert st1["current_player"] == 0, "Learner must retain turn during PICK_NOBLE"
    assert term[0] == 0 and st1["final_round"] == 0, "Endgame must not resolve before noble is picked"
    assert obs[0, 250] == 1.0, "obs[250] (is_pick_noble_phase) must be 1.0"
    assert _legal_set(obs[0, MASK_SLICE]) == {67, 68}, f"Expected legal noble picks {{67, 68}}, got {sorted(_legal_set(obs[0, MASK_SLICE]))}"

    # Choose the HIGHER-index noble (slot 1 -> action 68 -> noble ID 4)!
    # Reaching 15 pts triggers final_round -> opponent (Seat 1, 8 pts) plays its reply -> Seat 0 wins (+1.0)!
    obs, rew, term, _, _ = env.step(np.array([68], dtype=np.int32))
    st2 = env.get_state(0)
    assert term[0] == 1 and rew[0] == 1.0, f"Expected Seat 0 win after picking noble to reach 15, got term={term[0]} rew={rew[0]}"
    assert st2["players"][0]["points"] == 15
    assert st2["players"][0]["nobles_claimed"] == [4], f"Expected higher-index noble [4], got {st2['players'][0]['nobles_claimed']}"
    assert st2["nobles"][0] == 0 and st2["nobles"][1] == -1, f"Expected noble 0 left on board and slot 1 empty, got {st2['nobles']}"
    env.close()
    print("[PASS] Gate 3.9: Fixture 9 (Official PICK_NOBLE: 2 eligible nobles -> higher-index pick awards noble 4, leaves noble 0, triggers endgame).")


# =============================================================================
# GATE 4: Scalar-vs-Vector Parity (2 Lanes: Terminate+Reset vs 1-Action Discard)
# =============================================================================

def test_scalar_vs_vector_parity() -> None:
    from env import binding
    from env.splendor_env import SplendorEnv

    cards = binding.get_cards()
    card_5pt = _find_card_id(cards, tier=2, color=0, points=5, cost=(3, 0, 0, 0, 7))
    t2_ids = [c["id"] for c in cards if c["tier"] == 2 and c["id"] != card_5pt][:6]

    # --- Part A: Full seeded game replay parity (scalar C vs 2-lane vector binding) ---
    obs_s = np.zeros((2, OBS_DIM), dtype=np.float32)
    act_s = np.zeros((2,), dtype=np.int32)
    rew_s = np.zeros((2,), dtype=np.float32)
    term_s = np.zeros((2,), dtype=np.uint8)
    trunc_s = np.zeros((2,), dtype=np.uint8)

    h0 = binding.env_init(obs_s[0], act_s[0:1], rew_s[0:1], term_s[0:1], trunc_s[0:1], 0, opponent=1, seat_mode=1, auto_reset=1)
    h1 = binding.env_init(obs_s[1], act_s[1:2], rew_s[1:2], term_s[1:2], trunc_s[1:2], 1, opponent=1, seat_mode=2, auto_reset=1)
    binding.env_reset_deal(h0, 77777, 0)
    binding.env_reset_deal(h1, 88888, 1)

    vec = SplendorEnv(num_envs=2, opponent="greedy", seat_mode="balanced", auto_reset=True, seed=0)
    vec_obs, _ = vec.reset_deals([77777, 88888], [0, 1])

    assert np.array_equal(obs_s[0], vec_obs[0]), "Initial obs mismatch on lane 0!"
    assert np.array_equal(obs_s[1], vec_obs[1]), "Initial obs mismatch on lane 1!"

    rng = np.random.default_rng(12345)
    term_counts_scalar = [0, 0]
    term_counts_vec = [0, 0]

    for step in range(250):
        a0 = int(rng.choice(np.flatnonzero(obs_s[0, MASK_SLICE] > 0.5)))
        a1 = int(rng.choice(np.flatnonzero(obs_s[1, MASK_SLICE] > 0.5)))
        act_s[0] = a0
        act_s[1] = a1
        binding.env_step(h0)
        binding.env_step(h1)

        v_obs, v_rew, v_term, _, _ = vec.step(np.array([a0, a1], dtype=np.int32))
        assert np.array_equal(obs_s[0], v_obs[0]), f"Step {step}: obs mismatch lane 0"
        assert np.array_equal(obs_s[1], v_obs[1]), f"Step {step}: obs mismatch lane 1"
        assert rew_s[0] == v_rew[0] and rew_s[1] == v_rew[1], f"Step {step}: reward mismatch"
        assert term_s[0] == v_term[0] and term_s[1] == v_term[1], f"Step {step}: terminal mismatch"

        for i in (0, 1):
            if term_s[i]:
                term_counts_scalar[i] += 1
            if v_term[i]:
                term_counts_vec[i] += 1

        # Break once both lanes have completed at least 1 episode
        if term_counts_vec[0] >= 1 and term_counts_vec[1] >= 1:
            break

    assert term_counts_scalar == term_counts_vec and term_counts_vec[0] >= 1 and term_counts_vec[1] >= 1

    # --- Part B: Simultaneous Lane 0 terminate+auto-reset while Lane 1 is in 1-legal-action DISCARD ---
    # Lane 0: Seat 0 forced 1-step win (action 30) -> terminates & auto-resets!
    st_lane0 = _make_clean_state(
        vec,
        bank=[0, 0, 0, 0, 0, 0],
        p0_gems=[0, 0, 0, 0, 0, 0],
        p1_gems=[0, 0, 0, 0, 0, 0],
        p0_bonuses=[3, 0, 0, 0, 7],
        p0_points=12,
        p0_reserved=t2_ids[0:3],
        p1_reserved=t2_ids[3:6],
        board=[[card_5pt, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=0,
        learner_seat=0,
        half_turns=20,
    )
    # Lane 1: Seat 1 in DISCARD phase with 11 gems ALL of color 5? Max gold is 5, so 4W+4U+3G?
    # Wait: to have EXACTLY 1 legal discard action, a player needs >10 gems of ONLY 1 color?
    # Impossible in 2P Splendor because max of any single color is 4 (5 for gold)!
    # Wait: if we inject a synthetic state with 11 of color 0 for the 1-legal-action discard stress test,
    # OR 2 colors? Let's check: in set_state, we CAN inject p1_gems = [11, 0, 0, 0, 0, 0] (sum=11, ONLY action 60 legal!)
    # specifically to test the 1-legal-action discard mask + zero cross-lane corruption!
    st_lane1 = _make_clean_state(
        vec,
        bank=[0, 4, 4, 4, 4, 5],
        p0_gems=[0, 0, 0, 0, 0, 0],
        p1_gems=[11, 0, 0, 0, 0, 0],  # 11 gems of color 0 ONLY -> exactly 1 legal action: discard color 0 (action 60)!
        p0_reserved=t2_ids[0:3],
        p1_reserved=t2_ids[3:6],
        board=[[-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=1,
        learner_seat=1,
        phase=1,
        half_turns=15,
    )

    binding.env_set_state(h0, st_lane0)
    binding.env_set_state(h1, st_lane1)
    vec.set_state(st_lane0, 0)
    vec.set_state(st_lane1, 1)

    assert _legal_set(obs_s[1, MASK_SLICE]) == {60}, f"Lane 1 must have 1 legal action {{60}}, got {_legal_set(obs_s[1, MASK_SLICE])}"
    assert np.array_equal(obs_s[0], vec.observations[0])
    assert np.array_equal(obs_s[1], vec.observations[1])

    # Step BOTH lanes simultaneously: Lane 0 wins & auto-resets, Lane 1 executes its 1-legal-action discard (60)
    act_s[0] = 30
    act_s[1] = 60
    binding.env_step(h0)
    binding.env_step(h1)
    v_obs, v_rew, v_term, _, _ = vec.step(np.array([30, 60], dtype=np.int32))

    # Assert Lane 0 terminated once with +1.0 and auto-reset cleanly
    assert term_s[0] == 1 and v_term[0] == 1
    assert rew_s[0] == 1.0 and v_rew[0] == 1.0
    assert vec.get_state(0)["done"] == 0 and vec.get_state(0)["half_turns"] <= 1, "Lane 0 must have auto-reset"

    # Assert Lane 1 did NOT terminate, had 0.0 reward, exited discard cleanly, and matches scalar C bit-for-bit!
    assert term_s[1] == 0 and v_term[1] == 0
    assert rew_s[1] == 0.0 and v_rew[1] == 0.0
    assert np.array_equal(obs_s[1], v_obs[1]), "Cross-lane corruption on Lane 1 obs!"
    st1_s = binding.env_get_state(h1)
    st1_v = vec.get_state(1)
    assert st1_s["phase"] == 0 and st1_v["phase"] == 0
    assert st1_s["players"][1]["gems"] == st1_v["players"][1]["gems"] == [10, 0, 0, 0, 0, 0]
    assert st1_s["half_turns"] == st1_v["half_turns"]

    binding.env_close(h0)
    binding.env_close(h1)
    vec.close()
    print("[PASS] Gate 4: Scalar-vs-vector parity + simultaneous terminate/auto-reset vs 1-action discard verified.")


# =============================================================================
# GATE 5: PPO Ratio == 1.0 +/- 1e-5 Before Any Optimizer Step
# =============================================================================

def test_ppo_ratio_unity() -> None:
    import pufferlib.pufferl as pufferl
    import pufferlib.vector
    import torch

    from env.splendor_env import SplendorEnv
    import policy as policy_mod
    from wrapper import MaskedPolicyWrapper, assert_ppo_ratio_unity

    torch.manual_seed(42)
    vecenv = pufferlib.vector.make(
        SplendorEnv,
        env_kwargs=dict(num_envs=8, opponent="greedy", seat_mode="balanced", log_interval=1000),
        num_envs=2,
        seed=42,
        backend=pufferlib.vector.Serial,
    )
    policy = MaskedPolicyWrapper(policy_mod.build_policy(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS))

    with tempfile.TemporaryDirectory() as tmpdir:
        train_cfg = dict(
            env="splendor",
            device="cpu",
            use_rnn=False,
            batch_size=512,
            minibatch_size=128,
            max_minibatch_size=512,
            bptt_horizon=16,
            total_timesteps=512,
            data_dir=tmpdir,
            checkpoint_interval=100,
            seed=42,
            torch_deterministic=True,
            cpu_offload=False,
            compile=False,
            compile_mode="reduce-overhead",
            compile_fullgraph=False,
            optimizer="adam",
            learning_rate=3e-4,
            adam_beta1=0.9,
            adam_beta2=0.999,
            adam_eps=1e-8,
            gamma=0.99,
            gae_lambda=0.95,
            update_epochs=1,
            clip_coef=0.2,
            vf_clip_coef=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            max_grad_norm=0.5,
            vtrace_rho_clip=1.0,
            vtrace_c_clip=1.0,
            prio_alpha=0.0,
            prio_beta0=0.0,
            anneal_lr=False,
            min_lr_ratio=0.0,
            precision="float32",
        )
        trainer = pufferl.PuffeRL(train_cfg, vecenv, policy)
        trainer.evaluate()
        res = assert_ppo_ratio_unity(trainer, tol=1e-5)
        assert res["all_actions_legal"] is True
        assert res["max_abs_err"] <= 1e-5
        trainer.close()

    print(
        f"[PASS] Gate 5: PPO ratio unity verified before optimizer step "
        f"(max|ratio-1|={res['max_abs_err']:.2e}, min={res['min_ratio']:.8f}, max={res['max_ratio']:.8f}, n={res['num_samples']})."
    )


def main() -> None:
    test_official_cards_and_nobles()
    test_card_id_conservation()
    test_gem_conservation_10k_rollouts()
    test_fixture_1_take1_when_2_colors_remain()
    test_fixture_2_zero_gold_reserve_and_3_reserve_cap()
    test_fixture_3_exhausted_tier_refill()
    test_fixture_4_discard_substep_retains_learner_turn()
    test_fixture_5_noble_pushes_across_15()
    test_fixture_6_final_seat_cases()
    test_fixture_7_forced_win_and_loss_both_seats()
    test_fixture_8_pay_gold_discretionary()
    test_fixture_9_pick_noble_choice()
    test_scalar_vs_vector_parity()
    test_ppo_ratio_unity()
    print("\n=== ALL VERIFICATION GATE CHECKS PASSED ===")


if __name__ == "__main__":
    main()
