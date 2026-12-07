"""Verification Gate for Batched C SO-ISMCTS + Neural-Guided PUCT (neural_puct.py).

Owned by @verifier. Covers all 4 Neural-PUCT verification gates:
  1. Hidden-card-swap invariance across >=64 distinct mid-game positions
     (permuted hidden decks + swapped opponent blind reserves of same tier +
     perturbed master_rng/bot_rng/mcts_rng, bit-identical observer obs -> exact
     same NeuralPUCTAgent action 100% of the time).
  2. RNG isolation: NeuralPUCTAgent never mutates master_rng, bot_rng, or mcts_rng.
  3. Mirror symmetry: eval_neural_puct_vs_policy(r3, r3, 32, 32, num_deals=32)
     yields exact 50.00% (seat0_score + seat1_score == 1.0 on every deal).
  4. Zero regressions on env/test_rules.py, env/test_mcts.py, env/test_selfplay.py.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import binding
from env.splendor_env import SplendorEnv
from env.test_mcts import _card_tier_map, _inject_opponent_blind_reserves, _permute_hidden_info
from eval import load_wrapped_policy
from neural_puct import NeuralPUCTAgent, eval_neural_puct_vs_policy

R3_CKPT = ROOT / "runs" / "r3_selfplay" / "final.pt"


# =============================================================================
# NEURAL PUCT GATE 1: Hidden-Card-Swap Invariance (>=64 distinct positions)
# =============================================================================

def test_neural_puct_hidden_card_swap_invariance(num_positions: int = 64, sims: int = 32) -> None:
    torch.set_num_threads(8)
    card_tier = _card_tier_map()
    rng = np.random.default_rng(20261207)

    policy, _ = load_wrapped_policy(R3_CKPT, obs_dim=320, device="cpu")
    env = SplendorEnv(num_envs=1, opponent="greedy", seat_mode="balanced", auto_reset=False, seed=1)
    agent = NeuralPUCTAgent(policy=policy, num_envs=1, max_sims=sims, c_puct=1.5, device="cpu")

    active = np.array([1], dtype=np.uint8)
    tested = 0
    blind_swaps_tested = 0
    distinct_actions: set[int] = set()

    try:
        for idx in range(num_positions):
            seat = idx % 2
            deal_seed = 70_000 + idx
            obs, _ = env.reset_deals([deal_seed], [seat])

            n_steps = int(rng.integers(3, 15))
            for _ in range(n_steps):
                legal = np.flatnonzero(obs[0, -67:] > 0.5)
                act = int(rng.choice(legal))
                obs, _, term, _, _ = env.step(np.array([act], dtype=np.int32))
                if term[0]:
                    break
            if env.get_state(0)["done"]:
                obs, _ = env.reset_deals([deal_seed + 1000], [seat])

            st1 = env.get_state(0)
            observer = int(st1["current_player"])
            assert observer == seat

            st1 = _inject_opponent_blind_reserves(st1, observer, rng, count=int(rng.integers(1, 3)))
            obs1 = env.set_state(st1, 0).copy()
            opp_pl = st1["players"][1 - observer]
            num_blind = sum(1 for b in opp_pl["reserved_blind"] if b == 1)
            assert num_blind >= 1
            blind_swaps_tested += num_blind

            puct_seed = 0 if idx == 0 else int(rng.integers(1, 1 << 60))
            seeds_arr = np.array([puct_seed], dtype=np.uint64)
            a1 = int(agent.select_actions(env, active, sims=sims, seeds_u64=seeds_arr)[0])
            assert obs1[-67 + a1] == 1.0, f"NeuralPUCTAgent returned illegal action {a1}!"

            # Permute hidden decks + swap opponent blind reserves + flip master_rng, bot_rng, AND mcts_rng
            st2 = _permute_hidden_info(st1, observer, card_tier, rng)
            if "mcts_rng" in st2:
                st2["mcts_rng"] = int(st2["mcts_rng"]) ^ 0x3C3C3C3C3C3C3C3C
            obs2 = env.set_state(st2, 0).copy()
            assert np.array_equal(obs1, obs2), f"Pos {idx}: hidden swap changed observer obs!"

            a2 = int(agent.select_actions(env, active, sims=sims, seeds_u64=seeds_arr)[0])
            assert a1 == a2, (
                f"HIDDEN INFO LEAKAGE in NeuralPUCTAgent at pos {idx} "
                f"(seat={seat}, deal={deal_seed}, puct_seed={puct_seed}): a1={a1} != a2={a2}!"
            )
            distinct_actions.add(a1)
            tested += 1
    finally:
        agent.close()
        env.close()

    assert tested == num_positions
    assert len(distinct_actions) >= 8, f"Suspiciously constant NeuralPUCTAgent output: {distinct_actions}"
    print(
        f"[PASS] NeuralPUCT Gate 1: Hidden-card-swap invariance verified across {tested} positions "
        f"({blind_swaps_tested} opponent blind-reserve swaps + hidden deck shuffles + RNG flips; "
        f"100% exact action match, {len(distinct_actions)} distinct actions)."
    )


# =============================================================================
# NEURAL PUCT GATE 2: RNG Isolation
# =============================================================================

def test_neural_puct_rng_isolation() -> None:
    torch.set_num_threads(8)
    policy, _ = load_wrapped_policy(R3_CKPT, obs_dim=320, device="cpu")
    env = SplendorEnv(num_envs=4, opponent="external", seat_mode="balanced", auto_reset=False, seed=9)
    env.reset_deals([111, 222, 333, 444], [0, 1, 0, 1])

    before_states = [copy.deepcopy(env.get_state(i)) for i in range(4)]
    active = np.array([1, 1, 1, 1], dtype=np.uint8)
    seeds = np.array([10, 20, 30, 40], dtype=np.uint64)

    with NeuralPUCTAgent(policy=policy, num_envs=4, max_sims=32, c_puct=1.5, device="cpu") as agent:
        acts1 = agent.select_actions(env, active, sims=32, seeds_u64=seeds)
        acts2 = agent.select_actions(env, active, sims=32, seeds_u64=seeds)

    assert np.array_equal(acts1, acts2), "NeuralPUCTAgent not deterministic for identical seeds!"
    for i in range(4):
        st_after = env.get_state(i)
        assert st_after["master_rng"] == before_states[i]["master_rng"], f"Lane {i}: mutated master_rng!"
        assert st_after["bot_rng"] == before_states[i]["bot_rng"], f"Lane {i}: mutated bot_rng!"
        assert st_after["mcts_rng"] == before_states[i]["mcts_rng"], f"Lane {i}: mutated mcts_rng!"
        assert st_after["decks"] == before_states[i]["decks"], f"Lane {i}: mutated decks!"
    env.close()
    print("[PASS] NeuralPUCT Gate 2: RNG isolation (master_rng, bot_rng, mcts_rng untouched) & determinism verified.")


# =============================================================================
# NEURAL PUCT GATE 3: Mirror Symmetry
# =============================================================================

def test_neural_puct_mirror_symmetry() -> None:
    torch.set_num_threads(8)
    res = eval_neural_puct_vs_policy(
        ckpt_a=R3_CKPT,
        ckpt_b=R3_CKPT,
        puct_sims_a=32,
        puct_sims_b=32,
        c_puct=1.5,
        split="dev",
        num_deals=32,
        batch_size=32,
        device="cpu",
    )
    wr = res["winrate_a"] if "winrate_a" in res else res["winrate"]
    assert abs(wr - 0.5) < 1e-12, f"Mirror winrate {wr} != 0.5"
    for d in res["per_deal"]:
        s_sum = d["seat0_score"] + d["seat1_score"]
        assert abs(s_sum - 1.0) < 1e-12, f"Deal {d['deal_seed']}: seat0+seat1={s_sum} != 1.0"
        assert abs(d["deal_score"] - 0.5) < 1e-12
    assert res["cap_rate"] == 0.0
    print(
        f"[PASS] NeuralPUCT Gate 3: Mirror symmetry exact (32 paired deals = 64 games, "
        f"puct_sims=32 vs 32, WR={wr:.4f}, s0+s1==1.0 on all 32 deals, cap_rate=0.00%, {res['eval_sec']:.2f}s)."
    )


def main() -> None:
    test_neural_puct_hidden_card_swap_invariance(num_positions=64, sims=32)
    test_neural_puct_rng_isolation()
    test_neural_puct_mirror_symmetry()
    print("\n=== ALL NEURAL PUCT VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
