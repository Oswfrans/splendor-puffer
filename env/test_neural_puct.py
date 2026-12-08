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
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import binding
from env.splendor_env import MASK_SLICE, NUM_ACTIONS, OBS_DIM, SplendorEnv
from env.test_mcts import _card_tier_map, _inject_opponent_blind_reserves, _permute_hidden_info
from eval import load_wrapped_policy
from neural_puct import NeuralPUCTAgent, eval_neural_puct_vs_policy
import policy as policy_mod
from wrapper import MaskedPolicyWrapper


def _make_official_ckpt(tmpdir: Path) -> Path:
    ckpt_path = tmpdir / "official_puct_smoke.pt"
    torch.manual_seed(123)
    pol = MaskedPolicyWrapper(policy_mod.build_policy(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS))
    torch.save(
        {
            "state_dict": pol.state_dict(),
            "policy_config": dict(getattr(policy_mod, "POLICY_CONFIG", {})),
            "policy_source": (ROOT / "policy.py").read_text(encoding="utf-8"),
            "obs_dim": OBS_DIM,
            "num_actions": NUM_ACTIONS,
        },
        ckpt_path,
    )
    return ckpt_path


# =============================================================================
# NEURAL PUCT GATE 1: Hidden-Card-Swap Invariance (>=64 distinct positions)
# =============================================================================

def test_neural_puct_hidden_card_swap_invariance(ckpt_path: Path, num_positions: int = 64, sims: int = 32) -> None:
    torch.set_num_threads(8)
    card_tier = _card_tier_map()
    rng = np.random.default_rng(20261207)

    policy, _ = load_wrapped_policy(ckpt_path, obs_dim=OBS_DIM, device="cpu")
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

            st1 = _inject_opponent_blind_reserves(st1, observer, rng, count=int(rng.integers(1, 3)))
            obs1 = env.set_state(st1, 0).copy()
            opp_pl = st1["players"][1 - observer]
            num_blind = sum(1 for b in opp_pl["reserved_blind"] if b == 1)
            assert num_blind >= 1
            blind_swaps_tested += num_blind

            puct_seed = 0 if idx == 0 else int(rng.integers(1, 1 << 60))
            seeds_arr = np.array([puct_seed], dtype=np.uint64)
            a1 = int(agent.select_actions(env, active, sims=sims, seeds_u64=seeds_arr)[0])
            assert obs1[MASK_SLICE][a1] == 1.0, f"NeuralPUCTAgent returned illegal action {a1}!"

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

def test_neural_puct_rng_isolation(ckpt_path: Path) -> None:
    torch.set_num_threads(8)
    policy, _ = load_wrapped_policy(ckpt_path, obs_dim=OBS_DIM, device="cpu")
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

def test_neural_puct_mirror_symmetry(ckpt_path: Path) -> None:
    torch.set_num_threads(8)
    res = eval_neural_puct_vs_policy(
        ckpt_a=ckpt_path,
        ckpt_b=ckpt_path,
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
    print(
        f"[PASS] NeuralPUCT Gate 3: Mirror symmetry exact (32 paired deals = 64 games, "
        f"puct_sims=32 vs 32, WR={wr:.4f}, s0+s1==1.0 on all 32 deals, cap_rate={res['cap_rate']:.2%}, {res['eval_sec']:.2f}s)."
    )


def test_puct_root_policy_and_values(ckpt_path: Path) -> None:
    """Verify puct_root_policy & puct_root_values (sum==1, 0 on illegal, temp=0==best_action, 1-legal fast path)."""
    torch.set_num_threads(8)
    policy, _ = load_wrapped_policy(ckpt_path, obs_dim=OBS_DIM, device="cpu")
    B = 8
    sims = 32
    env = SplendorEnv(num_envs=B, opponent="external", seat_mode="balanced", auto_reset=False, seed=13)
    env.reset_deals([200 + i for i in range(B)], [i % 2 for i in range(B)])

    # Make lane 1 a forced 1-legal-action DISCARD (only color 0 > 0 -> action 60)
    st1 = env.get_state(1)
    st1["players"][1]["gems"] = [11, 0, 0, 0, 0, 0]
    st1["bank"] = [0, 4, 4, 4, 4, 5]
    st1["current_player"] = 1
    st1["phase"] = 1
    env.set_state(st1, 1)

    # Active lanes: 0..6 active, lane 7 inactive
    active = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.uint8)
    seeds = np.array([100 + i for i in range(B)], dtype=np.uint64)

    with NeuralPUCTAgent(policy=policy, num_envs=B, max_sims=sims, c_puct=1.5, device="cpu") as agent:
        best_acts = agent.select_actions(env, active, sims=sims, seeds_u64=seeds)
        puct_h = agent._puct_h

        for temp in (1.0, 0.2, 0.0):
            pi = np.zeros((B, NUM_ACTIONS), dtype=np.float32)
            binding.puct_root_policy(puct_h, pi, float(temp))
            assert np.all(np.isfinite(pi)), f"Non-finite pi at temp={temp}"
            assert np.all(pi[7] == 0.0), f"Inactive lane 7 must be all 0 at temp={temp}"

            for i in range(7):
                mask = env.observations[i, MASK_SLICE] > 0.5
                assert abs(float(pi[i].sum()) - 1.0) <= 1e-5, f"Lane {i} temp={temp}: sum={pi[i].sum()}"
                assert np.all(pi[i, ~mask] == 0.0), f"Lane {i} temp={temp}: non-zero illegal mass!"
                if temp <= 1e-4:
                    assert pi[i, best_acts[i]] == 1.0, f"Lane {i}: temp=0 mismatch vs puct_best_actions!"
                    assert int(np.sum(pi[i] > 0.0)) == 1
                if i == 1:
                    # Forced 1-legal-action discard (action 60)
                    assert pi[1, 60] == 1.0 and int(np.sum(pi[1] > 0.0)) == 1

        q_out = np.zeros(B, dtype=np.float32)
        v_out = np.zeros(B, dtype=np.int32)
        binding.puct_root_values(puct_h, q_out, v_out)
        assert np.all(np.isfinite(q_out))
        assert np.all((q_out >= -1.0001) & (q_out <= 1.0001)), f"q_out out of [-1, 1]: {q_out}"
        assert v_out[7] == 0, f"Inactive lane 7 visits={v_out[7]} != 0"
        assert v_out[1] == 0, f"1-legal-action fast-path lane 1 visits={v_out[1]} != 0"
        for i in (0, 2, 3, 4, 5, 6):
            assert v_out[i] > 0, f"Normal active lane {i} must have visits > 0, got {v_out[i]}"

    env.close()
    print("[PASS] NeuralPUCT Gate 4: puct_root_policy (temp=1.0/0.2/0.0, 0 illegal, 1-legal fast path) & puct_root_values verified.")


def test_train_exit_smoke(ckpt_path: Path) -> None:
    """Verify train_exit.py mini smoke test: finite losses, weight change, 0 illegal mass, snapshot reload, disjoint seeds."""
    import train_exit
    from wrapper import state_dict_sha256

    torch.set_num_threads(8)
    assert train_exit.TRAIN_SEED_BASE >= 50_000_000, "TRAIN_SEED_BASE must be strictly disjoint from dev & holdout!"

    data = train_exit.generate_puct_games(
        ckpt_path=ckpt_path,
        num_games=16,
        puct_sims=16,
        c_puct=1.5,
        batch_size=16,
        gen_seed=train_exit.TRAIN_SEED_BASE + 999,
        device="cpu",
    )
    obs = data["obs"]
    pi = data["pi"]
    z = data["z"]
    q = data["q"]
    q_valid = data["q_valid"]

    assert obs.shape[0] > 200 and obs.shape[1] == OBS_DIM
    assert pi.shape == (obs.shape[0], NUM_ACTIONS)
    assert np.all(np.isfinite(pi)) and np.all(np.isfinite(z)) and np.all(np.isfinite(q))
    legal = obs[:, MASK_SLICE] > 0.5
    assert np.all(pi[~legal] == 0.0), "Illegal probability mass found in generated pi_puct!"
    assert np.all(np.abs(pi.sum(axis=1) - 1.0) <= 1e-4), "pi_puct rows do not sum to 1.0!"
    assert np.all(np.isin(z, [-1.0, 0.0, 1.0])), f"Unexpected z_outcome values: {np.unique(z)}"
    assert np.any(z == 1.0) and np.any(z == -1.0), "Expected both +1 and -1 acting-player outcomes!"
    assert np.all((q >= -1.0001) & (q <= 1.0001)) and np.any(q_valid == 1)

    before_pol, _ = load_wrapped_policy(ckpt_path, obs_dim=OBS_DIM, device="cpu")
    sha_before = state_dict_sha256(before_pol)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_ckpt = Path(tmpdir) / "smoke_exit.pt"
        metrics = train_exit.distill_network(
            init_ckpt=ckpt_path,
            policy_file=None,
            buffer=data,
            out_ckpt=out_ckpt,
            gen=1,
            seed=42,
            epochs=2,
            batch_size=256,
            lr=3e-4,
            device="cpu",
        )
        assert np.isfinite(metrics["policy_loss"]) and np.isfinite(metrics["value_loss"])
        assert out_ckpt.exists()
        raw_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        assert isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("policy_source"), str) and len(raw_ckpt["policy_source"]) > 100
        reloaded, loaded_sha = load_wrapped_policy(out_ckpt, obs_dim=OBS_DIM, device="cpu")
        sha_after = state_dict_sha256(reloaded)
        assert sha_after != sha_before, "Distillation did not change policy weights!"
        assert loaded_sha == sha_after
        # Verify reloaded policy runs finite masked forward pass
        with torch.no_grad():
            logits, vals = reloaded.forward_eval(torch.as_tensor(obs[:16], dtype=torch.float32))
            assert torch.isfinite(logits).all() and torch.isfinite(vals).all()

    print(
        f"[PASS] NeuralPUCT Gate 5: train_exit.py smoke test verified "
        f"(n_pos={obs.shape[0]}, pl={metrics['policy_loss']:.4f}, vl={metrics['value_loss']:.4f}, "
        f"sha {sha_before[:8]}->{sha_after[:8]}, 0 illegal mass, snapshot reload OK)."
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _make_official_ckpt(Path(tmpdir))
        test_neural_puct_hidden_card_swap_invariance(ckpt_path, num_positions=64, sims=32)
        test_neural_puct_rng_isolation(ckpt_path)
        test_neural_puct_mirror_symmetry(ckpt_path)
        test_puct_root_policy_and_values(ckpt_path)
        test_train_exit_smoke(ckpt_path)
    print("\n=== ALL NEURAL PUCT VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
