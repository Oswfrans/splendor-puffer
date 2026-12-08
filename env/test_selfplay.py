"""Round 3 Self-Play Verification Gate (opponent='external' + SelfPlayVecEnv).

Owned by @verifier. Covers all 4 Round 3 verification gates:
  1. Single-learner-seat contract across 64 lanes (balanced seats 0/1, mixed DISCARD
     & terminations, learner-perspective obs only, exact single terminal emission on
     both learner-turn and opponent-reply endings, zero cross-lane corruption).
  2. Mirror symmetry: eval_head_to_head(ckpt, ckpt, num_deals=64) == 50.00% exact
     with seat0_score + seat1_score == 1.0 on every deal.
  3. PPO ratio unity: assert_ppo_ratio_unity(trainer, tol=1e-5) on SelfPlayVecEnv + PuffeRL.
  4. Zero regressions on env/test_rules.py and env/test_mcts.py (run alongside).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pufferlib.pufferl as pufferl
import pufferlib.vector
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import binding
from env.splendor_env import MASK_SLICE, NUM_ACTIONS, OBS_DIM, OBS_IS_PLAYER_2_IDX
from env.test_rules import _find_card_id, _make_clean_state
from eval import load_wrapped_policy
import policy as policy_mod
from selfplay import OpponentPool, SelfPlayVecEnv, eval_head_to_head
from wrapper import MaskedPolicyWrapper, assert_ppo_ratio_unity


def _make_official_ckpt(tmpdir: Path) -> Path:
    ckpt_path = tmpdir / "official_smoke.pt"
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


def _make_pool(ckpt_path: Path) -> OpponentPool:
    pool = OpponentPool(max_snapshots=4, pfsp_power=2.0, anchor_prob=0.20)
    pool.add_checkpoint("official_anchor", ckpt_path, is_anchor=True)
    return pool


# =============================================================================
# SELF-PLAY GATE 1: Single-Learner-Seat Contract & Zero Cross-Lane Corruption
# =============================================================================

def test_single_learner_seat_64_lanes(ckpt_path: Path) -> None:
    pool = _make_pool(ckpt_path)
    env = SelfPlayVecEnv(
        num_envs=64,
        pool=pool,
        seat_mode="balanced",
        opp_stochastic_frac=0.5,
        opp_temperature=0.5,
        log_interval=64,
        seed=42,
        device="cpu",
    )
    obs, _ = env.reset(seed=42)

    curr, seats, dones = env.inner.get_turn_info()
    assert np.all(dones == 0), "Post-reset lanes must not be done!"
    assert np.array_equal(curr, seats), "Post-reset current_player must equal learner_seat on all 64 lanes!"
    assert np.array_equal(obs[:, OBS_IS_PLAYER_2_IDX].astype(np.int32), seats), "obs[:, is_player_2] must match learner_seat!"
    assert int(np.sum(seats == 0)) == 32 and int(np.sum(seats == 1)) == 32, "Balanced seats must be 32/32"

    rng = np.random.default_rng(2026)
    total_terminals = 0
    saw_discard = False
    saw_win = False
    saw_loss = False

    for step in range(150):
        mask = obs[:, MASK_SLICE]
        assert np.all(mask.sum(axis=1) >= 1.0), f"Step {step}: zero legal actions!"
        if np.any(obs[:, 249] > 0.5):
            saw_discard = True
        scores = rng.random(mask.shape, dtype=np.float32) * mask - (1.0 - mask) * 1e9
        actions = scores.argmax(axis=-1).astype(np.int32)
        obs, rewards, terminals, truncations, infos = env.step(actions)

        curr, seats, dones = env.inner.get_turn_info()
        assert np.all(dones == 0), f"Step {step}: post-step returned done lane without reset!"
        assert np.array_equal(curr, seats), f"Step {step}: returned opponent-perspective obs (curr != learner_seat)!"
        assert np.array_equal(obs[:, OBS_IS_PLAYER_2_IDX].astype(np.int32), seats), f"Step {step}: obs[:, is_player_2] != learner_seat!"
        assert np.all(obs[:, MASK_SLICE].sum(axis=1) >= 1.0)
        assert not np.any(truncations)

        non_term = ~terminals
        assert np.all(rewards[non_term] == 0.0), f"Step {step}: non-zero reward on non-terminal lane!"
        if np.any(terminals):
            r_t = rewards[terminals]
            assert np.all(np.isin(r_t, [-1.0, 0.0, 1.0])), f"Step {step}: invalid terminal rewards {r_t}"
            if np.any(r_t > 0.5):
                saw_win = True
            if np.any(r_t < -0.5):
                saw_loss = True
            total_terminals += int(np.sum(terminals))

    assert total_terminals == env.completed_games and total_terminals >= 150, (
        f"Terminal emission count mismatch: terminals={total_terminals} vs completed_games={env.completed_games}"
    )
    assert saw_discard, "Expected to observe at least one learner DISCARD sub-step in 64-lane rollout"
    assert saw_win or saw_loss
    env.close()
    print(
        f"[PASS] SelfPlay Gate 1a: 64-lane single-learner-seat contract verified across 150 steps "
        f"({total_terminals} games, DISCARD & both seats exercised, 0 opponent-perspective leaks)."
    )


def test_simultaneous_opponent_reply_loss_and_discard(ckpt_path: Path) -> None:
    """Explicit 2-lane test:
    - Lane 0 (Seat 0): learner triggers 15 pts -> opponent (Seat 1) replies & buys 5-pt card to reach 16 -> learner LOSES (-1.0) emitted ONCE.
    - Lane 1 (Seat 1): learner is in DISCARD sub-step (12 gems -> 11 gems) -> stays on learner Seat 1, terminal=False, reward=0.0, zero cross-lane corruption.
    """
    cards = binding.get_cards()
    card_5pt = _find_card_id(cards, tier=2, color=0, points=5, cost=(3, 0, 0, 0, 7))
    card_3pt = _find_card_id(cards, tier=2, color=0, points=3, cost=(0, 3, 3, 5, 3))
    t2_ids = [
        c["id"]
        for c in cards
        if c["tier"] == 2 and c["id"] not in (card_5pt, card_3pt) and (c["cost"][1] + c["cost"][2] + c["cost"][3]) >= 7
    ][:6]

    pool = _make_pool(ckpt_path)
    env = SelfPlayVecEnv(
        num_envs=2,
        pool=pool,
        seat_mode="balanced",
        opp_stochastic_frac=0.0,  # deterministic opponent argmax
        opp_temperature=0.0,
        seed=7,
        device="cpu",
    )
    env.reset(seed=7)

    # Lane 0: Seat 0 learner has 12 pts, buys card_3pt (action 30) -> 15 pts;
    # Seat 1 opponent has 11 pts & bonuses for card_5pt ONLY (bank empty, 3 reserves) -> ONLY legal move is buy card_5pt (action 31) -> 16 pts -> learner LOSES!
    st0 = _make_clean_state(
        env.inner,
        bank=[0, 0, 0, 0, 0, 0],
        p0_gems=[0, 0, 0, 0, 0, 0],
        p1_gems=[0, 0, 0, 0, 0, 0],
        p0_bonuses=[0, 3, 3, 5, 3],
        p0_points=12,
        p0_reserved=t2_ids[0:3],
        p1_bonuses=[3, 0, 0, 0, 7],
        p1_points=11,
        p1_reserved=t2_ids[3:6],
        board=[[card_3pt, card_5pt, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        deck_top=[40, 30, 20],
        nobles=[-1, -1, -1],
        current_player=0,
        learner_seat=0,
        half_turns=20,
    )

    # Lane 1: Seat 1 learner in DISCARD with 12 gems -> discards 1 White (action 60) -> 11 gems -> STILL DISCARD, learner retains turn!
    st1 = _make_clean_state(
        env.inner,
        bank=[1, 1, 1, 1, 1, 5],
        p0_gems=[0, 0, 0, 0, 0, 0],
        p1_gems=[3, 3, 3, 3, 0, 0],  # 12 gems -> discarding 1 still leaves 11 (>10)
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

    env.inner.set_state(st0, 0)
    env.inner.set_state(st1, 1)
    env.observations[:] = env.inner.observations

    obs, rew, term, _, _ = env.step(np.array([30, 60], dtype=np.int32))

    # Lane 0: terminated via opponent reply with learner-perspective LOSS (-1.0) and auto-reset cleanly!
    assert term[0] == True and rew[0] == -1.0, f"Lane 0 expected opp-reply loss (-1.0), got term={term[0]} rew={rew[0]}"
    st0_after = env.inner.get_state(0)
    assert st0_after["done"] == 0 and st0_after["current_player"] == 0 and st0_after["half_turns"] == 0

    # Lane 1: did NOT terminate, reward == 0.0, STILL in DISCARD phase on learner Seat 1 with 11 gems!
    assert term[1] == False and rew[1] == 0.0, f"Lane 1 corrupted: term={term[1]} rew={rew[1]}"
    st1_after = env.inner.get_state(1)
    assert st1_after["phase"] == 1 and st1_after["current_player"] == 1
    assert st1_after["players"][1]["gems"] == [2, 3, 3, 3, 0, 0]
    assert obs[1, 249] == 1.0 and obs[1, OBS_IS_PLAYER_2_IDX] == 1.0

    # Next step on Lane 0 must NOT re-emit terminal reward!
    legal0 = int(np.flatnonzero(obs[0, MASK_SLICE] > 0.5)[0])
    obs2, rew2, term2, _, _ = env.step(np.array([legal0, 60], dtype=np.int32))
    assert term2[0] == False and rew2[0] == 0.0, "Lane 0 re-emitted terminal reward after reset!"
    assert term2[1] == False and rew2[1] == 0.0
    assert env.inner.get_state(1)["phase"] == 0 and env.inner.get_state(1)["current_player"] == 1
    assert sum(env.inner.get_state(1)["players"][1]["gems"]) == 10

    env.close()
    print("[PASS] SelfPlay Gate 1b: Simultaneous opponent-reply loss + auto-reset vs learner DISCARD verified (0 cross-lane corruption).")


# =============================================================================
# SELF-PLAY GATE 2: Mirror Symmetry (eval_head_to_head(ckpt, ckpt) == 50.00%)
# =============================================================================

def test_mirror_symmetry(ckpt_path: Path) -> None:
    res = eval_head_to_head(
        ckpt_a=ckpt_path,
        ckpt_b=ckpt_path,
        split="dev",
        num_deals=64,
        batch_size=64,
        device="cpu",
    )
    assert abs(res["winrate_a"] - 0.5) < 1e-12, f"Mirror winrate {res['winrate_a']} != 0.5"
    for d in res["per_deal"]:
        s_sum = d["seat0_score"] + d["seat1_score"]
        assert abs(s_sum - 1.0) < 1e-12, f"Deal {d['deal_seed']}: seat0+seat1={s_sum} != 1.0"
        assert abs(d["deal_score"] - 0.5) < 1e-12
    print(
        f"[PASS] SelfPlay Gate 2: Mirror symmetry exact (64 paired deals = 128 games, "
        f"WR={res['winrate_a']:.4f}, s0+s1==1.0 on all 64 deals, cap_rate={res['cap_rate']:.2%})."
    )


# =============================================================================
# SELF-PLAY GATE 3: PPO Ratio Unity on SelfPlayVecEnv + PuffeRL
# =============================================================================

def test_selfplay_ppo_ratio_unity(ckpt_path: Path) -> None:
    torch.manual_seed(42)
    pool = _make_pool(ckpt_path)

    def env_creator(**kwargs):
        return SelfPlayVecEnv(
            num_envs=16,
            pool=pool,
            seat_mode="balanced",
            opp_stochastic_frac=0.5,
            opp_temperature=0.5,
            log_interval=1000,
            device="cpu",
            **kwargs,
        )

    vecenv = pufferlib.vector.make(
        env_creator,
        num_envs=1,
        seed=42,
        backend=pufferlib.vector.Serial,
    )
    policy, _ = load_wrapped_policy(ckpt_path, obs_dim=OBS_DIM, device="cpu")
    policy.train()

    with tempfile.TemporaryDirectory() as tmpdir:
        train_cfg = dict(
            env="splendor_selfplay",
            device="cpu",
            use_rnn=False,
            batch_size=512,
            minibatch_size=128,
            max_minibatch_size=512,
            bptt_horizon=32,
            total_timesteps=512,
            data_dir=tmpdir,
            checkpoint_interval=100,
            seed=42,
            torch_deterministic=True,
            cpu_offload=False,
            compile=False,
            compile_mode="default",
            compile_fullgraph=False,
            optimizer="adam",
            learning_rate=1.5e-4,
            adam_beta1=0.9,
            adam_beta2=0.999,
            adam_eps=1e-5,
            gamma=0.995,
            gae_lambda=0.95,
            update_epochs=1,
            clip_coef=0.2,
            vf_clip_coef=0.2,
            vf_coef=0.5,
            ent_coef=0.005,
            max_grad_norm=0.5,
            vtrace_rho_clip=1.0,
            vtrace_c_clip=1.0,
            prio_alpha=0.0,
            prio_beta0=1.0,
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
        f"[PASS] SelfPlay Gate 3: PPO ratio unity verified on SelfPlayVecEnv + PuffeRL "
        f"(max|ratio-1|={res['max_abs_err']:.2e}, n={res['num_samples']}, 100% legal)."
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _make_official_ckpt(Path(tmpdir))
        test_single_learner_seat_64_lanes(ckpt_path)
        test_simultaneous_opponent_reply_loss_and_discard(ckpt_path)
        test_mirror_symmetry(ckpt_path)
        test_selfplay_ppo_ratio_unity(ckpt_path)
    print("\n=== ALL SELF-PLAY VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
