"""PufferLib 3.0.0 Ocean environment wrapper for 2-player Splendor-Standard-Lite."""

from __future__ import annotations

from typing import Sequence

import gymnasium
import numpy as np
import pufferlib

from . import binding

OPPONENT_MAP = {
    "random": 0,
    "greedy": 1,
    "mcts": 2,
    "noble": 3,
    "midrow": 4,
    "toprow": 5,
    "external": 6,
}

SEAT_MODE_MAP = {
    "balanced": 0,
    "seat0": 1,
    "seat1": 2,
}


OBS_DIM = 337
NUM_ACTIONS = 76
OBS_META_START = 249
OBS_IS_PLAYER_2_IDX = 260
OBS_LEGAL_MASK_START = 261
MASK_SLICE = slice(-NUM_ACTIONS, None)


class SplendorEnv(pufferlib.PufferEnv):
    OBS_DIM = OBS_DIM
    NUM_ACTIONS = NUM_ACTIONS
    OBS_META_START = OBS_META_START
    OBS_IS_PLAYER_2_IDX = OBS_IS_PLAYER_2_IDX
    OBS_LEGAL_MASK_START = OBS_LEGAL_MASK_START
    MASK_SLICE = MASK_SLICE

    def __init__(
        self,
        num_envs: int = 1,
        opponent: str = "greedy",
        seat_mode: str = "balanced",
        log_interval: int = 128,
        render_mode=None,
        buf=None,
        seed: int = 0,
        auto_reset: bool = True,
        mcts_sims: int = 64,
    ):
        if opponent not in OPPONENT_MAP:
            raise ValueError(f"opponent must be one of {list(OPPONENT_MAP)}, got {opponent!r}")
        if seat_mode not in SEAT_MODE_MAP:
            raise ValueError(f"seat_mode must be one of {list(SEAT_MODE_MAP)}, got {seat_mode!r}")

        self.single_observation_space = gymnasium.spaces.Box(
            low=0.0, high=5.0, shape=(self.OBS_DIM,), dtype=np.float32
        )
        self.single_action_space = gymnasium.spaces.Discrete(self.NUM_ACTIONS)
        self.render_mode = render_mode
        self.num_agents = int(num_envs)
        self.num_envs = int(num_envs)
        self.log_interval = int(log_interval)
        self.opponent = opponent
        self.seat_mode = seat_mode
        self.auto_reset = bool(auto_reset)
        self.mcts_sims = int(mcts_sims)
        if not (1 <= self.mcts_sims <= 4096):
            raise ValueError(f"mcts_sims must be in [1, 4096], got {mcts_sims}")
        self.tick = 0

        super().__init__(buf)
        if self.observations.shape != (self.num_envs, self.OBS_DIM) or self.observations.dtype != np.float32:
            raise ValueError(
                f"Expected observations shape {(self.num_envs, self.OBS_DIM)} float32, "
                f"got {self.observations.shape} {self.observations.dtype}"
            )
        self.c_envs = binding.vec_init(
            self.observations,
            self.actions,
            self.rewards,
            self.terminals,
            self.truncations,
            self.num_envs,
            int(seed),
            opponent=OPPONENT_MAP[opponent],
            seat_mode=SEAT_MODE_MAP[seat_mode],
            auto_reset=1 if self.auto_reset else 0,
            mcts_sims=self.mcts_sims,
        )

    def reset(self, seed: int = 0):
        if seed is None:
            seed = 0
        binding.vec_reset_seed(self.c_envs, int(seed))
        self.tick = 0
        return self.observations, []

    def reset_deals(
        self,
        deal_seeds: Sequence[int] | np.ndarray,
        seats: Sequence[int] | np.ndarray | None = None,
    ):
        deals_list = [int(x) for x in deal_seeds]
        seats_list = None if seats is None else [int(x) for x in seats]
        binding.vec_reset_deals(self.c_envs, deals_list, seats_list)
        self.tick = 0
        return self.observations, []

    def step(self, actions):
        self.tick += 1
        self.actions[:] = actions
        binding.vec_step(self.c_envs)

        info = []
        if self.log_interval > 0 and self.tick % self.log_interval == 0:
            log_dict = binding.vec_log(self.c_envs)
            if log_dict:
                info.append(log_dict)

        return (
            self.observations,
            self.rewards,
            self.terminals,
            self.truncations,
            info,
        )

    def get_state(self, env_id: int = 0) -> dict:
        return binding.vec_get_state(self.c_envs, int(env_id))

    def set_state(self, state: dict, env_id: int = 0) -> np.ndarray:
        binding.vec_set_state(self.c_envs, int(env_id), state)
        return self.observations[int(env_id)]

    def get_last_episode_info(self, env_id: int = 0) -> dict:
        return binding.vec_get_last_info(self.c_envs, int(env_id))

    def set_trace(self, enabled: bool, env_id: int = 0) -> None:
        binding.vec_set_trace(self.c_envs, int(env_id), bool(enabled))

    def get_trace(self, env_id: int = 0) -> list[dict]:
        return binding.vec_get_trace(self.c_envs, int(env_id))

    def step_masked(self, actions, active_mask):
        mask_u8 = np.ascontiguousarray(active_mask, dtype=np.uint8)
        if mask_u8.shape != (self.num_envs,):
            raise ValueError(f"active_mask must have shape {(self.num_envs,)}, got {mask_u8.shape}")
        self.actions[:] = actions
        binding.vec_step_masked(self.c_envs, mask_u8)
        return (
            self.observations,
            self.rewards,
            self.terminals,
            self.truncations,
            [],
        )

    def get_turn_info(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return binding.vec_get_turn_info(self.c_envs)

    def reset_lanes(
        self,
        reset_mask,
        deal_seeds: Sequence[int] | np.ndarray | None = None,
        seats: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        mask_u8 = np.ascontiguousarray(reset_mask, dtype=np.uint8)
        deals_list = None if deal_seeds is None else [int(x) for x in deal_seeds]
        seats_list = None if seats is None else [int(x) for x in seats]
        binding.vec_reset_lanes(self.c_envs, mask_u8, deals_list, seats_list)
        return self.observations

    def flush_log(self) -> dict:
        return binding.vec_log(self.c_envs)

    def mcts_action(
        self,
        env_id: int = 0,
        mcts_sims: int | None = None,
        mcts_seed: int | None = None,
    ) -> int:
        sims = self.mcts_sims if mcts_sims is None else int(mcts_sims)
        if not (1 <= sims <= 4096):
            raise ValueError(f"mcts_sims must be in [1, 4096], got {sims}")
        seed_arg = None if mcts_seed is None else int(mcts_seed)
        return int(binding.vec_mcts_action(self.c_envs, int(env_id), sims, seed_arg))

    def render(self):
        binding.vec_render(self.c_envs, 0)

    def close(self):
        if getattr(self, "c_envs", None) is not None:
            binding.vec_close(self.c_envs)
            self.c_envs = None
