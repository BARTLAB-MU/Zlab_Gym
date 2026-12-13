"""PPO configuration with compatible actor inputs across all three stages."""

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg

from src.tasks.tracking.config.z01_std_add_head.rl_cfg import (
    z01_std_add_head_tracking_ppo_runner_cfg,
)

from .env_cfg import Stage


def make_agent_cfg(stage: Stage) -> RslRlOnPolicyRunnerCfg:
    cfg = z01_std_add_head_tracking_ppo_runner_cfg()
    cfg.experiment_name = f"bart_kicking_{stage}"
    # The ball channels are zero during tracking and physically scaled in the
    # later stages. Keep their feature scale independent of stage-1 statistics.
    cfg.actor.obs_normalization = False
    cfg.clip_actions = 4.0
    cfg.algorithm.gamma = 0.995
    cfg.algorithm.learning_rate = {"tracking": 1e-3, "contact": 5e-4, "adaptive": 3e-4}[stage]
    cfg.algorithm.entropy_coef = {"tracking": 0.005, "contact": 0.003, "adaptive": 0.002}[stage]
    cfg.max_iterations = {"tracking": 6000, "contact": 4000, "adaptive": 6000}[stage]
    cfg.save_interval = 250
    return cfg


class KickingRunner(MjlabOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        if "shot" not in env.unwrapped.command_manager.active_terms:
            # Stage 1 learns with zero ball inputs. Keep their columns at zero
            # so the transferred actor initially reproduces its tracking policy.
            manager = env.unwrapped.observation_manager
            ball_idx = manager.active_terms["actor"].index("ball")
            (ball_dim,) = manager.group_obs_term_dim["actor"][ball_idx]
            with torch.no_grad():
                self.alg.get_policy().mlp[0].weight[:, -ball_dim:].zero_()

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # A randomized episode age would skip the mocap wind-up without updating
        # the initial physical pose. Start every environment at clip frame zero.
        super().learn(num_learning_iterations, init_at_random_ep_len=False)
