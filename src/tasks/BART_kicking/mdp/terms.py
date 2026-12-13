"""Reward, timing, and curriculum functions registered by the environment."""

from math import ceil

import torch

from src.tasks.tracking.mdp.rewards import motion_relative_body_position_error_exp

from .ball import BALL_RADIUS

ANKLE_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def time_out(env, recovery_s: float) -> torch.Tensor:
    motion = env.command_manager.get_term("motion")
    horizon = motion.last_frame + ceil(recovery_s / env.step_dt)
    return env.episode_length_buf >= min(horizon, env.max_episode_length)


def kick_phase(env) -> torch.Tensor:
    motion = env.command_manager.get_term("motion")
    return motion.time_to_impact[:, None].clamp(-2.0, 2.0)


def foot_tracking(env, std: float, phase_std_s: float) -> torch.Tensor:
    """Track both ankles through the support step, swing, and landing."""
    motion = env.command_manager.get_term("motion")
    phase_s = (motion.time_steps - motion.impact_frame) * env.step_dt
    phase_weight = torch.exp(-0.5 * (phase_s / phase_std_s).square())
    position_reward = motion_relative_body_position_error_exp(
        env,
        command_name="motion",
        std=std,
        body_names=ANKLE_BODIES,
        axis_weights=(1.0, 1.0, 2.0),
    )
    return phase_weight * position_reward


def toe_approach(env) -> torch.Tensor:
    shot = env.command_manager.get_term("shot")
    shot.score_step()
    motion = shot.motion
    delta = shot.ball.data.root_link_pos_w - motion.toe_pos_w
    surface_error = (delta.norm(dim=-1) - BALL_RADIUS).abs()
    near_impact = torch.exp(-0.5 * (motion.time_to_impact / 0.13).square())
    # A toe behind the ball can kick forward. Disable approach shaping after
    # contact so following or dribbling the ball cannot accrue this reward.
    behind = (delta * shot.direction_w).sum(dim=-1) > 0
    return (
        torch.exp(-0.5 * (surface_error / 0.09).square()) * near_impact
        * behind * (shot.contact_steps == 0) * ~shot.fouled
    )


def shot_event(env, name: str) -> torch.Tensor:
    shot = env.command_manager.get_term("shot")
    shot.score_step()
    return shot.events[name].float() / env.step_dt


def ball_loft(env) -> torch.Tensor:
    shot = env.command_manager.get_term("shot")
    height = shot.ball.data.root_link_pos_w[:, 2] - shot.start_w[:, 2]
    return (height - 0.04).relu().clamp(max=1.0)


def robot_failed(env) -> torch.Tensor:
    return env.termination_manager.terminated.float() / env.step_dt
