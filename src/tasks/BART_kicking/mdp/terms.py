"""Reward, timing, and curriculum functions registered by the environment."""

from math import ceil

import torch

from .ball import BALL_RADIUS


def time_out(env, recovery_s: float) -> torch.Tensor:
    motion = env.command_manager.get_term("motion")
    horizon = motion.last_frame + ceil(recovery_s / env.step_dt)
    return env.episode_length_buf >= min(horizon, env.max_episode_length)


def kick_phase(env) -> torch.Tensor:
    motion = env.command_manager.get_term("motion")
    return motion.time_to_impact[:, None].clamp(-2.0, 2.0)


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
