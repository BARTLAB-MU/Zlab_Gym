"""Per-environment assignment and scoring of one soft kick."""

from dataclasses import dataclass
from math import ceil, radians

import torch
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from .ball import BALL_RADIUS
from .motion import KickMotion

OTHER_CONTACT = "other_robot_to_ball"


def foot_contact_name(side: str) -> str:
    return f"{side}_foot_to_ball"


@dataclass(kw_only=True)
class ShotCfg(CommandTermCfg):
    target_distance: float = 2.50
    distance_jitter: float = 0.0
    angle_jitter_deg: float = 0.0
    placement_jitter_xy: tuple[float, float] = (0.0, 0.0)
    curriculum_steps: int = 0
    """Control steps over which to expand spawn and target ranges, applied on reset."""
    kick_window_s: float = 0.30
    distance_band: tuple[float, float] = (2.0, 3.0)
    lateral_tolerance: float = 0.35
    settle_speed: float = 0.10
    settle_hold_s: float = 0.30
    max_contact_s: float = 0.18

    def build(self, env):
        return Shot(self, env)


class Shot(CommandTerm):
    cfg: ShotCfg

    def __init__(self, cfg: ShotCfg, env):
        super().__init__(cfg, env)
        lo, hi = cfg.distance_band
        target_min = cfg.target_distance - cfg.distance_jitter
        target_max = cfg.target_distance + cfg.distance_jitter
        if not 0 < lo <= target_min <= target_max <= hi:
            raise ValueError("The entire sampled target range must lie inside distance_band.")
        self.ball = env.scene["ball"]
        origins = env.scene.env_origins
        self.start_w = torch.zeros_like(origins)
        self.goal_w = torch.zeros_like(origins)
        self.direction_w = torch.zeros_like(origins)
        self.direction_w[:, 0] = 1.0
        self.target_distance = origins.new_full((self.num_envs,), cfg.target_distance)
        self.valid_kick = torch.zeros_like(self.target_distance, dtype=torch.bool)
        self.fouled = torch.zeros_like(self.valid_kick)
        self.contact_steps = torch.zeros_like(self.target_distance, dtype=torch.long)
        self.contact_gap = torch.zeros_like(self.contact_steps)
        self.still_steps = torch.zeros_like(self.contact_steps)
        self.peak_distance = torch.zeros_like(self.target_distance)
        self.potential = torch.zeros_like(self.target_distance)
        self.events = {
            key: torch.zeros_like(self.target_distance)
            for key in ("first_touch", "progress", "overshoot", "foul", "success")
        }
        self.metrics = {
            key: torch.zeros_like(self.target_distance)
            for key in (
                "valid_kick", "foul", "success", "forward_m", "lateral_m",
                "peak_distance_m", "speed_mps",
            )
        }
        self.scored_step = -1

    @property
    def command(self) -> torch.Tensor:
        return self.goal_w

    @property
    def motion(self) -> KickMotion:
        return self._env.command_manager.get_term("motion")

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        motion = self.motion
        ramp = self.cfg.curriculum_steps
        difficulty = min(1.0, self._env.common_step_counter / ramp) if ramp > 0 else 1.0
        origins = self._env.scene.env_origins[env_ids]
        u = origins.new_empty((len(env_ids), 4)).uniform_(-1.0, 1.0)
        offset = torch.zeros_like(origins)
        offset[:, :2] = difficulty * u[:, :2] * origins.new_tensor(self.cfg.placement_jitter_xy)
        self.start_w[env_ids, :2] = (
            origins[:, :2] + motion.nominal_ball_xy
            + quat_apply(motion.start_heading.expand(len(env_ids), -1), offset)[:, :2]
        )
        self.start_w[env_ids, 2] = origins[:, 2] + BALL_RADIUS
        yaw = difficulty * radians(self.cfg.angle_jitter_deg) * u[:, 2]
        heading = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), dim=-1)
        self.direction_w[env_ids] = quat_apply(motion.start_heading.expand(len(env_ids), -1), heading)
        target = self.cfg.target_distance + difficulty * self.cfg.distance_jitter * u[:, 3]
        self.target_distance[env_ids] = target
        self.goal_w[env_ids] = self.start_w[env_ids] + target[:, None] * self.direction_w[env_ids]

        state = origins.new_zeros((len(env_ids), 13))
        state[:, :3] = self.start_w[env_ids]
        state[:, 3] = 1.0
        self.ball.write_root_state_to_sim(state, env_ids=env_ids)
        self.valid_kick[env_ids] = False
        self.fouled[env_ids] = False
        self.contact_steps[env_ids] = 0
        self.contact_gap[env_ids] = 0
        self.still_steps[env_ids] = 0
        self.peak_distance[env_ids] = 0.0
        self.potential[env_ids] = 0.0

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        # Scoring runs before the environment resets, with terminal physics intact.
        pass

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        ramp = self.cfg.curriculum_steps
        extras["curriculum"] = min(1.0, self._env.common_step_counter / ramp) if ramp > 0 else 1.0
        return extras

    def _touch(self, sensor_name: str) -> torch.Tensor:
        history = self._env.scene[sensor_name].data.force_history
        assert history is not None
        # Keep transient collisions from any substep of the last control step.
        return (history.square().sum(dim=-1) > 0.20**2).any(dim=(1, 2))

    def score_step(self) -> None:
        env = self._env
        if self.scored_step == env.common_step_counter:
            return
        self.scored_step = env.common_step_counter

        side = self.motion.cfg.kick_side
        other_side = "left" if side == "right" else "right"
        foot = self._touch(foot_contact_name(side))
        other = self._touch(foot_contact_name(other_side)) | self._touch(OTHER_CONTACT)
        first_touch = foot & (self.contact_steps == 0)
        in_window = self.motion.time_to_impact.abs() <= self.cfg.kick_window_s
        second_touch = foot & ~first_touch & (self.contact_gap >= ceil(0.06 / env.step_dt))
        self.contact_steps += foot
        self.contact_gap.copy_(torch.where(foot, 0, self.contact_gap + 1))
        foul = other | second_touch | (first_touch & ~in_window)
        foul |= self.contact_steps > ceil(self.cfg.max_contact_s / env.step_dt)
        new_foul = foul & ~self.fouled
        self.fouled |= foul
        accepted_touch = first_touch & in_window & ~self.fouled
        self.valid_kick |= accepted_touch

        delta = self.ball.data.root_link_pos_w - self.start_w
        forward = (delta * self.direction_w).sum(dim=-1)
        lateral = delta[:, 1] * self.direction_w[:, 0] - delta[:, 0] * self.direction_w[:, 1]
        distance = delta[:, :2].norm(dim=-1)
        speed = self.ball.data.root_link_lin_vel_w.norm(dim=-1)
        lo, hi = self.cfg.distance_band
        previous_overshoot = (self.peak_distance - hi).relu()
        self.peak_distance.copy_(torch.maximum(self.peak_distance, distance))
        overshoot = (self.peak_distance - hi).relu() - previous_overshoot

        active = self.valid_kick & ~self.fouled
        position_error = ((self.target_distance - forward) / 0.80).square() + (lateral / 0.45).square()
        potential = torch.exp(-0.5 * position_error) * active
        # Subtract the value at spawn on first touch, so merely touching is
        # scored only by the explicit first-touch bonus.
        baseline = torch.exp(-0.5 * (self.target_distance / 0.80).square())
        progress = potential - self.potential - baseline * accepted_touch
        self.potential.copy_(potential)

        still = (speed <= self.cfg.settle_speed) & (delta[:, 2].abs() <= 0.035)
        self.still_steps.copy_(torch.where(still, self.still_steps + 1, 0))
        success = (
            active & (forward > 0) & (distance >= lo) & (self.peak_distance <= hi)
            & (lateral.abs() <= self.cfg.lateral_tolerance)
            & (self.still_steps >= ceil(self.cfg.settle_hold_s / env.step_dt))
            & env.termination_manager.time_outs & ~env.termination_manager.terminated
        )

        self.events["first_touch"].copy_(accepted_touch)
        self.events["progress"].copy_(progress)
        self.events["overshoot"].copy_(overshoot)
        self.events["foul"].copy_(new_foul)
        self.events["success"].copy_(success)
        self.metrics["valid_kick"].copy_(self.valid_kick)
        self.metrics["foul"].copy_(self.fouled)
        self.metrics["success"].copy_(success)
        self.metrics["forward_m"].copy_(forward)
        self.metrics["lateral_m"].copy_(lateral.abs())
        self.metrics["peak_distance_m"].copy_(self.peak_distance)
        self.metrics["speed_mps"].copy_(speed)

    def _debug_vis_impl(self, visualizer) -> None:
        for env_idx in visualizer.get_env_indices(self.num_envs):
            visualizer.add_sphere(self.goal_w[env_idx].detach().cpu(), 0.065,
                                  (0.20, 0.90, 0.35, 0.85), label="Ball target")


def ball_observation(env) -> torch.Tensor:
    motion = env.command_manager.get_term("motion")
    if "shot" not in env.command_manager.active_terms:
        return motion.time_to_impact.new_zeros((env.num_envs, 9))

    shot = env.command_manager.get_term("shot")
    data = shot.ball.data
    root = motion.robot.data
    heading = yaw_quat(root.root_link_quat_w)
    # Relative positions are yaw-aligned with the robot. Ball velocity is
    # absolute world velocity expressed in that same frame.
    relative_ball = quat_apply_inverse(heading, data.root_link_pos_w - root.root_link_pos_w)
    velocity = quat_apply_inverse(heading, data.root_link_lin_vel_w) / 3.0
    goal_delta = quat_apply_inverse(heading, shot.goal_w - data.root_link_pos_w)[:, :2] / 3.0
    legal_touch = (shot.valid_kick & ~shot.fouled).float()[:, None]
    return torch.cat((relative_ball, velocity, goal_delta, legal_touch), dim=-1).clamp(-5.0, 5.0)
