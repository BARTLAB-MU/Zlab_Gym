"""Single-shot Z01 motion reference and clip-relative ball placement."""

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Literal

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, yaw_quat

from src.tasks.tracking.mdp.commands import (
    HeadAgnosticMotionCommand,
    HeadAgnosticMotionCommandCfg,
)

from .ball import BALL_RADIUS

# Front endpoint of the central foot capsule in the ankle roll frame.
TOE_OFFSET = (0.143, 0.0, -0.0245)
TOE_RADIUS = 0.01


@dataclass(kw_only=True)
class KickMotionCfg(HeadAgnosticMotionCommandCfg):
    kick_side: Literal["left", "right"] = "right"
    """Swing-foot side in the reference clip, 'right' or 'left'."""
    impact_frame: int | None = None
    """Zero-based contact frame. By default, use the fastest low forward swing."""
    ball_xy: tuple[float, float] | None = None
    """Optional ball centre in metres from the initial torso XY, in its yaw frame."""

    def build(self, env):
        return KickMotion(self, env)


class KickMotion(HeadAgnosticMotionCommand):
    cfg: KickMotionCfg

    def __init__(self, cfg: KickMotionCfg, env):
        with np.load(cfg.motion_file) as clip:
            if "fps" in clip and not isclose(float(clip["fps"].item()), 1 / env.step_dt):
                raise ValueError(
                    f"BART kicking requires a motion clip at the {1 / env.step_dt:g} Hz policy rate."
                )
        super().__init__(cfg, env)
        if cfg.kick_side not in ("left", "right"):
            raise ValueError("kick_side must be 'left' or 'right'.")
        if cfg.sampling_mode != "start":
            raise ValueError("BART kicking must start from frame zero on every reset.")
        self.last_frame = self.motion.time_step_total - 1
        if self.last_frame < 2:
            raise ValueError("The kicking reference needs at least three frames.")

        self.foot_body = f"{cfg.kick_side}_ankle_roll_link"
        motion_foot = cfg.body_names.index(self.foot_body)
        self.robot_foot = self.robot.body_names.index(self.foot_body)
        self.toe_offset = self.motion.body_pos_w.new_tensor(TOE_OFFSET)
        foot_quat = self.motion.body_quat_w[:, motion_foot]
        toes = self.motion.body_pos_w[:, motion_foot] + quat_apply(
            foot_quat, self.toe_offset.expand(foot_quat.shape[0], -1)
        )
        self.start_pos = self.motion.body_pos_w[0, self.motion_anchor_body_index]
        self.start_heading = yaw_quat(self.motion.body_quat_w[0, self.motion_anchor_body_index])
        forward = quat_apply(self.start_heading, toes.new_tensor((1.0, 0.0, 0.0)))

        if cfg.impact_frame is None:
            forward_speed = ((toes[2:] - toes[:-2]) @ forward) / (2 * env.step_dt)
            low_toe = (toes[1:-1, 2] - BALL_RADIUS).abs() < BALL_RADIUS + TOE_RADIUS
            scores = forward_speed.masked_fill(~low_toe, -torch.inf)
            if scores.max().item() <= 0.1:
                raise ValueError(
                    "No low forward swing detected. Set the impact frame explicitly."
                )
            self.impact_frame = int(scores.argmax().item()) + 1
        else:
            if not 0 < cfg.impact_frame < self.last_frame:
                raise ValueError(f"impact_frame must be between 1 and {self.last_frame - 1}.")
            self.impact_frame = cfg.impact_frame

        if cfg.ball_xy is None:
            toe = toes[self.impact_frame]
            dz = toe[2] - BALL_RADIUS
            separation = ((BALL_RADIUS + TOE_RADIUS) ** 2 - dz.square()).clamp_min(0).sqrt()
            self.nominal_ball_xy = (toe + separation * forward)[:2]
        else:
            if not all(isfinite(x) for x in cfg.ball_xy):
                raise ValueError("ball_xy must contain finite coordinates.")
            local = toes.new_tensor((*cfg.ball_xy, 0.0))
            self.nominal_ball_xy = (self.start_pos + quat_apply(self.start_heading, local))[:2]

        # Hold the final pose after the kick, with a stationary reference.
        for velocity in (
            self.motion.joint_vel, self.motion.body_lin_vel_w, self.motion.body_ang_vel_w
        ):
            velocity[-1].zero_()

    @property
    def command(self) -> torch.Tensor:
        return torch.cat(
            (self.joint_pos[:, self._tracked_joint_ids], self.joint_vel[:, self._tracked_joint_ids]),
            dim=-1,
        )

    @property
    def time_to_impact(self) -> torch.Tensor:
        return (self.impact_frame - self._env.episode_length_buf) * self._env.step_dt

    @property
    def toe_pos_w(self) -> torch.Tensor:
        quat = self.robot.data.body_link_quat_w[:, self.robot_foot]
        return self.robot.data.body_link_pos_w[:, self.robot_foot] + quat_apply(
            quat, self.toe_offset.expand(self.num_envs, -1)
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self.body_pos_relative_w[env_ids] = self.body_pos_w[env_ids]
        self.body_quat_relative_w[env_ids] = self.body_quat_w[env_ids]

    def _update_command(self) -> None:
        # The parent increments the index and aligns the relative pose. Keep
        # its increment in bounds so clip completion never teleports the robot.
        self.time_steps.copy_((self._env.episode_length_buf - 1).clamp(-1, self.last_frame - 1))
        super()._update_command()
