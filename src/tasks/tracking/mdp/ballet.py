"""Ballet reference playback with a stationary final pose."""

from dataclasses import dataclass

import torch

from .commands import HeadAgnosticMotionCommand, HeadAgnosticMotionCommandCfg
from .rewards import motion_foot_separations

BALLET_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass(kw_only=True)
class BalletMotionCommandCfg(HeadAgnosticMotionCommandCfg):
  def build(self, env) -> "BalletMotionCommand":
    return BalletMotionCommand(self, env)


class BalletMotionCommand(HeadAgnosticMotionCommand):
  def __init__(self, cfg: BalletMotionCommandCfg, env) -> None:
    super().__init__(cfg, env)
    # Append a stationary copy for the hold, preserving the last recorded
    # frame's velocities and giving the motion ONNX the same terminal target.
    for name in ("joint_pos", "body_pos_w", "body_quat_w"):
      frames = getattr(self.motion, name)
      setattr(self.motion, name, torch.cat((frames, frames[-1:])))
    for name in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
      frames = getattr(self.motion, name)
      setattr(self.motion, name, torch.cat((frames, torch.zeros_like(frames[-1:]))))
    self.motion.time_step_total += 1
    for name in ("foot_separation_ref", "foot_separation_robot", "error_foot_separation"):
      self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """Keep the 27-joint reference layout used by the ballet policy."""
    if self._headless:
      return super().command
    return torch.cat(
      (
        self.joint_pos[:, self._tracked_joint_ids],
        self.joint_vel[:, self._tracked_joint_ids],
      ),
      dim=-1,
    )

  def _update_command(self):
    # The base method increments the frame and updates the aligned body targets.
    # Cap the pre-increment index so its end-of-clip resample never fires.
    self.time_steps.clamp_(max=self.motion.time_step_total - 2)
    super()._update_command()

  def _update_metrics(self):
    super()._update_metrics()
    ref, robot = motion_foot_separations(self, BALLET_FEET)
    self.metrics["foot_separation_ref"] = ref
    self.metrics["foot_separation_robot"] = robot
    self.metrics["error_foot_separation"] = (robot - ref).abs()
