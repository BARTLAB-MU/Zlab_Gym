"""Three motion-guided kicking stages for Z01_std_add_head."""

from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from src.tasks.tracking.config.z01_std_add_head.env_cfgs import (
    z01_std_add_head_flat_tracking_env_cfg,
)

from .mdp import terms
from .mdp.ball import BALL_GEOM, BALL_RADIUS, ball_asset
from .mdp.motion import KickMotionCfg
from .mdp.shot import OTHER_CONTACT, ShotCfg, ball_observation, foot_contact_name

Stage = Literal["tracking", "contact", "adaptive"]


def make_env_cfg(stage: Stage, play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = z01_std_add_head_flat_tracking_env_cfg(play=play)
    cfg.episode_length_s = 30.0  # Upper bound; each clip has its own shorter horizon.
    cfg.is_finite_horizon = True
    cfg.terminations["time_out"] = TerminationTermCfg(
        func=terms.time_out, time_out=True, params={"recovery_s": 0.60 if stage == "tracking" else 5.0},
    )
    # Keep the robot and floor consistent across stages so the curriculum
    # changes the shot, while preserving the Z01's passive neck lock.
    cfg.events = {
        name: cfg.events[name]
        for name in ("head_joint_lock", "head_joint_damping", "foot_friction")
    }
    cfg.events["foot_friction"].params["ranges"] = (0.8, 0.8)
    cfg.viewer.distance = 4.2

    motion = KickMotionCfg(**vars(cfg.commands["motion"]))
    motion.sampling_mode = "start"
    motion.joint_position_range = (0.0, 0.0) if play else (-0.015, 0.015)
    # Use reference frames in play so the ghost does not duplicate the ball.
    motion.debug_vis = play
    motion.viz.mode = "frames"
    cfg.commands["motion"] = motion
    for group in cfg.observations.values():
        group.terms["kick_phase"] = ObservationTermCfg(func=terms.kick_phase)
        # Reserve the same channels in stage 1 for strict actor transfer.
        group.terms["ball"] = ObservationTermCfg(func=ball_observation)
    cfg.rewards["fall"] = RewardTermCfg(func=terms.robot_failed, weight=-2.0)

    if stage == "tracking":
        cfg.rewards["motion_foot_pos"] = RewardTermCfg(
            func=terms.foot_tracking,
            weight=2.0,
            params={"std": 0.10, "phase_std_s": 0.65},
        )
        cfg.rewards["action_acc_l2"].weight = -0.03
        return cfg

    cfg.scene.env_spacing = 5.0
    cfg.scene.entities["ball"] = ball_asset(BALL_RADIUS, 0.32, 0.008)
    cfg.sim.nconmax = 60
    cfg.sim.njmax = 400
    ball_match = ContactMatch(mode="geom", pattern=BALL_GEOM, entity="ball")
    contact_patterns = {
        foot_contact_name("left"): r"left_foot[1-7]_collision",
        foot_contact_name("right"): r"right_foot[1-7]_collision",
        OTHER_CONTACT: r"(?!(?:left|right)_foot[1-7]_collision$).*_collision",
    }
    cfg.scene.sensors = (cfg.scene.sensors or ()) + tuple(
        ContactSensorCfg(
            name=name,
            primary=ContactMatch(mode="geom", pattern=pattern, entity="robot"),
            secondary=ball_match,
            fields=("force",),
            reduce="maxforce",
            history_length=cfg.decimation,
        )
        for name, pattern in contact_patterns.items()
    )

    adaptive = stage == "adaptive"
    cfg.commands["shot"] = ShotCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=play,
        distance_jitter=0.30 if adaptive else 0.0,
        angle_jitter_deg=10.0 if adaptive else 0.0,
        placement_jitter_xy=(0.08, 0.06) if adaptive else (0.0, 0.0),
        curriculum_steps=60_000 if adaptive and not play else 0,
    )
    if adaptive and not play:
        cfg.events["ball_rolling_friction"] = EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("ball", geom_names=(BALL_GEOM,)),
                "ranges": (0.007, 0.009),
                "axes": [2],
            },
        )

    for name, reward in cfg.rewards.items():
        if name.startswith("motion_"):
            reward.weight *= 0.45 if adaptive else 0.80
    cfg.rewards["toe_approach"] = RewardTermCfg(func=terms.toe_approach, weight=1.5 if adaptive else 3.0)
    cfg.rewards["ball_loft"] = RewardTermCfg(func=terms.ball_loft, weight=-3.0)
    for name, weight in (
        ("first_touch", 0.5 if adaptive else 1.2),
        ("progress", 3.5 if adaptive else 2.5),
        ("overshoot", -4.0),
        ("foul", -2.0),
        ("success", 5.0 if adaptive else 3.0),
    ):
        cfg.rewards[f"shot_{name}"] = RewardTermCfg(
            func=terms.shot_event, weight=weight, params={"name": name},
        )
    return cfg
