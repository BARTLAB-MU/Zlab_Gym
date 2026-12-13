"""MuJoCo ball asset for a short rolling kick on flat ground."""

from functools import partial

import mujoco
from mjlab.entity import EntityCfg

BALL_RADIUS = 0.10
BALL_GEOM = "shell"


def _ball_spec(radius: float, mass: float, rolling_friction: float) -> mujoco.MjSpec:
    # A free sphere, including torsional and rolling resistance. Priority makes
    # the ball material control its contacts with the default terrain and robot.
    return mujoco.MjSpec.from_string(f"""
        <mujoco model="kicking_ball">
          <worldbody>
            <body name="ball">
              <freejoint name="ball_free"/>
              <geom name="{BALL_GEOM}" type="sphere" size="{radius}" mass="{mass}"
                    rgba="0.95 0.45 0.12 1" condim="6" priority="1"
                    friction="0.55 0.005 {rolling_friction}" solref="0.018 1"/>
            </body>
          </worldbody>
        </mujoco>
    """)


def ball_asset(radius: float, mass: float, rolling_friction: float) -> EntityCfg:
    return EntityCfg(
        spec_fn=partial(_ball_spec, radius, mass, rolling_friction),
        init_state=EntityCfg.InitialStateCfg(pos=(0.60, 0.0, radius)),
    )
