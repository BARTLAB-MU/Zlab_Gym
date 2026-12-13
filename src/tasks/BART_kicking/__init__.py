"""Register the BART Z01 short-kick training curriculum."""

from mjlab.tasks.registry import register_mjlab_task

from .agent_cfg import KickingRunner, make_agent_cfg
from .env_cfg import make_env_cfg

for _stage, _task_id in (
    ("tracking", "Z01-BART-Kicking-Tracking"),
    ("contact", "Z01-BART-Kicking-Contact"),
    ("adaptive", "Z01-BART-Kicking-Adaptive"),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_env_cfg(_stage),
        play_env_cfg=make_env_cfg(_stage, play=True),
        rl_cfg=make_agent_cfg(_stage),
        runner_cls=KickingRunner,
    )
