"""Serializable agent helpers; these objects own no live robot resources."""
from copy import deepcopy


def skill_command(snapshot: dict, operation: str, request_id: str, *,
                  skill: str | None = None, arguments: dict | None = None) -> dict:
    """Return an act(snapshot) response for start/continue/status/cancel.

    Retain the original start response for an exact idempotent retry. A new
    request uses the current episode identity and measured observation step.
    """
    context = snapshot['skills']
    command = dict(op=operation, episode_id=context['episode_id'],
                   scene_generation=context['scene_generation'],
                   request_id=request_id, observed_step=snapshot['step'])
    if operation == 'start':
        command.update(skill=skill, arguments=deepcopy(arguments or {}))
    return {'skill_command': command}
