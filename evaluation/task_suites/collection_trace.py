"""Check command/state clocks before counting a native rollout as valid."""
import json
from pathlib import Path


def validate(output):
    from humanoid_newton.rendering.episode_render import check_frame_clock,EpisodeRenderError
    output=Path(output)
    metadata=json.loads((output/'episode/metadata.json').read_text())
    def rows(name):
        with (output/name).open() as stream:
            return [json.loads(line) for line in stream if line.strip()]
    states=rows('episode/states.jsonl')
    actions=rows('actions.jsonl')
    if metadata['frame_fps']!=50 or len(states)!=len(actions)+1:
        raise ValueError('Native 50 Hz trace requires one terminal state after the last command')
    try:
        check_frame_clock(states,50,metadata['dt_s'])
    except EpisodeRenderError as exc:
        raise ValueError(str(exc)) from exc
    steps=round(1/(50*metadata['dt_s']))
    for i,(action,state) in enumerate(zip(actions,states)):
        if action['frame']!=i or action['physics_step']!=state['physics_step']:
            raise ValueError('Action does not share its pre-command state physics step')
        if states[i+1]['physics_step']-state['physics_step']!=steps:
            raise ValueError('A native command did not advance exactly 20 ms of physics')
    return dict(passed=True,frame_fps=50,action_rows=len(actions),state_rows=len(states),
                alignment='action[i] shares state[i]; state[i+1] is 20 ms later',trimmed=False)
