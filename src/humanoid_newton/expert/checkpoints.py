"""Stage evidence and repair in one paused, live TaskEnv instance.

Files are inspectable checkpoints, not standalone controller restart images.
Neither retry nor waiting rewrites physics or controller state. An operator
can retry the current operation from its measured state or abort the episode.
"""
import json
from pathlib import Path
import time

import numpy as np

from humanoid_newton.collect.recorder import write_json
from humanoid_newton.env.task_env import ExpertFailure


class StageCheckpoints:
    def __init__(self, env, directory, *, repair=False):
        self.env, self.directory, self.repair = env, Path(directory), bool(repair)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.segments = []

    def save(self, folder, name):
        scene, robot = self.env.scene, self.env.robot
        np.savez_compressed(folder/(name+'.npz'), **{
            key: scene.host(key).copy() for key in ('joint_q', 'joint_qd', 'body_q', 'body_qd')})
        state = dict(physics_step=scene.physics_step, sim_time_s=scene.sim_time_s,
                     stage=self.env.stage, held_command=robot.held_command(),
                     hand_command=robot.hand_cmd(), hand_state=robot.hand_state(),
                     state_file=name+'.npz', standalone_restart_supported=False,
                     continuation='Same live controller, actuator and solver; no state reset.')
        write_json(folder/(name+'.json'), state)
        return state

    def run(self, name, operation, record, *, initial_settings=None):
        folder = self.directory/f'{len(self.segments):03d}_{name}'
        folder.mkdir(exist_ok=False)
        segment = dict(name=name, status='running', attempts=[], start=self.save(folder, 'start'))
        self.segments.append(segment)
        settings = dict(initial_settings or {})
        while True:
            number = len(segment['attempts'])
            attempt = dict(index=number, settings=settings.copy(), start=self.save(folder, f'{number:02d}_start'))
            segment['attempts'].append(attempt)
            try:
                result = operation(settings)
            except ExpertFailure as error:
                attempt.update(status='needs_repair', error=str(error),
                               end=self.save(folder, f'{number:02d}_end'))
                write_json(folder/f'{number:02d}_record.json', record)
                segment['status'] = 'needs_repair'
                write_json(self.directory/'segments.json', self.segments)
                if not self.repair:
                    raise
                request = folder/f'repair_{number:02d}.json'
                write_json(folder/'waiting.json', dict(error=str(error), command_file=str(request),
                           physics_paused=True, prefix_replayed=False, commands=['retry', 'abort']))
                print(f'STAGE_REPAIR {name}: {request}', flush=True)
                # The existing lockstep heartbeat preserves the live controller.
                while not request.exists():
                    time.sleep(.5)
                command = json.loads(request.read_text())
                if command.get('action') == 'abort':
                    raise
                if command.get('action') != 'retry' or not isinstance(command.get('overrides', {}), dict):
                    raise ValueError('Stage repair requires retry/abort and dictionary overrides')
                settings.update(command.get('overrides', {}))
                (folder/'waiting.json').unlink()
                segment['status'] = 'running'
                continue
            attempt.update(status='completed', end=self.save(folder, f'{number:02d}_end'))
            segment.update(status='completed', end=attempt['end'])
            write_json(folder/f'{number:02d}_record.json', record)
            write_json(self.directory/'segments.json', self.segments)
            print(f'STAGE_COMPLETE {name} at {self.env.scene.sim_time_s:.2f}s', flush=True)
            return result
