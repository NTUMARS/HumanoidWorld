"""Replay a real G1 teleop episode (SONIC streamed motion, stream_mode 1) into the simulated G1 in the eai scene.

The sim SONIC is the same binary as on the robot. After the usual planner settle, it is switched to streamed
motion (`command planner=0`) and gets one protocol-v3 `pose` packet per 20 ms policy tick, built from the
recorded rows (`real_episode_to_npz.py`): tick k uses the latest recorded row at or before 50 Hz frame
`first + k` (sample and hold, no interpolation). Each packet carries the last five ticks, as the PICO manager
sends them. Hands follow the real command path: the recorded `teleop.*_hand_joints` (same pose message, so on
the stream's time axis) give the trigger; the PICO manager's POWER_GRASP mapping (`inspire_hand_gestures.py`)
gives the INSPIRE command; the sim's fitted RH56DFX actuator model (`InspireDfxActuatorModel`) and the usual hand
PD move the fingers. `observation.inspire_*_hand_state` is the real outcome to compare with. Reuses
`gs_lab_walk.run` unchanged; only the hand PD targets are replaced while streaming.

    unshare --user --map-root-user --net bash -c 'ip link set lo up && PXR_WORK_THREAD_LIMIT=1 \
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners \
      .venv_sim/bin/python evaluation/runners/eai_real_replay.py --episode results/outputs/real_replay/ep53.npz \
          --start -2.25 -3.5 2 --output results/outputs/<dir>'
"""
import argparse
import json
from pathlib import Path
import sys
import time
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import gs_lab_walk  # noqa: E402

WALK_CONFIG_SCENE = 'eai_room_001'
WINDOW = 5


def held_frames(episode):
    """Row index used at each 50 Hz frame from the first recorded frame on (sample and hold)."""
    index = episode['smpl_frame_index'].ravel().astype(int)
    if np.any(np.diff(index) < 0):
        raise ValueError('Frame index resets inside the episode; pick a continuous one')
    frames = np.arange(index[0], index[-1]+1)
    return np.searchsorted(index, frames, side='right')-1


INSPIRE_TO_SIM = [5, 4, 3, 2, 1, 0]  # sim hand joint order -> hardware index (unitree_sdk2py_bridge)
# PICO manager POWER_GRASP endpoints, hardware order, 1 = open (gear_sonic/.../inspire_hand_gestures.py)
GRASP_OPEN = np.array([1., 1., 1., 1., 1., 0.])
GRASP_CLOSED = np.array([.5, .5, .5, .5, .5, 0.])


def hand_commands(ep, rows):
    """INSPIRE commands per replay tick, (ticks, 12): right then left, hardware order (the bridge's layout).
    The trigger is the recorded Dex3 hand pose as a fraction of its full closure."""
    full = np.abs(np.r_[ep['right_hand_joints'], ep['left_hand_joints']]).max(0)
    used = full > 1e-6
    out = []
    for side in ('right', 'left'):
        pose = np.abs(ep[f'{side}_hand_joints'][rows])
        trigger = np.clip((pose[:, used]/full[used]).mean(1), 0, 1) if used.any() else np.zeros(len(rows))
        out.append(GRASP_OPEN+trigger[:, None]*(GRASP_CLOSED-GRASP_OPEN))
    return np.hstack(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episode', required=True, type=Path, help='npz from real_episode_to_npz.py')
    p.add_argument('--start', nargs=3, type=float, required=True, metavar=('X', 'Y', 'YAW_DEG'))
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--scene', default='eai_room_fridge_001')
    p.add_argument('--hold-s', type=float, default=2., help='keep sending the last frame after the episode')
    p.add_argument('--from-s', type=float, default=0.,
                   help='stream from this time of the recording on (s); give --start the robot pose of that moment')
    p.add_argument('--port', type=int, default=15576)
    p.add_argument('--cloth', action='store_true',
                   help='garments as VBD cloth coupled to the robot (eai_cloth_runtime.py); coarse positions saved per snapshot')
    p.add_argument('--cloth-friction', type=float, default=1., help='cloth contact friction (not calibrated)')
    p.add_argument('--place', nargs=4, action='append', default=[], metavar=('NAME', 'X', 'Y', 'YAW'),
                   help='in-memory scene instance pose for this replay (e.g. where the table stood that day)')
    p.add_argument('--task', help="compose this task's scene layout (e.g. b13: desk, microwave and rice ball)")
    p.add_argument('--without', action='append', default=[], metavar='NAME',
                   help='drop this instance or fixed object (e.g. the microwave, to see where the free hand goes)')
    p.add_argument('--adapter', nargs=2, action='append', default=[], metavar=('NAME', 'USD'),
                   help='load this instance or fixed object from another USD (e.g. a joint-limit override layer)')
    p.add_argument('--set-joint', nargs=3, action='append', default=[], metavar=('NAME', 'JOINT', 'DEG'),
                   help="initial angle of an articulated prop's joint (initial_joint_deg)")
    args = p.parse_args()
    cloth = None
    if args.cloth:
        import eai_cloth_runtime
        cloth = eai_cloth_runtime.install(friction=args.cloth_friction)
    cloth_frames = {'time_s': [], 'positions': [], 'awake': []}
    ep = dict(np.load(args.episode))
    rows = held_frames(ep)
    commands = hand_commands(ep, rows)  # trigger scale from the whole episode
    first = int(round(args.from_s/.02))
    rows, commands = rows[first:], commands[first:]
    ticks = len(rows)
    status = {'episode': str(args.episode), 'recorded_rows': int(len(ep['timestamp'])), 'replay_ticks': ticks,
              'held_ticks': int(ticks-len(np.unique(rows))), 'sent': 0, 'start': args.start, 'place': args.place, 'without': args.without,
              'from_s': args.from_s,
              'grasp_ticks': {'right': int((commands[:, 0] < 1).sum()), 'left': int((commands[:, 6] < 1).sum())}}

    def window(k):
        """Packet for policy tick k: frames k-4..k (clipped to the episode)."""
        ks = [min(max(j, 0), ticks-1) for j in range(k-WINDOW+1, k+1)]
        r = rows[ks]
        joint_pos = np.zeros((WINDOW, 29))
        joint_pos[:, [23, 25, 27]] = ep['left_wrist'][r]
        joint_pos[:, [24, 26, 28]] = ep['right_wrist'][r]
        return {'smpl_pose': ep['smpl_pose'][r].astype(np.float32),
                'smpl_joints': ep['smpl_joints'][r].astype(np.float32),
                'body_quat_w': ep['body_quat_w'][r].astype(np.float32),
                'joint_pos': joint_pos, 'joint_vel': np.zeros((WINDOW, 29)),
                'frame_index': np.arange(k-WINDOW+1, k+1, dtype=np.int64)+WINDOW}  # positive, consecutive

    named = gs_lab_walk._named

    def replay_length(index, group, name, root):
        data = named(index, group, name, root)
        if group == 'scenes' and name == args.scene:
            if args.task:
                from humanoid_newton.runtime.project_catalog import load_household_task
                from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
                data = apply_task_scene_layout(data, load_household_task(args.task))
            for group in ('instances', 'fixed_objects'):
                data[group] = [item for item in data.get(group, []) if item['name'] not in args.without]
                for item in data[group]:
                    for name, usd in args.adapter:
                        if item['name'] == name:
                            item['adapter_usd'] = usd
                    for name, joint, degrees in args.set_joint:
                        if item['name'] == name:
                            item.setdefault('initial_joint_deg', {})[joint] = float(degrees)
            if args.cloth:  # the clothes episodes: the clothes task's stand, hamper and table, garments as cloth
                import eai_cloth_runtime
                data = eai_cloth_runtime.clothes_scene(data)
            # Spawn yaw through the scene, not gs_lab_walk --heading-deg: that also sets the settle stage's planner
            # facing to the world heading, which SONIC reads relative to its initial heading (the robot turned by
            # the start yaw again while settling: -90 deg became -160 deg).
            height = (data.get('robot_initial_pose') or {}).get('position', [0., 0., .793])[2]
            data['robot_initial_pose'] = {'position': [args.start[0], args.start[1], height],
                                          'rotation_deg': [0., 0., args.start[2]]}
            for item_name, x, y, yaw in args.place:
                (item,) = [i for i in data['instances'] if i['name'] == item_name]
                item['position_m'][:2] = [float(x), float(y)]
                item['rotation_deg'][2] = float(yaw)
        if group == 'scenes' and name == WALK_CONFIG_SCENE:
            for stage in data['walking_probe']['stages']:
                if stage['name'] == 'walk':
                    stage['seconds'] = ticks*.02+args.hold_s
                if stage['name'] == 'stop':
                    stage['seconds'] = 1.
            data['walking_probe']['video']['fps'] = 30  # same rate as the real videos
        return data
    gs_lab_walk._named = replay_length

    class ReplaySonic(gs_lab_walk.WalkingSonic):
        """Planner packets while settling; streamed-motion pose packets from the first walk tick on."""
        def __init__(self, task, *rest, **kwargs):
            super().__init__(task, *rest, **kwargs)
            from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import (
                INSPIRE_JOINT_RANGES, INSPIRE_SIM_KD, INSPIRE_SIM_KP, InspireDfxActuatorModel)
            self._hand = InspireDfxActuatorModel()  # real RH56DFX dead time and speed limit, on sim time
            self._obs, self._now, self._dt = None, 0., task['physics']['dt_s']
            upper = np.array([INSPIRE_JOINT_RANGES[h][1] for h in INSPIRE_TO_SIM])
            write = self.view.write_named_controls

            def write_with_hands(controls):
                # gs_lab_walk holds both hands open; while streaming, the hands follow the replayed commands
                # through the actuator model (same PD gains and torque limits as gs_lab_walk).
                if getattr(self, '_streaming', False) and self._obs is not None:
                    position = self._hand.step(self._now)
                    for side, values in (('right_hand', position[:6]), ('left_hand', position[6:])):
                        target = (1-values[INSPIRE_TO_SIM])*upper
                        torque = INSPIRE_SIM_KP*(target-self._obs[side+'_q'])-INSPIRE_SIM_KD*self._obs[side+'_dq']
                        controls.update({n: float(np.clip(v, -self.view.limits[n], self.view.limits[n]))
                                         for n, v in zip(self.view.groups[side], torque, strict=True)})
                return write(controls)
            self.view.write_named_controls = write_with_hands

        def body_commands(self, obs, step):
            self._obs, self._now = obs, step*self._dt
            if cloth is not None and step and step % round(1/(30*self._dt)) == 0:  # gs_lab_walk's snapshot steps
                manager = self.view.manager
                cloth_frames['time_s'].append(step*self._dt)
                cloth_frames['positions'].append(manager.get_state_0().particle_q.numpy().astype(np.float32))
                cloth_frames['awake'].append(manager._solver.awake())
                cloth_frames['solver'] = manager._solver
            return super().body_commands(obs, step)

        def send(self, row, velocity):
            from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
            if not getattr(self, '_streaming', False):
                if self.action['mode'] != 1:
                    return super().send(row, velocity)
                self._streaming, self._k = True, WINDOW-1
            packets = [pack_pose_message(window(min(self._k, ticks-1)), topic='pose', version=3)]
            # The manager commands the hands (DDS) in the same loop step that sends this frame.
            self._hand.command(commands[min(self._k, ticks-1)], self._now)
            if self._k < WINDOW+5:  # enter streamed motion (repeated: PUB may drop the very first message)
                packets.insert(0, build_command_message(start=True, stop=False, planner=False))
            with self.lock:
                for packet in packets:
                    self.socket.send(packet)
                # No heartbeat resend: a repeated pose window makes SONIC force a catch-up, which restarts
                # playback at frame 0 and resets its heading (656 times in the first ep53 replay). Lockstep
                # pauses SONIC with physics, so no lease needs refreshing here.
                self.packet, self.last_sent = None, time.monotonic()
            status['sent'] += 1
            self._k += 1
            time.sleep(.002)

    gs_lab_walk.WalkingSonic = ReplaySonic
    run_args = types.SimpleNamespace(robot_variant='current', scene=args.scene, walk_config_scene=WALK_CONFIG_SCENE,
                                     cuda_graph=False, contacts='config', spawn_xy=args.start[:2],
                                     heading_deg=None, output=args.output, port=args.port)
    try:
        gs_lab_walk.run(run_args)
    finally:
        metadata_path = args.output/'metadata.json'
        if args.task and metadata_path.exists():  # eai_route_walk_render.py composes this task's layout
            metadata = json.loads(metadata_path.read_text())
            metadata['task_layout'] = args.task
            metadata_path.write_text(json.dumps(metadata, indent=2))
        result_path = args.output/'result.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            status.update({k: result.get(k) for k in ('status', 'error', 'maximum_root_tilt_deg',
                                                       'minimum_root_height_above_floor')})
            status['stages'] = result.get('stages')
        if cloth is not None and cloth_frames['positions']:
            c = cloth['cloths']
            # coarse physics mesh per garment k (garment_coarse.CoarseGarment fields), for the display rebuild
            coarse = {f'{name}{k}': getattr(cg, name) for k, cg in enumerate(c.coarse)
                      for name in ('cluster', 'faces', 'triangle', 'weights', 'offset', 'pins')}
            np.savez_compressed(args.output/'cloth_states.npz', time_s=np.array(cloth_frames['time_s']),
                                positions=np.stack(cloth_frames['positions']), awake=np.array(cloth_frames['awake']),
                                ranges=np.array(c.ranges)-c.start, names=np.array([g.name for g in c.garments]), **coarse)
            # hand-cloth contact parts and opposition per check (eai_cloth_runtime.ClothSolver._enclosed)
            (args.output/'cloth_contacts.json').write_text(json.dumps(cloth_frames['solver'].contact_log))
            status['cloth'] = {'frames': len(cloth_frames['time_s']), 'awake_frames': int(np.sum(cloth_frames['awake'])),
                               'friction': args.cloth_friction, 'events': cloth_frames['solver'].events,
                               'setting': {k: getattr(c, k) for k in ('coarse_vertices', 'iterations', 'self_contact',
                                                                      'full_surface_contact')}}
        # renderer compatibility (eai_route_walk_render.py reads route_walk.json)
        status.update({'trace': [], 'waypoints': [[0., 0.]]})
        (args.output/'route_walk.json').write_text(json.dumps(status, indent=2))
        print(json.dumps({k: v for k, v in status.items() if k not in ('trace', 'stages')}, indent=2))


if __name__ == '__main__':
    main()
