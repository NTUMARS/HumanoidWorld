"""Isolated MuJoCo camera rendering of Newton snapshots; never steps physics."""

import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import uuid


def capture_worker(xml_path, snapshots, commands, ready, stop, options):
    """Own the EGL context, image publisher and episode files in one process."""
    renderer = None
    socket = context = states = None
    writers = {}
    episode = None
    count = 0
    failure = None
    def finish_recording():
        nonlocal states, episode, writers, failure
        encoder_errors = []
        for writer in writers.values():
            try:
                writer.release()
            except Exception as exc:
                encoder_errors.append(str(exc))
        if encoder_errors:
            failure = '; '.join(encoder_errors)
        writers = {}
        if states:
            states.close()
            states = None
        if episode:
            (episode / 'summary.json').write_text(json.dumps({
                'frames': count, 'error': failure, 'closed_cleanly': failure is None,
            }, indent=2))
            ready.put({'recording': False, 'episode': str(episode)})
            episode = None
        if encoder_errors:
            ready.put({'error': failure})
    try:
        from gear_sonic.utils.video import H264Writer
        import msgpack
        import mujoco
        import numpy as np
        from scipy.spatial.transform import Rotation
        import zmq
        from gear_sonic.camera.sensor_server import ImageMessageSchema
        from gear_sonic.utils.newton_sim.camera_profile import apply_profile

        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        width, height = options['width'], options['height']
        head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'head_camera')
        if head_id < 0:
            raise ValueError('MJCF has no head_camera')
        apply_profile(model, head_id, options['profile'])
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        renderer = mujoco.Renderer(model, height=height, width=width)
        external = mujoco.MjvCamera()
        external.type = mujoco.mjtCamera.mjCAMERA_FREE
        external.distance, external.azimuth, external.elevation = 3.0, 140.0, -18.0
        context = zmq.Context()
        socket = context.socket(zmq.PUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDHWM, 2)
        socket.bind(f"tcp://127.0.0.1:{options['port']}")
        metadata = {
            'format': 'newton_capture_v1', 'physics': 'newton_mujoco_warp',
            'video_codec': 'h264', 'video_encoder': 'libx264',
            'renderer': 'mujoco_egl_snapshot_only', 'nominal_fps': options['fps'],
            'width': width, 'height': height, 'rgb': 'uint8 RGB',
            'depth': ('float32 optical-axis depth in metres, npz per frame'
                      if options['depth'] else None),
            'head_camera_intrinsics': options['profile'],
            'qpos': 'source MJCF order; free quaternion wxyz',
            'qvel': 'source MJCF order; free angular velocity in local frame',
            'tau': 'last applied PD command in MJCF actuator order, not measured force',
            'joints': [model.joint(i).name for i in range(model.njnt)],
            'actuators': [model.actuator(i).name for i in range(model.nu)],
            'cameras': ['head_camera', 'third_person'],
            'sync': 'RGB/depth/qpos/qvel/tau share one Newton snapshot; JSONL timestamps authoritative',
        }
        def begin_recording(notify=True):
            nonlocal episode, states, count
            count = 0
            episode = Path(options['output'] or 'outputs/newton').expanduser().resolve() / (
                time.strftime('episode_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
            episode.mkdir(parents=True, exist_ok=False)
            if options['depth']:
                (episode / 'depth').mkdir()
            states = (episode / 'states.jsonl').open('x')
            (episode / 'metadata.json').write_text(json.dumps(metadata, indent=2))
            for name in metadata['cameras']:
                writer = H264Writer(episode / f'{name}.mp4', options['fps'], width, height)
                writers[name] = writer
            if notify:
                ready.put({'recording': True, 'episode': str(episode)})
        if options['output'] and options['auto_record']:
            begin_recording(notify=False)
        ready.put({'ready': True, 'recording': bool(states), 'episode': str(episode) if episode else None})
        last_sim_time = None
        segment = 0
        while not stop.is_set():
            while True:
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    break
                if command['record'] and states is None:
                    begin_recording()
                elif not command['record'] and states is not None:
                    finish_recording()
            try:
                snapshot = snapshots.get(timeout=0.2)
            except queue.Empty:
                continue
            q = np.asarray(snapshot.pop('newton_q'), dtype=np.float64)
            qd = np.asarray(snapshot.pop('newton_qd'), dtype=np.float64)
            qpos = q.copy()
            qpos[3:7] = q[[6, 3, 4, 5]]
            qvel = qd.copy()
            qvel[3:6] = Rotation.from_quat(q[3:7]).inv().apply(qd[3:6])
            data.qpos[:], data.qvel[:], data.time = qpos, qvel, snapshot['sim_time']
            mujoco.mj_forward(model, data)  # rendering transforms only; no mj_step
            external.lookat[:] = q[:3]
            images, depth = {}, {}
            for name, camera in [('head_camera', 'head_camera'), ('third_person', external)]:
                renderer.disable_depth_rendering()
                renderer.update_scene(data, camera=camera)
                images[name] = renderer.render().copy()
                if options['depth']:
                    renderer.enable_depth_rendering()
                    depth[name] = renderer.render().copy()
            renderer.disable_depth_rendering()
            if last_sim_time is not None and snapshot['sim_time'] < last_sim_time:
                segment += 1
            last_sim_time = snapshot['sim_time']
            head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'head_camera')
            snapshot.update(frame=count, segment=segment, qpos=qpos.tolist(), qvel=qvel.tolist(),
                            head_camera_position=data.cam_xpos[head_id].tolist(),
                            head_camera_rotation=data.cam_xmat[head_id].reshape(3, 3).tolist(),
                            third_person_lookat=external.lookat.tolist())
            message = ImageMessageSchema(
                timestamps={name: snapshot['wall_time'] for name in images}, images=images
            ).serialize()
            message['newton_state'] = snapshot
            message['head_camera_intrinsics'] = options['profile']
            try:
                socket.send(msgpack.packb(message, use_bin_type=True), flags=zmq.NOBLOCK)
            except zmq.Again:
                pass  # Preview may drop frames; disk is written from the same snapshot.
            if states:
                if failure:
                    raise RuntimeError(failure)
                for name, rgb in images.items():
                    writers[name].write(rgb)
                if options['depth']:
                    np.savez_compressed(episode / 'depth' / f'{count:06d}.npz', **depth)
                states.write(json.dumps(snapshot) + '\n')
                states.flush()
            count += 1
    except BaseException as exc:
        failure = repr(exc)
        ready.put({'error': failure})
        raise
    finally:
        finish_recording()
        if renderer is not None:
            renderer.close()
        if socket is not None:
            socket.close()
        if context is not None:
            context.term()


class NewtonCapture:
    def __init__(self, env, *, port=5555, output=None, fps=10, width=None, height=None,
                 profile_path=None, depth=False, auto_record=True):
        from gear_sonic.utils.newton_sim.camera_profile import load_profile
        profile = load_profile(profile_path or os.environ.get('NEWTON_RGB_PROFILE'), width, height)
        width, height = profile['width'], profile['height']
        if not 1 <= fps <= 60 or width <= 0 or height <= 0:
            raise ValueError('Invalid camera dimensions or FPS')
        self.env = env
        self.fps = fps
        self.last_capture = float('-inf')
        self.sequence = 0
        self.dropped = 0
        self.closed = False
        self.recording = False
        ctx = mp.get_context('spawn')
        self.snapshots, self.ready, self.stop = ctx.Queue(2), ctx.Queue(), ctx.Event()
        self.commands = ctx.Queue(4)
        options = dict(port=port, output=output, fps=fps, width=width, height=height,
                       profile=profile, depth=depth, auto_record=auto_record)
        self.process = ctx.Process(target=capture_worker,
                                   args=(str(env.xml_path), self.snapshots, self.commands, self.ready, self.stop, options))
        previous = {key: os.environ.get(key) for key in ('MUJOCO_GL', 'PYOPENGL_PLATFORM')}
        try:
            os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
            self.process.start()
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        try:
            result = self.ready.get(timeout=45)
            if result.get('error'):
                raise RuntimeError(result['error'])
            self.episode = result['episode']
            self.recording = result['recording']
            print(f"[capture] ready tcp://127.0.0.1:{port}; recording={self.episode}", flush=True)
            print(f"[capture] head RGB {width}x{height}, "
                  f"FOV={profile['horizontal_fov_deg']:.2f}x{profile['vertical_fov_deg']:.2f} deg; "
                  f"profile={profile.get('calibration_status', 'user_supplied')}; depth={depth}", flush=True)
        except BaseException:
            self.close()
            raise

    def update(self):
        while True:
            try:
                result = self.ready.get_nowait()
            except queue.Empty:
                break
            if 'error' in result:
                raise RuntimeError(result['error'])
            if 'recording' in result:
                self.recording, self.episode = result['recording'], result['episode']
        if not self.process.is_alive():
            raise RuntimeError('Camera/recording process exited; stopping simulation')
        now = time.monotonic()
        if now - self.last_capture < 1.0 / self.fps:
            return
        self.last_capture = now
        packet = dict(sequence=self.sequence, dropped_before=self.dropped,
                      sim_time=self.env.sim_time, wall_time=time.time(), monotonic_time=now,
                      cuda_graph=bool(getattr(self.env, 'use_cuda_graph', False)),
                      band_enabled=bool(self.env.elastic_band and self.env.elastic_band.enable),
                      newton_q=self.env.state_0.joint_q.numpy().tolist(),
                      newton_qd=self.env.state_0.joint_qd.numpy().tolist(),
                      tau=self.env.torques.tolist())
        self.sequence += 1
        try:
            self.snapshots.put_nowait(packet)
        except queue.Full:
            self.dropped += 1

    def request_recording(self, enabled):
        self.commands.put_nowait({'record': bool(enabled)})

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stop.set()
        if self.process.pid is not None:
            self.process.join(timeout=10)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=3)
        self.snapshots.cancel_join_thread()
        self.snapshots.close()
        self.ready.cancel_join_thread()
        self.ready.close()
        self.commands.cancel_join_thread()
        self.commands.close()
