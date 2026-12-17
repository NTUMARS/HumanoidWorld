"""Bounded asynchronous camera capture using the existing operator image protocol."""
import json
import multiprocessing as mp
from pathlib import Path
import queue
import time
import traceback


def capture_worker(task, scene, output, dataset, port, packets, replies, descriptor=None, recording_context=None,
                   visual_frames=None):
    import numpy as np
    import msgpack
    import zmq
    from gear_sonic.camera.sensor_server import ImageMessageSchema
    from humanoid_newton.rendering.visual_snapshot import snapshot_renderer
    from humanoid_newton.rendering.head_camera import ChestMount, HeadMount, load_head_profile
    from humanoid_newton.teleop.project_recording import ProjectEpisode

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    episode = ProjectEpisode(dataset, dict(format='newton_project_capture_v1', task=task, scene=scene,
        nominal_fps=task['cameras']['fps'], renderer=task['cameras']['renderer'], video_codec='h264',
        head_camera_intrinsics=load_head_profile(width=task['cameras']['width'], height=task['cameras']['height']),
        sync='Enabled RGB views and state share a snapshot. JSONL simulation/wall timestamps are authoritative.',
        body_q='Newton body_label order; metres and quaternion xyzw',
        observation='SONIC source joint groups; floating_base_pose quaternion wxyz',
        tau='Applied PD command, not measured force',
        inspire='Real DFX recorder fields: rt/inspire/cmd and rt/inspire/state, 6 per hand in hardware '
                'order (pinky, ring, middle, index, thumb bend, thumb rotation), normalized, 1 = open'))
    episode.metadata.update(recording_context or {})
    failure = None
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.SNDHWM, 2)
    count = 0
    try:
        socket.bind(f'tcp://127.0.0.1:{port}')
        with snapshot_renderer(task, scene, output, descriptor) as renderer:
            episode.metadata['enabled_cameras'] = list(renderer.camera_paths)
            labels = renderer.labels
            episode.metadata['body_labels'] = labels
            episode.metadata['joint_layout'] = renderer.joint_layout
            episode.metadata['render_worker_solver_initialized'] = renderer.solver_initialized
            from humanoid_newton.runtime.project_catalog import asset_file
            mount = HeadMount(labels, mjcf_path=asset_file(task['robot_asset'], task['robot_mjcf_field']))
            chest = (ChestMount(labels, mjcf_path=asset_file(task['robot_asset'], task['robot_mjcf_field']))
                     if task['cameras'].get('left_view', 'third_person') == 'chest' else None)
            episode.metadata['camera_roles'] = dict(third_person='chest' if chest else 'third_person',
                                                   head_camera='head')
            if chest:
                episode.metadata['chest_mount'] = dict(parent=chest.parent, position_m=chest.position.tolist(),
                    quaternion_xyzw=chest.rotation.as_quat().tolist(), source=chest.source)
            episode.metadata['head_mount'] = dict(parent=mount.parent, position_m=mount.position.tolist(),
                quaternion_xyzw=mount.rotation.as_quat().tolist(), source=mount.source)
            replies.put(dict(ready=True, labels=labels))
            while True:
                packet = packets.get()
                kind = packet['kind']
                if kind == 'close':
                    failure = packet.get('error')
                    episode.close(error=failure, dropped_total=packet['dropped_total'])
                    break
                if kind == 'record':
                    if packet['enabled']:
                        if 'initial_state' in packet:
                            episode.metadata['initial_state'] = packet['initial_state']
                        episode.start(dropped_before=packet['dropped_total'])
                    else:
                        episode.close(dropped_total=packet['dropped_total'])
                    replies.put(dict(recording=episode.states is not None, episode=str(episode.path)))
                    continue
                if recording_context and packet.get('scene_generation') != recording_context['scene_generation']:
                    raise ValueError('Snapshot belongs to a different scene generation')
                body_q = packet.pop('body_q')
                camera_poses = {}
                root = np.asarray(packet['observation']['floating_base_pose'][:3], dtype=float)
                if chest:
                    chest_position, chest_rotation = chest.pose(body_q)
                    camera_poses['third_person'] = np.concatenate((chest_position, chest_rotation))
                    packet['chest_camera'] = dict(position=chest_position.tolist(),
                                                  quaternion_xyzw=chest_rotation.tolist())
                else:
                    from scipy.spatial.transform import Rotation
                    eye = root + task['third_camera_offset_m']
                    forward = root - eye
                    forward /= np.linalg.norm(forward)
                    right = np.cross(forward, [0., 0., 1.])
                    right /= np.linalg.norm(right)
                    up = np.cross(right, forward)
                    rotation = Rotation.from_matrix(np.column_stack((right, up, -forward))).as_quat()
                    camera_poses['third_person'] = np.concatenate((eye, rotation))
                position, rotation = mount.pose(body_q)
                for name in ('head_camera', 'head_camera_b'):
                    if name in renderer.camera_paths:
                        camera_poses[name] = np.concatenate((position, rotation))
                images = renderer.render(body_q, camera_poses)
                packet.update(body_q=body_q.tolist(), head_camera=dict(position=position.tolist(),
                    quaternion_xyzw=rotation.tolist()), rendered_monotonic=time.monotonic())
                episode.append(images, packet)
                if visual_frames is not None:
                    from .agent_visual_feedback import encode_agent_frame
                    visual_frames.publish(encode_agent_frame(images, packet))
                message = ImageMessageSchema(timestamps={k: packet['wall_time'] for k in images}, images=images).serialize()
                if recording_context:
                    message['scene_generation'] = recording_context['scene_generation']
                try:
                    socket.send(msgpack.packb(message, use_bin_type=True), flags=zmq.NOBLOCK)
                except zmq.Again:
                    pass  # Preview-only drops do not discard recorded frames.
                count += 1
                if count == 1:
                    replies.put(dict(preview_ready=True))
            episode.close()
            replies.put(dict(done=True, camera_frames=count, worker_physics_steps=renderer.physics_steps,
                             render_worker_solver_initialized=renderer.solver_initialized))
    except BaseException as exc:
        failure = repr(exc)
        replies.put(dict(error=traceback.format_exc()))
        raise
    finally:
        episode.close(error=failure)
        socket.close()
        context.term()


class ProjectCapture:
    """One ordered queue preserves recording boundaries relative to snapshots."""
    def __init__(self, task, scene, output, dataset, port, labels, *, descriptor=None, recording_context=None,
                 agent_visual_feedback=False):
        ctx = mp.get_context('spawn')
        self.packets, self.replies = ctx.Queue(2), ctx.Queue()
        self.visual_frames = None
        if agent_visual_feedback:
            from .agent_visual_feedback import LatestVisualFrame
            self.visual_frames = LatestVisualFrame(ctx)
        self.latest_visual_frame = None
        self.latest_visual_revision = 0
        self.process = ctx.Process(target=capture_worker,
            args=(task, scene, output, dataset, port, self.packets, self.replies, descriptor, recording_context,
                  self.visual_frames))
        self.preview_ready = False
        self.recording = False
        self.episode = None
        self.pending = None
        self.deferred_control = None
        self.dropped = self.submitted = 0
        self.closed = False
        self.process.start()
        try:
            startup_timeout = float(task['cameras'].get('startup_timeout_s', 300.))
            if not 0 < startup_timeout <= 1800:
                raise ValueError('Camera startup timeout must be in (0, 1800] seconds')
            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                try:
                    reply = self.replies.get(timeout=1)
                except queue.Empty:
                    self.check()
                    continue
                if reply.get('error'):
                    raise RuntimeError(reply['error'])
                if reply.get('ready'):
                    if reply['labels'] != list(labels):
                        raise RuntimeError('Physics/render body order differs')
                    return
            raise TimeoutError(f'Camera renderer startup exceeded {startup_timeout:g} seconds')
        except BaseException:
            self.abort()
            raise

    def check(self):
        if not self.process.is_alive():
            raise RuntimeError(f'Capture worker exited: {self.process.exitcode}')

    def update(self):
        self.check()
        self._flush_control()
        while True:
            try:
                reply = self.replies.get_nowait()
            except queue.Empty:
                break
            if reply.get('error'):
                raise RuntimeError(reply['error'])
            if 'recording' in reply:
                self.recording, self.episode = reply['recording'], reply['episode']
                self.pending = None
            if reply.get('preview_ready'):
                self.preview_ready = True

    def request_recording(self, enabled):
        if enabled and getattr(self, 'pose_paused', False):
            return False
        if self.pending is not None or self.recording == enabled:
            return False
        packet = dict(kind='record', enabled=enabled, dropped_total=self.dropped)
        provider = getattr(self, 'initial_state_provider', None)
        if enabled and provider is not None:
            packet['initial_state'] = provider()
        self.pending = enabled
        self.deferred_control = packet
        self._flush_control()
        return True

    def agent_visual_feedback(self, step: int, sim_time_s: float, scene_generation: int) -> dict:
        """Read shared latest-frame storage without waiting for rendering, encoding or locks."""
        from .agent_visual_feedback import visual_feedback_for_observation
        mailbox = self.visual_frames
        if mailbox is not None:
            updated = mailbox.read_after(self.latest_visual_revision)
            if updated is not None:
                self.latest_visual_revision, self.latest_visual_frame = updated
        return visual_feedback_for_observation(self.latest_visual_frame, step=step,
            sim_time_s=sim_time_s, scene_generation=scene_generation)

    def _flush_control(self):
        """One pending boundary precedes later snapshots without blocking physics."""
        packet = getattr(self, 'deferred_control', None)
        if packet is None:
            return True
        try:
            self.packets.put_nowait(packet)
        except queue.Full:
            return False
        self.deferred_control = None
        return True

    def publish(self, packet):
        if not self._flush_control():
            self.dropped += 1
            return
        try:
            self.packets.put_nowait(dict(kind='snapshot', **packet))
            self.submitted += 1
        except queue.Full:
            self.dropped += 1

    def close(self, error=None):
        if self.closed:
            return {}
        try:
            self.check()
            deadline = time.monotonic() + 45
            close_sent = False
            while time.monotonic() < deadline:
                if not close_sent and self._flush_control():
                    try:
                        self.packets.put_nowait(dict(kind='close', error=error, dropped_total=self.dropped))
                        close_sent = True
                    except queue.Full:
                        pass
                try:
                    reply = self.replies.get(timeout=1)
                except queue.Empty:
                    self.check()
                    continue
                if reply.get('error'):
                    raise RuntimeError(reply['error'])
                if reply.get('done'):
                    self.process.join(timeout=10)
                    if self.process.exitcode != 0 or reply['camera_frames'] != self.submitted:
                        raise RuntimeError('Capture shutdown/frame count mismatch')
                    return dict(**reply, submitted=self.submitted, dropped=self.dropped)
            raise TimeoutError('Capture did not flush')
        finally:
            self.abort()

    def abort(self):
        if self.closed:
            return
        self.closed = True
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=5)
        for channel in (self.packets, self.replies):
            channel.cancel_join_thread()
            channel.close()
