"""Headless room-table tracking probe with ScaleBFM or MimicLite-ROA.

No autonomous walking or manipulation is implied by this bounded probe. Both
empty hands are driven open; the physics and body pose are measured each tick.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml

from humanoid_newton.controllers.scalebfm import ScaleBFMController
from humanoid_newton.controllers.mimiclite import MimicLiteController
from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, load_project_task
from humanoid_newton.runtime.project_scene import project_simulation
from humanoid_newton.runtime.scene_initialization import resolve_scene_initialization
from humanoid_newton.teleop.project_session import seed_sonic


class H264Recorder:
    """Encode exact Newton visual frames; own and finalize one ffmpeg process."""

    def __init__(self, output: Path, width: int, height: int, fps: int = 20,
                 filename: str = "failure.mp4") -> None:
        self.output = output
        self.filename = filename
        self.width = width
        self.height = height
        self.fps = fps
        self.process = None
        self.log = None

    def __enter__(self) -> "H264Recorder":
        self.log = (self.output / "ffmpeg.log").open("w")
        self.process = subprocess.Popen([
            "ffmpeg", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{self.width}x{self.height}", "-framerate", str(self.fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-movflags", "+faststart", str(self.output / self.filename),
        ], stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT)
        return self

    def write(self, frame: np.ndarray) -> None:
        rgb = np.ascontiguousarray(np.asarray(frame)[..., :3], dtype=np.uint8)
        if rgb.shape != (self.height, self.width, 3):
            raise ValueError(f"Unexpected RGB frame shape: {rgb.shape}")
        self.process.stdin.write(rgb.tobytes())

    def __exit__(self, *_exc: object) -> None:
        self.process.stdin.close()
        returncode = self.process.wait(timeout=30)
        self.log.close()
        if returncode != 0:
            raise RuntimeError(f"ffmpeg exited {returncode}; see {self.output / 'ffmpeg.log'}")


def walking_reference(episode: Path, start_frame: int, names: list[str],
                      initial_q: np.ndarray, initial_root: np.ndarray,
                      frames: int, settle_frames: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Align a recorded stable gait segment to the empty, measured room spawn."""
    metadata = json.loads((episode / "metadata.json").read_text())
    summary = json.loads((episode / "summary.json").read_text())
    if not summary.get("recording_complete") or summary.get("error"):
        raise ValueError("Walking source is not a cleanly recorded episode")
    labels = metadata["joint_layout"]["labels"]
    starts = metadata["joint_layout"]["q_start"]
    if len(starts) != len(labels) + 1:
        raise ValueError("Unexpected recorded q_start sentinel layout")
    source_indices = {label: start for label, start in zip(labels, starts[:-1], strict=True)}
    indices = [source_indices["g1/" + name] for name in names]
    snapshots = [json.loads(line) for line in (episode / "states.jsonl").open()]
    snapshots = [item for item in snapshots if item.get("kind") == "snapshot" and item.get("joint_q")]
    window = snapshots[start_frame:start_frame + frames]
    if len(window) != frames:
        raise ValueError(f"Walking source needs {frames} consecutive snapshots")
    times = np.asarray([item["sim_time"] for item in window], dtype=float)
    times -= times[0]
    if not np.all((np.diff(times) > .07) & (np.diff(times) < .15)):
        raise ValueError("Walking source has a time gap")
    sampled = np.asarray([item["joint_q"] for item in window], dtype=float)
    roots = sampled[:, :7]
    q = sampled[:, indices]
    sample_times = np.arange(0., times[-1], .02)
    q_walk = np.column_stack([np.interp(sample_times, times, q[:, i]) for i in range(29)])
    xyz_walk = np.column_stack([np.interp(sample_times, times, roots[:, i]) for i in range(3)])

    def xyzw(quat_wxyz: np.ndarray) -> np.ndarray:
        return quat_wxyz[..., [1, 2, 3, 0]]

    # Recorded Newton joint_q stores the free-root quaternion in xyzw order;
    # live Sonic floating_base_pose and ScaleBFM reference roots use wxyz.
    sampled_rotations = Rotation.from_quat(roots[:, 3:7])
    gait_rotations = Slerp(times, sampled_rotations)(sample_times)
    initial_rotation = Rotation.from_quat(xyzw(initial_root[3:7]))
    yaw_delta = initial_rotation.as_euler("xyz")[2] - sampled_rotations[0].as_euler("xyz")[2]
    alignment = Rotation.from_euler("z", yaw_delta)
    translated = alignment.apply(xyz_walk - roots[0, :3]) + initial_root[:3]
    aligned_rotation = alignment * gait_rotations
    aligned_quat_xyzw = aligned_rotation.as_quat()
    aligned_root = np.column_stack((translated, aligned_quat_xyzw[:, [3, 0, 1, 2]]))

    # Allow opening/settling first, then smoothly preshape the recorded gait.
    blend_length = 50
    alpha = np.linspace(0., 1., blend_length)
    alpha = alpha * alpha * (3. - 2. * alpha)
    blend_q = initial_q[None] + alpha[:, None] * (q_walk[0] - initial_q)[None]
    blend_root = np.tile(initial_root, (blend_length, 1))
    blend_rotation = Slerp(
        [0., 1.],
        Rotation.from_quat(np.vstack((xyzw(initial_root[3:7]), xyzw(aligned_root[0, 3:7])))),
    )(alpha)
    blend_quat_xyzw = blend_rotation.as_quat()
    blend_root[:, 3:7] = blend_quat_xyzw[:, [3, 0, 1, 2]]
    static_length = 100
    hold_length = 50
    if settle_frames:
        settle_alpha = np.linspace(0., 1., settle_frames)
        settle_alpha = settle_alpha * settle_alpha * (3. - 2. * settle_alpha)
        settle_q = q_walk[-1][None] + settle_alpha[:, None] * (initial_q - q_walk[-1])[None]
        settle_root = np.tile(aligned_root[-1], (settle_frames, 1))
        settle_root[:, 2] += settle_alpha * (initial_root[2] - aligned_root[-1, 2])
        settle_rotation = Slerp(
            [0., 1.],
            Rotation.from_quat(np.vstack((xyzw(aligned_root[-1, 3:7]), xyzw(initial_root[3:7])))),
        )(settle_alpha)
        settle_root[:, 3:7] = settle_rotation.as_quat()[:, [3, 0, 1, 2]]
    else:
        settle_q = np.empty((0, 29))
        settle_root = np.empty((0, 7))
    reference_q = np.concatenate((np.tile(initial_q, (static_length, 1)), blend_q,
                                  q_walk, settle_q,
                                  np.tile(initial_q if settle_frames else q_walk[-1], (hold_length, 1))))
    reference_root = np.concatenate((np.tile(initial_root, (static_length, 1)), blend_root,
                                     aligned_root, settle_root,
                                     np.tile(settle_root[-1] if settle_frames else aligned_root[-1],
                                             (hold_length, 1))))
    return reference_q, reference_root, float(np.linalg.norm(translated[-1, :2] - translated[0, :2]))


def official_reference(path: Path, start_frame: int, frames: int, names: list[str],
                       root_initial: np.ndarray, config_path: Path
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Align an official ScaleTrack 50 Hz motion to the room spawn."""
    with np.load(path, allow_pickle=False) as motion:
        config = yaml.safe_load(config_path.read_text())
        if int(motion['fps']) != 50 or start_frame < 0 or frames < 7:
            raise ValueError('Expected a positive 50 Hz official motion window')
        stop = start_frame + frames
        sample_layout = config['observation']['root_quat_buffer']['root_quat_buffer']
        joint_order = sample_layout['joint_names']
        body_order = sample_layout['body_names']
        q = np.asarray(motion['joint_pos'][start_frame:stop], dtype=float)
        positions = np.asarray(motion['body_pos_w'][start_frame:stop], dtype=float)
        quaternions = np.asarray(motion['body_quat_w'][start_frame:stop], dtype=float)
    if (q.shape != (frames, len(joint_order))
            or positions.shape != (frames, len(body_order), 3)
            or quaternions.shape != (frames, len(body_order), 4)):
        raise ValueError('Official motion window or asset layout is incomplete')
    q = q[:, [joint_order.index(name) for name in names]]
    root_index = body_order.index('pelvis')
    source_initial = Rotation.from_quat(quaternions[0, root_index, [1, 2, 3, 0]])
    robot_initial = Rotation.from_quat(root_initial[3:7][[1, 2, 3, 0]])
    alignment = Rotation.from_euler(
        'z', robot_initial.as_euler('xyz')[2] - source_initial.as_euler('xyz')[2]
    )
    aligned_positions = alignment.apply(
        (positions - positions[0, root_index]).reshape(-1, 3)
    ).reshape(positions.shape) + root_initial[:3]
    source_rotations = Rotation.from_quat(quaternions[..., [1, 2, 3, 0]].reshape(-1, 4))
    aligned_xyzw = (alignment * source_rotations).as_quat().reshape(quaternions.shape)
    aligned_quaternions = aligned_xyzw[..., [3, 0, 1, 2]]
    root = np.concatenate((aligned_positions[:, root_index],
                           aligned_quaternions[:, root_index]), axis=1)
    hold = 50
    body_pos = np.concatenate((np.repeat(aligned_positions[:1], hold, axis=0),
                               aligned_positions, np.repeat(aligned_positions[-1:], hold, axis=0)))
    body_quat = np.concatenate((np.repeat(aligned_quaternions[:1], hold, axis=0),
                                aligned_quaternions, np.repeat(aligned_quaternions[-1:], hold, axis=0)))
    reference_q = np.concatenate((np.repeat(q[:1], hold, axis=0), q,
                                  np.repeat(q[-1:], hold, axis=0)))
    reference_root = np.concatenate((np.repeat(root[:1], hold, axis=0), root,
                                     np.repeat(root[-1:], hold, axis=0)))
    intended = float(np.linalg.norm(root[-1, :2] - root[0, :2]))
    return reference_q, reference_root, body_pos, body_quat, intended


def qpos_reference(source: np.ndarray, source_names: list[str], source_dt: float,
                   names: list[str], root_initial: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample a named MuJoCo G1 qpos window to the room's 50 Hz reference."""
    frames = len(source)
    if source_dt <= 0 or frames < 7:
        raise ValueError("Invalid qpos motion window or timestep")
    if source.shape != (frames, len(source_names)):
        raise ValueError("Qpos motion window or joint layout is incomplete")
    joint_indices = [source_names.index(name) for name in names]
    source_times = np.arange(frames) * source_dt
    times = np.arange(0., source_times[-1], .02)
    q = np.column_stack([np.interp(times, source_times, source[:, i]) for i in joint_indices])
    xyz = np.column_stack([np.interp(times, source_times, source[:, i]) for i in range(3)])
    rotations = Slerp(source_times, Rotation.from_quat(source[:, [4, 5, 6, 3]]))(times)
    initial_rotation = Rotation.from_quat(root_initial[[4, 5, 6, 3]])
    alignment = Rotation.from_euler(
        "z", initial_rotation.as_euler("xyz")[2]
        - Rotation.from_quat(source[0, [4, 5, 6, 3]]).as_euler("xyz")[2]
    )
    aligned_xyz = alignment.apply(xyz - source[0, :3]) + root_initial[:3]
    aligned_quat = (alignment * rotations).as_quat()[:, [3, 0, 1, 2]]
    root = np.column_stack((aligned_xyz, aligned_quat))
    hold = 50
    reference_q = np.concatenate((np.repeat(q[:1], hold, axis=0), q,
                                  np.repeat(q[-1:], hold, axis=0)))
    reference_root = np.concatenate((np.repeat(root[:1], hold, axis=0), root,
                                     np.repeat(root[-1:], hold, axis=0)))
    intended = float(np.linalg.norm(root[-1, :2] - root[0, :2]))
    return reference_q, reference_root, intended


def lafan_reference(path: Path, manifest_path: Path, start_frame: int, frames: int,
                    names: list[str], root_initial: np.ndarray, motion_speed: float = 1.
                    ) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample the official MimicLite example with its named joint order."""
    manifest = json.loads(manifest_path.read_text())
    with np.load(path, allow_pickle=False) as motion:
        source = np.asarray(motion["qpos"][start_frame:start_frame + frames], dtype=float)
    return qpos_reference(source, manifest["qpos_names"], float(manifest["timestep"]) / motion_speed,
                          names, root_initial)


def kimodo_reference(path: Path, manifest_path: Path, start_frame: int, frames: int,
                     names: list[str], root_initial: np.ndarray, motion_speed: float = 1.
                     ) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert an official Kimodo G1 example through Kimodo's MuJoCo exporter."""
    import torch
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.skeleton import build_skeleton

    manifest = json.loads(manifest_path.read_text())
    skeleton = build_skeleton(34)
    converter = MujocoQposConverter(skeleton)
    exported_names = [name.replace("_skel", "_joint")
                      for name in converter._mujoco_joint_including_root_list[1:]]
    if exported_names != manifest["qpos_names"][7:]:
        raise ValueError("Kimodo G1 exporter joint order differs from the qpos manifest")
    with np.load(path, allow_pickle=False) as motion:
        global_rot = torch.from_numpy(motion["global_rot_mats"][start_frame:start_frame + frames])
        roots = torch.from_numpy(motion["posed_joints"][start_frame:start_frame + frames, 0])
    if global_rot.shape != (frames, 34, 3, 3) or roots.shape != (frames, 3):
        raise ValueError("Kimodo motion window is incomplete")
    source = converter.dict_to_qpos({
        "local_rot_mats": skeleton.global_rots_to_local_rots(global_rot),
        "root_positions": roots,
    })
    return qpos_reference(source, manifest["qpos_names"], float(manifest["timestep"]) / motion_speed,
                          names, root_initial)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-source", type=Path, help="Completed episode directory for a gait-only probe")
    parser.add_argument("--official-motion", type=Path,
                        help="Official ScaleTrack processed 50 Hz motion (.npz)")
    parser.add_argument("--lafan-motion", type=Path,
                        help="Official MimicLite any4hdmi LAFAN qpos motion (.npz)")
    parser.add_argument("--kimodo-motion", type=Path,
                        help="Official Kimodo G1 example motion (.npz); requires its local Python package")
    parser.add_argument("--official-start-frame", type=int, default=0)
    parser.add_argument("--official-frames", type=int, default=101)
    parser.add_argument("--motion-speed", type=float, default=1.,
                        help="Qpos reference playback speed; 0.5 doubles gait duration")
    parser.add_argument("--tracking-frame", choices=("local", "global"), default="local")
    parser.add_argument("--source-start-frame", type=int, default=109)
    parser.add_argument("--settle-frames", type=int, default=0,
                        help="Blend the last gait pose back to neutral over this many 50 Hz frames")
    parser.add_argument("--seed-from-source", action="store_true",
                        help="Start from the recorded gait pose instead of blending feet in place")
    parser.add_argument("--record-video", action="store_true", help="Write H.264 MP4 from actual Newton frames")
    parser.add_argument("--record-foot-contacts", action="store_true",
                        help="Sample native foot/non-robot contacts and ankle-link positions")
    parser.add_argument("--stop-before-reference-hold", action="store_true",
                        help="End at the last moving reference frame, without testing a stopped gait")
    parser.add_argument("--model", choices=("m", "xl", "roa"), default="m")
    parser.add_argument("--renderer", choices=("opengl", "ovrtx"), default="opengl")
    args = parser.parse_args()
    if sum(source is not None for source in (args.walk_source, args.official_motion,
                                              args.lafan_motion, args.kimodo_motion)) > 1:
        parser.error("Choose one walking reference source")
    moving = bool(args.walk_source or args.official_motion or args.lafan_motion
                  or args.kimodo_motion)
    if args.tracking_frame == "global" and not moving:
        parser.error("Global tracking requires a moving reference")
    if args.model == "roa" and args.tracking_frame != "local":
        parser.error("MimicLite-ROA adapter currently provides local reference tracking only")
    if args.settle_frames < 0:
        parser.error("--settle-frames must be non-negative")
    if args.seed_from_source and not args.walk_source:
        parser.error("--seed-from-source requires --walk-source")
    if args.stop_before_reference_hold and not (args.lafan_motion or args.kimodo_motion):
        parser.error("--stop-before-reference-hold requires a 30 Hz qpos motion")
    if (not 0.25 <= args.motion_speed <= 2. or
            (args.motion_speed != 1. and not (args.lafan_motion or args.kimodo_motion))):
        parser.error("--motion-speed must be 0.25..2 for a 30 Hz qpos motion")
    task, source_scene = load_project_task("room_table_manipulation_001-B-02", hand="inspire")
    scene = resolve_scene_initialization(
        source_scene, task=task, seed=0,
        lighting_enabled=False if args.record_video else None,
    )
    task["physics"]["cuda_graph"] = False
    if args.record_video:
        task["cameras"]["renderer"] = args.renderer
        task["cameras"]["left_view"] = "third_person"
    output = REPO_ROOT / "results/outputs" / (
        (("mimiclite_room001_" if args.model == "roa" else "scalebfm_room001_")
         + ("walk_" if moving else "stand_"))
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    config_path = REPO_ROOT / ("cache/mimiclite_models/roa/policy.yaml" if args.model == "roa"
                               else f"cache/scalebfm_models/{args.model}/policy.yaml")
    series = []
    recorder_context = (H264Recorder(output, task["cameras"]["width"], task["cameras"]["height"])
                        if args.record_video else nullcontext(None))
    with project_simulation(task, scene, output, render=args.record_video) as (sim, cameras), recorder_context as recorder:
        view, _ = seed_sonic(sim, task, scene)
        obs = view.prepare_obs()
        names = list(view.groups["body"])
        root_initial = np.asarray(obs["floating_base_pose"], dtype=float).copy()
        q_initial = np.asarray(obs["body_q"], dtype=float).copy()
        reference_body_pos = None
        reference_body_quat = None
        if args.official_motion:
            reference_q, reference_root, reference_body_pos, reference_body_quat, intended_displacement = official_reference(
                args.official_motion, args.official_start_frame, args.official_frames,
                names, root_initial, REPO_ROOT / "cache/scalebfm_models/xl/policy.yaml",
            )
            import newton
            import warp as wp
            q_initial = reference_q[0].copy()
            root_initial = reference_root[0].copy()
            manager = sim.physics_manager
            model = manager.get_model()
            starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
            state_q = manager.get_state_0().joint_q.numpy().copy()
            base_start = starts["g1/floating_base_joint"]
            state_q[base_start:base_start + 3] = root_initial[:3]
            state_q[base_start + 3:base_start + 7] = root_initial[[4, 5, 6, 3]]
            for name, angle in zip(names, q_initial, strict=True):
                state_q[starts["g1/" + name]] = angle
            for state in (manager.get_state_0(), manager.get_state_1()):
                state.joint_q.assign(state_q)
                state.joint_qd.zero_()
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            wp.synchronize()
            view.refresh_after_seed()
            obs = view.prepare_obs()
            prewalk_steps = 200
        elif args.lafan_motion or args.kimodo_motion:
            manifest = REPO_ROOT / "cache/mimiclite_official_examples/manifest.json"
            source = args.lafan_motion or args.kimodo_motion
            reference_builder = lafan_reference if args.lafan_motion else kimodo_reference
            reference_q, reference_root, intended_displacement = reference_builder(
                source, manifest, args.official_start_frame, args.official_frames,
                names, root_initial, args.motion_speed,
            )
            import newton
            import warp as wp
            q_initial = reference_q[0].copy()
            root_initial = reference_root[0].copy()
            manager = sim.physics_manager
            model = manager.get_model()
            starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
            state_q = manager.get_state_0().joint_q.numpy().copy()
            base_start = starts["g1/floating_base_joint"]
            state_q[base_start:base_start + 3] = root_initial[:3]
            state_q[base_start + 3:base_start + 7] = root_initial[[4, 5, 6, 3]]
            for name, angle in zip(names, q_initial, strict=True):
                state_q[starts["g1/" + name]] = angle
            for state in (manager.get_state_0(), manager.get_state_1()):
                state.joint_q.assign(state_q)
                state.joint_qd.zero_()
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            wp.synchronize()
            view.refresh_after_seed()
            obs = view.prepare_obs()
            prewalk_steps = 200
        elif args.walk_source:
            reference_q, reference_root, intended_displacement = walking_reference(
                args.walk_source, args.source_start_frame, names, q_initial, root_initial, 21,
                args.settle_frames,
            )
            if args.seed_from_source:
                import newton
                import warp as wp
                gait_q = reference_q[150:]
                gait_root = reference_root[150:]
                q_initial = gait_q[0].copy()
                root_initial = gait_root[0].copy()
                manager = sim.physics_manager
                model = manager.get_model()
                starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
                q = manager.get_state_0().joint_q.numpy().copy()
                base_start = starts["g1/floating_base_joint"]
                q[base_start:base_start + 3] = root_initial[:3]
                q[base_start + 3:base_start + 7] = root_initial[[4, 5, 6, 3]]
                for name, angle in zip(names, q_initial, strict=True):
                    q[starts["g1/" + name]] = angle
                for state in (manager.get_state_0(), manager.get_state_1()):
                    state.joint_q.assign(q)
                    state.joint_qd.zero_()
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                wp.synchronize()
                view.refresh_after_seed()
                obs = view.prepare_obs()
                reference_q = np.concatenate((np.tile(q_initial, (50, 1)), gait_q))
                reference_root = np.concatenate((np.tile(root_initial, (50, 1)), gait_root))
                prewalk_steps = 200
            else:
                prewalk_steps = 400
        else:
            reference_q = np.tile(q_initial, (106, 1))
            reference_root = np.tile(root_initial, (106, 1))
            intended_displacement = 0.
            prewalk_steps = None
        model_path = asset_file(task["robot_asset"], task["robot_mjcf_field"])
        reference_model = mujoco.MjModel.from_xml_path(str(model_path))
        foot_reader = None
        foot_shapes = {}
        foot_bodies = {}
        if args.record_foot_contacts:
            from humanoid_newton.engine.contacts import NewtonContactReader

            manager = sim.physics_manager
            model = manager.get_model()
            body_labels = list(model.body_label)
            shape_body = model.shape_body.numpy()
            robot_shapes = {i for i, body in enumerate(shape_body)
                            if body >= 0 and "/g1/" in body_labels[body]}
            for side in ("left", "right"):
                foot_bodies[side] = next(i for i, label in enumerate(body_labels)
                                         if label.endswith(f"/g1/{side}_ankle_roll_link"))
                foot_shapes[side] = {i for i in robot_shapes
                                     if shape_body[i] == foot_bodies[side]}
                if not foot_shapes[side]:
                    raise ValueError(f"No collision shapes on the {side} foot")
            foot_reader = NewtonContactReader(manager)
        if args.model == "roa":
            controller = MimicLiteController(config_path, names, reference_q, reference_root)
        else:
            controller = ScaleBFMController(
                config_path, names, reference_q, reference_root, reference_model,
                reference_forcing=args.tracking_frame == "local",
                reference_body_pos=reference_body_pos,
                reference_body_quat=reference_body_quat,
            )
        # A measured experimental preshape, not the hardware OPEN endpoint.
        # The nominal -0.1 rad thumb-yaw endpoint penetrates the palm in this
        # model. At 0.7 rad, offline FK predicts no thumb/palm self-contact and
        # a larger thumb-index origin separation. Native state is checked below.
        hand_open = np.array([0.7, 0., 0., 0., 0., 0.])
        target = q_initial.copy()
        if args.stop_before_reference_hold:
            physics_steps = (len(reference_q) - 50) * 4
        else:
            physics_steps = (len(reference_q) - 6) * 4 if moving else 400
        stop_reason = None
        minimum_height = float("inf")
        completed_steps = 0
        leg_saturated_steps = 0
        max_leg_torque_ratio = 0.
        action_chunks = []
        def capture_frame() -> None:
            if recorder is None:
                return
            camera = cameras["third_person"]
            # Same follow view as project capture: pelvis + task third-camera offset.
            root = np.asarray(obs["floating_base_pose"][:3], dtype=np.float32)
            eye = root + np.asarray(task["third_camera_offset_m"], dtype=np.float32)
            camera.set_world_poses_from_view(np.array([eye]), np.array([root]))
            if args.renderer == "ovrtx":
                sim.render()
            camera.update(task["physics"]["dt_s"], force_recompute=True)
            frame = camera.data.output["rgb"].warp.numpy()[0]
            recorder.write(frame)
            if completed_steps == 0:
                from PIL import Image
                Image.fromarray(np.asarray(frame)[..., :3]).save(output / "preview.png")

        capture_frame()
        for step in range(physics_steps):
            if moving and step == prewalk_steps:
                open_error = max(
                    np.max(np.abs(obs["left_hand_q"] - hand_open)),
                    np.max(np.abs(obs["right_hand_q"] - hand_open)),
                )
                if open_error > .05 or obs["floating_base_pose"][2] < .72:
                    raise RuntimeError(f"Pre-walk open/standing gate failed: {open_error:.3f} rad")
            if step % 4 == 0:
                inputs = (
                    step, obs["body_q"], obs["body_dq"],
                    obs["floating_base_pose"][3:7], obs["floating_base_vel"][3:6],
                )
                target = (controller.step(*inputs) if args.model == "roa"
                          else controller.step(*inputs, obs["floating_base_pose"][:3]))
            torque = controller.kp * (target - obs["body_q"]) - controller.kd * obs["body_dq"]
            leg_ratios = [abs(float(value)) / view.limits[name]
                          for name, value in zip(names, torque, strict=True)
                          if name.startswith(("left_", "right_")) and any(
                              part in name for part in ("hip", "knee", "ankle"))]
            max_leg_torque_ratio = max(max_leg_torque_ratio, max(leg_ratios))
            leg_saturated_steps += int(any(ratio > 1. for ratio in leg_ratios))
            commands = {
                name: float(np.clip(value, -view.limits[name], view.limits[name]))
                for name, value in zip(names, torque, strict=True)
            }
            for side in ("left_hand", "right_hand"):
                q, dq = obs[side + "_q"], obs[side + "_dq"]
                hand_torque = 4. * (hand_open - q) - .2 * dq
                commands.update({
                    name: float(np.clip(value, -view.limits[name], view.limits[name]))
                    for name, value in zip(view.groups[side], hand_torque, strict=True)
                })
            if step % 4 == 0:
                action_chunks.append({
                    "time_s": step * task["physics"]["dt_s"],
                    "reference_index": min(step // 4, len(reference_q) - 1),
                    "target_body_q_rad": target.copy(),
                    "sent_body_torque_nm": np.asarray([commands[name] for name in names]),
                    "measured_body_q_rad": np.asarray(obs["body_q"]).copy(),
                    "measured_root_xyz_m": np.asarray(obs["floating_base_pose"][:3]).copy(),
                })
            view.write_named_controls(commands)
            sim.step(render=False)
            obs = view.prepare_obs()
            completed_steps = step + 1
            if step % 10 == 9:
                capture_frame()
            minimum_height = min(minimum_height, float(obs["floating_base_pose"][2]))
            unsafe_height = moving and obs["floating_base_pose"][2] < .68
            if step % 20 == 19 or unsafe_height:
                root = obs["floating_base_pose"]
                sample = {
                    "time_s": (step + 1) * task["physics"]["dt_s"],
                    "root_xyz_m": root[:3].tolist(),
                    "reference_root_xyz_m": reference_root[min((step + 1) // 4,
                                                                  len(reference_root) - 1), :3].tolist(),
                    "root_quat_wxyz": root[3:7].tolist(),
                    "body_q_rad": obs["body_q"].tolist(),
                    "left_hand_q_rad": obs["left_hand_q"].tolist(),
                    "right_hand_q_rad": obs["right_hand_q"].tolist(),
                    "hand_max_open_error_rad": float(max(
                        np.max(np.abs(obs["left_hand_q"] - hand_open)),
                        np.max(np.abs(obs["right_hand_q"] - hand_open)),
                    )),
                }
                if foot_reader is not None:
                    contacts = foot_reader.capture(step + 1)
                    body_q = manager.get_state_0().body_q.numpy()
                    for side in ("left", "right"):
                        sample[f"{side}_foot_external_contact"] = any(
                            (pair.shape_a in foot_shapes[side] and pair.shape_b not in robot_shapes)
                            or (pair.shape_b in foot_shapes[side] and pair.shape_a not in robot_shapes)
                            for pair in contacts.pairs
                        )
                        sample[f"{side}_ankle_link_xyz_m"] = body_q[foot_bodies[side], :3].tolist()
                series.append(sample)
            if unsafe_height:
                stop_reason = "root_below_0.68_m"
                capture_frame()
                break
    roots = np.asarray([item["root_xyz_m"] for item in series])
    target_final = reference_root[min(completed_steps // 4, len(reference_root) - 1)]
    actual_final = np.asarray(obs["floating_base_pose"], dtype=float)
    target_yaw = Rotation.from_quat(target_final[[4, 5, 6, 3]]).as_euler("xyz")[2]
    actual_yaw = Rotation.from_quat(actual_final[[4, 5, 6, 3]]).as_euler("xyz")[2]
    heading_error = np.rad2deg(np.arctan2(np.sin(actual_yaw - target_yaw),
                                          np.cos(actual_yaw - target_yaw)))
    report = {
        "task": task["id"],
        "seed": 0,
        "level": "physics_walk_probe_only" if moving else "physics_standing_only",
        "controller": "mimiclite_roa" if args.model == "roa" else f"scalebfm_{args.model}",
        "body_joint_names": names,
        "physics_steps": physics_steps,
        "completed_physics_steps": completed_steps,
        "body_inference_calls": getattr(controller, "total_inference_cnt", (completed_steps + 3) // 4),
        "minimum_root_height_m": minimum_height,
        "leg_saturated_physics_step_fraction": leg_saturated_steps / completed_steps,
        "maximum_leg_torque_to_limit_ratio": max_leg_torque_ratio,
        "initial_root_xyz_m": root_initial[:3].tolist(),
        "target_final_root_xyz_m": target_final[:3].tolist(),
        "actual_final_root_xyz_m": actual_final[:3].tolist(),
        "target_xy_delta_m": (target_final[:2] - root_initial[:2]).tolist(),
        "actual_xy_delta_m": (actual_final[:2] - root_initial[:2]).tolist(),
        "final_tracking_error_xy_m": float(np.linalg.norm(actual_final[:2] - target_final[:2])),
        "final_heading_error_deg": float(heading_error),
        "final_horizontal_drift_m": float(np.linalg.norm(roots[-1, :2] - root_initial[:2])),
        "intended_walk_displacement_m": intended_displacement,
        "walk_source": str(args.walk_source) if args.walk_source else None,
        "official_motion": str(args.official_motion) if args.official_motion else None,
        "lafan_motion": str(args.lafan_motion) if args.lafan_motion else None,
        "kimodo_motion": str(args.kimodo_motion) if args.kimodo_motion else None,
        "official_start_frame": args.official_start_frame if (args.official_motion or args.lafan_motion or args.kimodo_motion) else None,
        "official_frames": args.official_frames if (args.official_motion or args.lafan_motion or args.kimodo_motion) else None,
        "motion_speed": args.motion_speed,
        "stop_before_reference_hold": args.stop_before_reference_hold,
        "record_foot_contacts": args.record_foot_contacts,
        "tracking_frame": args.tracking_frame,
        "source_start_frame": args.source_start_frame if args.walk_source else None,
        "settle_frames": args.settle_frames,
        "seed_from_source": args.seed_from_source,
        "stop_reason": stop_reason,
        "final_hand_max_open_error_rad": series[-1]["hand_max_open_error_rad"],
        "hand_joint_names": {
            side: list(view.groups[side]) for side in ("left_hand", "right_hand")
        },
        "hand_open_target_rad": hand_open.tolist(),
        "series": series,
        "walking_or_grasp_success": False,
    }
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if action_chunks:
        np.savez_compressed(output / "action_chunks.npz", **{
            key: np.asarray([chunk[key] for chunk in action_chunks])
            for key in action_chunks[0]
        })
    print(json.dumps({key: value for key, value in report.items() if key != "series"}
                     | {"output": str(Path(output).relative_to(REPO_ROOT))}, indent=2))


if __name__ == "__main__":
    main()
