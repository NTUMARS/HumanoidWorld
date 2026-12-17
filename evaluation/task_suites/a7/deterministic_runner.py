"""Run a no-render B4 shared-start pilot from an approved scene and action reference."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tarfile
import time

import numpy as np

from ..a3.task_config import fridge_task_config
from .policy_action import ACTION_SIZE, FPS
from .action_dataset import ActionJournal, read_episode_actions, write_checked_episode
from .episode_runner import run_b4_episode
from .control_trace import CONTROL_TRACE_FILE, compare_control_traces
from .door_trace import DoorTrace
from .stable_start import LIMITS, STABLE_FRAMES
from humanoid_newton.env.robot import ARMS_DOWN_RAD, INSPIRE_RANGES_RAD, INSPIRE_SIM_JOINTS, RobotManager, yaw_of_wxyz
from humanoid_newton.env.scene import SceneManager
from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.runtime.project_catalog import load_project_task

HINGE = "refrigerator/physics/upper_hinge"


class B4RobotManager(RobotManager):
    """Keep the standard RobotManager and reserve body commands for the B4 action transport."""

    def __init__(self, scene, out, *, execution, neutral, reference_dir=None):
        super().__init__(scene, out, reference_dir=reference_dir)
        self.execution = execution
        self.neutral = neutral
        self.stand_configured = False
        self.action_source_ready = False
        self.before_first_physics_step = None
        self.last_task_control = None
        self.expected_task_control = None
        self.startup_trace = []

    def command(self, *, mode=0):
        from humanoid_newton.env.robot import heading_vector

        if self.stand_configured or mode != 0:
            raise RuntimeError("B4 permits one neutral planner command during startup")
        # RobotManager.start calls command before its first paused DDS publication.
        archived = np.asarray(self.neutral["observation_before"]["floating_base_pose"])
        root = np.asarray(self.obs["floating_base_pose"])
        from scipy.spatial.transform import Rotation
        def yaw(quat):
            return Rotation.from_quat(quat[[1, 2, 3, 0]]).as_euler("zyx")[0]
        dx = float(np.linalg.norm(root[:2] - archived[:2]))
        dyaw = float((yaw(root[3:]) - yaw(archived[3:]) + np.pi) % (2*np.pi) - np.pi)
        if dx > 1e-6 or abs(dyaw) > 1e-6:
            raise RuntimeError(f"Randomized pose mismatch at reset: {dx} m, {dyaw} rad")
        self.planner_yaw = self.yaw()
        self.verify_scene_physics()
        neutral_audit = self.execution.get("neutral_start_audit") or {}
        upper = neutral_audit.get("fixed_upper_body_position", self.neutral["reference"]["full_body_row"])
        hands = neutral_audit.get("fixed_hand_command",
                                 self.neutral["vendor_command"]["right_then_left_normalized"])
        super().command(mode=0, facing=heading_vector(self.planner_yaw), upper_body=upper)
        self.set_hands(left=hands[6:], right=hands[:6])
        self.stand_configured = True

    def verify_scene_physics(self):
        archive = self.execution["restored_project_hinge"]
        solver = self.view.solver
        model = solver.mj_model
        suffix = HINGE.replace("/", "_")
        hinge, = (idx for idx in range(model.njnt) if model.joint(idx).name.endswith(suffix))
        drive, = np.flatnonzero((model.actuator_trnid[:, 0] == hinge) & (model.actuator_gainprm[:, 0] > 0.))
        inverse_sqrt = solver.mjw_model.opt.impratio_invsqrt.numpy().astype(float)
        observed = {
            "native_gain": float(model.actuator_gainprm[drive, 0]),
            "native_velocity_bias": float(model.actuator_biasprm[drive, 2]),
            "passive_dof_damping": float(model.dof_damping[model.jnt_dofadr[hinge]]),
            "gpu_gain": solver.mjw_model.actuator_gainprm.numpy()[..., drive, 0].ravel().tolist(),
            "effective_impratio": (1.0 / inverse_sqrt**2).ravel().tolist(),
        }
        expected = dict(archive, effective_impratio=self.execution["effective_impratio"])
        for key, value in observed.items():
            if not np.allclose(value, expected[key], rtol=1e-6, atol=1e-8):
                raise RuntimeError(f"B4 physics differs from the archive for {key}: {value} vs {expected[key]}")
        if not np.isclose(self.scene.dt_s, self.execution["physics_dt_s"], rtol=0, atol=1e-9):
            raise RuntimeError("B4 physics timestep differs from the archive")
        return observed

    def stream_motion(self, *_args, **_kwargs):
        raise RuntimeError("B4 uses the shared action transport for whole-body motion")

    extend_motion = end_motion = stream_motion

    def set_hands(self, left=None, right=None):
        if self.stand_configured and not self.action_source_ready:
            raise RuntimeError("B4 keeps its initial hand targets until action zero")
        super().set_hands(left=left, right=right)

    def apply_controls(self):
        from humanoid_newton.env.robot import CONTROL_STEPS

        super().apply_controls()
        if not self.action_source_ready and self.lockstep_step % CONTROL_STEPS == 0:
            evidence = applied_control_evidence(self, self.lockstep_step)
            evidence.update(
                base=list(self.obs["floating_base_pose"]),
                body_q=list(self.obs["body_q"]), body_dq=list(self.obs["body_dq"]),
            )
            self.startup_trace.append(evidence)
        if self.action_source_ready and self.lockstep_step % CONTROL_STEPS == 0:
            step, token, first_debug_after = self.expected_task_control
            if step != self.lockstep_step:
                raise RuntimeError(f"No task action scheduled for B4 control step {self.lockstep_step}")
            previous = None if self.last_task_control is None else self.last_task_control["sonic_debug_index"]
            self.last_task_control = applied_control_evidence(self, step)
            self.last_task_control.update(
                wait_for_consumed_token(self, step, token, previous, first_debug_after)
            )
        if self.before_first_physics_step is not None:
            # TaskEnv calls this before scene.step(). Any audit error stops integration.
            self.before_first_physics_step()
            self.before_first_physics_step = None


class FridgeOpenPilot(TaskEnv):
    """Use the archived B4 fridge scene, independent of upstream's cushion task."""

    read_contacts = True

    def __init__(self, execution, neutral, profile, out, sonic_reference_dir=None):
        super().__init__(fridge_task_config(execution), {"out_dir": out, "frame_fps": FPS})
        self.execution = execution
        self.neutral = neutral
        self.profile_id = profile
        # Optional SONIC reference directory (RobotManager reference_dir); the A3 evaluation pins its startup motion
        # with a3/startup_reference.py. None: the delivery's reference/example/, as before.
        self.sonic_reference_dir = sonic_reference_dir
        self.__scene = SceneManager(self.config, self.run, out)
        self.__scene.profile, _ = load_project_task(self.profile_id, hand="inspire")
        self.__scene.definition = execution["actual_initial_scene"]

    def setup(self):
        if self.scene is not None:
            return
        scene = self.scene = self.__scene
        try:
            self.robot = B4RobotManager(scene, self.run["out_dir"], execution=self.execution, neutral=self.neutral,
                                        reference_dir=self.sonic_reference_dir)
            self.robot.launch()
            scene.build()
            self.robot.start()
            scene.enable_contacts()
        except BaseException:
            self.close()
            raise

    def reset(self, seed, levels=()):
        # The approved archive contains this pilot's actual randomized position and yaw.
        randomization = self.execution["collection_randomization"]
        if seed != randomization["seed"] or levels:
            raise ValueError("Use this reference archive's seed for the pilot pair")
        self.setup()
        if self.episode is not None:
            raise RuntimeError("Start a fresh B4 worker to avoid reusing SONIC controller history")
        self.scene.reset_clock()
        self.episode = dict(seed=seed, randomization=randomization)
        self._frame_index, self._next_frame_step = -1, 0
        self._recording = True
        return self.episode


class SonicTokenTransport:
    def __init__(self):
        self.streaming = False
        self.before_first_action = None
        self.startup_handoff = None

    @staticmethod
    def _until(robot, markers, send):
        deadline = time.monotonic() + 4.
        while time.monotonic() < deadline:
            send()
            repeat = time.monotonic() + .05
            while time.monotonic() < repeat:
                robot.process.poll()
                if all(marker in robot.process.tail for marker in markers):
                    return
                time.sleep(.001)
        missing = [marker.strip() for marker in markers if marker not in robot.process.tail]
        raise TimeoutError(f"SONIC acknowledgement missing: {', '.join(missing)}")

    def submit(self, robot, frame, token, send_token):
        if not self.streaming:
            from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message
            from humanoid_newton.env.robot import CONTROL_STEPS

            step = frame * CONTROL_STEPS
            previous_step = step - CONTROL_STEPS
            self._verify_handoff(robot, step, previous_step)
            packet = build_command_message(start=True, stop=False, planner=False)
            markers = (
                "[ZMQManager] Cleared planner buffer",
                "ZMQ STREAMING MODE: ENABLED",
            )
            self._until(robot, markers, lambda: robot._send(packet))
            self._verify_handoff(robot, step, previous_step)
            self.startup_handoff = {
                "planner_packet_retired": True,
                "queued_body_command": False,
                "queued_whole_body_motion": False,
                "sonic_planner_buffer_cleared": True,
                "sonic_streaming_acknowledged": True,
                "last_standing_control_step": previous_step,
            }
            latest = robot.latest_debug()
            self.before_first_action = -1 if latest is None else latest["index"]
        self._until(robot, (f"frame_index: {frame}\n",), lambda: send_token(robot, frame, token))
        if not self.streaming:
            self._verify_handoff(robot, step, previous_step)
            self.streaming = True
            robot.action_source_ready = True

    @staticmethod
    def _verify_handoff(robot, step, previous_step):
        with robot.lock:
            if robot._packet is not None or robot._packet_new or robot._motion is not None:
                raise RuntimeError("A planner packet or old motion stream is active at B4 action handoff")
            if (robot.lockstep_step != step or robot.clock.last_requested_policy_step != previous_step
                    or robot.clock.last_ack_step != previous_step):
                raise RuntimeError("B4 DDS advanced during the action handoff")


def applied_control_evidence(robot, control_step):
    from humanoid_newton.teleop.simulation_clock import MAGIC

    body_cmd_fields = ("q", "dq", "kp", "kd", "tau")
    with robot.bridge.low_cmd_lock:
        raw = robot.bridge.low_cmd
        receipt = tuple(raw.reserve[:3])
        expected = (MAGIC, control_step * 5, robot.clock.session)
        if receipt != expected:
            raise RuntimeError(f"Low command did not acknowledge control step {control_step}")
        motors = [[getattr(motor, key) for key in body_cmd_fields]
                  for motor in raw.motor_cmd[:len(robot.names)]]

    if robot.lockstep_step != control_step or robot.clock.last_ack_step != control_step:
        raise RuntimeError("Control evidence must be captured before its physics step")
    return {
        "control_step": control_step,
        "low_command_tick_ms": receipt[1],
        "motor_fields": body_cmd_fields,
        "motor_targets": motors,
        "hand_targets": robot.hand_cmd(),
        "hand_drive_targets_rad": robot._hand_goal,
    }


def wait_for_consumed_token(robot, step, token, previous, first_debug_after):
    """Pair the DDS acknowledgement with a fresh SONIC debug row while physics is stopped."""
    last_seen = previous if previous is not None else first_debug_after
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        robot.process.poll()
        debug = robot.latest_debug()
        if debug is not None and debug["index"] > last_seen:
            index = debug["index"]
            if previous is not None and index != previous + 1:
                raise RuntimeError(f"SONIC skipped a debug row at B4 step {step}: {previous} -> {index}")
            observed = np.asarray(debug["token_state"], dtype=np.float32)
            if np.array_equal(observed, token):
                return dict(sonic_debug_index=index, sonic_token=observed)
            if previous is not None:
                raise ValueError(f"SONIC consumed a different token at B4 step {step}, debug row {index}")
            # The pre-task DDS acknowledgement can arrive before its debug row.
            last_seen = index
        time.sleep(.001)
    raise TimeoutError(f"No fresh matching SONIC token at B4 step {step}, last debug row {last_seen}")


def send_token(robot, frame, token):
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

    packet = pack_pose_message({"token_state": np.asarray(token, dtype=np.float32).reshape(1, 64),
                                "frame_index": np.asarray([frame], dtype=np.int64)}, version=4)
    # RobotManager._send already holds the transport lock.
    robot._send(packet)


def json_default(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value {type(value).__name__}")


def save_start_comparison(current, reference):
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def frames(directory):
        with (directory / "frames.jsonl").open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    current_frames, reference_frames = frames(current), frames(reference)
    actual, expected = current_frames[0], reference_frames[0]
    fields = (
        "policy_state44", "base_pose_world", "measured_base_velocity",
        "measured_body_q", "measured_body_dq", "inspire_state",
        "joint_q_full", "articulation_q",
    )
    def max_errors(a_frame, b_frame, keys):
        errors = {}
        for key in keys:
            a, b = a_frame[key], b_frame[key]
            if isinstance(a, dict):
                if a.keys() != b.keys():
                    raise ValueError(f"Frame keys differ for {key}")
                a, b = [a[k] for k in sorted(a)], [b[k] for k in sorted(b)]
            a, b = np.asarray(a), np.asarray(b)
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Incompatible or nonfinite frame values for {key}")
            errors[key] = float(np.max(np.abs(a - b), initial=0.0))
        return errors

    errors = max_errors(actual, expected, fields)
    start, target = [read_json(p / "start.json") for p in (current, reference)]
    for key in ("door_angle_rad", "door_velocity_rad_s"):
        errors[key] = abs(start[key] - target[key])
    report = {
        "same_seed_and_randomization": start["randomization"] == target["randomization"],
        "same_profile": start["physics_profile"] == target["physics_profile"],
        "same_ready_frame": start["source_frame_index"] == target["source_frame_index"],
        "first_frame_max_abs_errors": errors,
    }
    with np.load(current / "training_start_native.npz", allow_pickle=False) as a, \
            np.load(reference / "training_start_native.npz", allow_pickle=False) as b:
        report["same_checkpoint_fields"] = set(a.files) == set(b.files)
        report["checkpoint_fields_equal"] = {
            key: bool(np.array_equal(a[key], b[key])) for key in sorted(set(a.files) & set(b.files))
        }
    report["same_hand_actuation_state"] = read_json(current / "start_hands.json") == read_json(
        reference / "start_hands.json")
    action_record = "first_action.json"
    if all((directory / action_record).exists() for directory in (current, reference)):
        action, prior = [read_json(d / action_record) for d in (current, reference)]
        report["same_first_action_timing"] = all(action[key] == prior[key] for key in
            ("control_step", "low_command_tick_ms", "relative_physics_step"))
        report["same_first_applied_action"] = all(action[key] == prior[key] for key in
            ("sonic_token", "motor_targets", "hand_targets", "hand_drive_targets_rad"))
    comparison = {
        "current_frames": len(current_frames),
        "reference_frames": len(reference_frames),
        "same_frame_clock": all(
            (a["frame_index"], a["physics_step"]) == (b["frame_index"], b["physics_step"])
            for a, b in zip(current_frames, reference_frames, strict=False)
        ) and len(current_frames) == len(reference_frames),
    }
    path_errors = dict.fromkeys(fields, 0.0)
    for a, b in zip(current_frames, reference_frames, strict=False):
        for key, error in max_errors(a, b, fields).items():
            path_errors[key] = max(path_errors[key], error)
    comparison["overlapping_frames_max_abs_errors"] = path_errors
    episode_result = "result.json"
    a, b = [read_json(directory / episode_result) for directory in (current, reference)]
    comparison.update(
        current_end_door_deg=a["end_door_deg"],
        reference_end_door_deg=b["end_door_deg"],
        current_consumed=a["actions_consumed"],
        reference_consumed=b["actions_consumed"],
    )
    report["trajectory_comparison"] = comparison
    if all((directory / CONTROL_TRACE_FILE).exists() for directory in (current, reference)):
        report["control_comparison"] = compare_control_traces(
            current / CONTROL_TRACE_FILE, reference / CONTROL_TRACE_FILE,
        )
    (current / "start_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prefix", default="source/")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--actions", type=Path)
    source.add_argument("--start-only", action="store_true")
    parser.add_argument("--profile", required=True, help="Registered physical profile verified for the B4 pilot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-start", type=Path, help="Compare against a completed pilot directory")
    parser.add_argument("--export-actions", action="store_true", help="Write a diagnostic LeRobot Parquet with the consumed rows")
    parser.add_argument("--skip-no-contact-after", type=float,
                        help="Candidate discovery only: stop a miss after this simulated time")
    args = parser.parse_args()
    if args.skip_no_contact_after is not None and (
        args.skip_no_contact_after < 7. or args.compare_start is not None or not args.export_actions
    ):
        parser.error("Early miss detection is only available in candidate discovery")
    if args.start_only and args.export_actions:
        parser.error("--export-actions needs a full action reference")
    with tarfile.open(args.archive) as bundle:
        execution = json.load(bundle.extractfile(args.prefix + "execution.json"))
        neutral = json.loads(next(bundle.extractfile(args.prefix + "controls.jsonl")))
        flow_paths = [name for name in bundle.getnames() if name.startswith("runtime_files/") and name.endswith("_flow.json")]
        flow_path = args.prefix + "flow_config.json"
        if flow_path not in bundle.getnames() and len(flow_paths) == 1:
            flow_path = flow_paths[0]
        flow = json.load(bundle.extractfile(flow_path))
        if "handle" not in flow:
            flow = json.loads((Path(__file__).parent / "fallback_flow.json").read_text())
    if args.start_only:
        actions = np.empty((0, ACTION_SIZE), dtype=np.float32)
    else:
        actions = (np.load(args.actions, allow_pickle=False) if args.actions.suffix == ".npy"
                   else read_episode_actions(args.actions))
    args.out.mkdir(parents=True)
    journal = ActionJournal()
    transport = SonicTokenTransport()
    with FridgeOpenPilot(execution, neutral, args.profile, args.out) as env:
        recorded = [] if args.export_actions else None
        applied_targets = {} if args.export_actions else None
        with (
            (args.out / "frames.jsonl").open("x", encoding="utf-8") as frames,
            (args.out / CONTROL_TRACE_FILE).open("x", encoding="utf-8") as controls,
        ):
            def record(frame):
                if recorded is not None:
                    recorded.append(frame)
                frames.write(json.dumps(frame, default=json_default) + "\n")

            ready_step = door_trace = None

            def start(ready, randomization):
                nonlocal ready_step, door_trace
                ready_step = ready.physics_step
                door_trace = DoorTrace(env.scene, HINGE, flow["handle"])
                from .training_start_snapshot import save_boundary

                robot = env.robot
                save_boundary(args.out, robot.view, ready.physics_step)
                (args.out / "neutral_control_trace.json").write_text(
                    json.dumps(robot.startup_trace, default=json_default), encoding="utf-8")
                actuator = vars(robot._actuator).copy()
                actuator["_pending"] = list(actuator["_pending"])
                hand_state = dict(actuator=actuator, drive=vars(robot._drive),
                                  command=robot.hand_cmd(), measured_cache=robot._hand_state,
                                  lockstep_step=robot.lockstep_step)
                (args.out / "start_hands.json").write_text(
                    json.dumps(hand_state, default=json_default, indent=2) + "\n", encoding="utf-8")
                report = dict(asdict(ready), randomization=randomization, thresholds=LIMITS,
                              consecutive_frames=STABLE_FRAMES, physics_profile=args.profile,
                              door_angle_rad=env.scene.joint_q(HINGE),
                              door_velocity_rad_s=float(env.scene.host("joint_qd")[
                                  env.scene._qd_start[env.scene.joint_index(HINGE)]
                              ]),
                              scene_physics=robot.verify_scene_physics(),
                              state44_source="current physics frame",
                              pre_action_control="neutral stand, fixed facing, arms and hand targets")
                (args.out / "start.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

            def submit(robot, control_id, token, send):
                first = not transport.streaming
                transport.submit(robot, control_id, token, send)
                if first:
                    control_step = robot.lockstep_step
                    physics_step = env.scene.physics_step

                    def audit_first_action():
                        if env.scene.physics_step != physics_step:
                            raise RuntimeError("B4 physics advanced before the first-action audit")
                        evidence = dict(robot.last_task_control, physics_step=physics_step)
                        evidence["relative_physics_step"] = physics_step - ready_step
                        evidence["checked_before_physics_step"] = True
                        evidence["startup_handoff"] = transport.startup_handoff
                        (args.out / "first_action.json").write_text(
                            json.dumps(evidence, default=json_default, indent=2) + "\n", encoding="utf-8")

                    robot.before_first_physics_step = audit_first_action

            def expert_rows(observation, size):
                frame = observation["frame_index"]
                return actions[frame:frame + size]

            def expect_control(step, token):
                env.robot.expected_task_control = (step, token, transport.before_first_action)

            aborted_miss = False

            def record_control(step, frame, token, _hand_target):
                nonlocal aborted_miss
                evidence = env.robot.last_task_control
                if evidence is None or evidence["control_step"] != step:
                    raise RuntimeError(f"B4 control period at physics step {step} was not captured")
                elapsed_s = (env.scene.physics_step - ready_step) * env.scene.dt_s
                event = dict(evidence, frame_index=frame, relative_physics_step=step - ready_step,
                             input_token=token, **door_trace.record(env.contacts, elapsed_s))
                controls.write(json.dumps(event, default=json_default) + "\n")
                if applied_targets is not None and frame not in applied_targets:
                    applied_targets[frame] = dict(
                        body_actuated_joints=np.asarray(evidence["motor_targets"])[:, 0],
                        left_hand=evidence["hand_targets"]["left"],
                        right_hand=evidence["hand_targets"]["right"],
                    )
                if (args.skip_no_contact_after is not None and elapsed_s >= args.skip_no_contact_after
                    and door_trace.first_handle_contact is None and door_trace.peak_deg < 2.):
                    aborted_miss = True
                    return True

            ready, used = run_b4_episode(
                env, execution["collection_randomization"]["seed"], (),
                expert_rows, submit, send_token,
                frames=len(actions), on_frame=record, on_ready=start, journal=journal,
                before_step=expect_control, on_step=record_control,
            )
        if recorded is not None and not aborted_miss:
            write_checked_episode(
                args.out / "episode_000000.parquet", recorded, journal, applied_targets, env.robot.names,
            )
        digest = None
        if args.actions is not None:
            with args.actions.open("rb") as payload:
                digest = hashlib.file_digest(payload, "sha256").hexdigest()
        report = {"start_frame": ready.source_frame_index, "start_physics_step": ready.physics_step,
                  "actions_consumed": used, **door_trace.summary(),
                  "actions_sha256": digest,
                  "rendering": False, "discovery_ended_without_handle_contact": aborted_miss}
        (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.compare_start is not None:
            save_start_comparison(args.out, args.compare_start)
        print(json.dumps(report))


if __name__ == "__main__":
    main()
