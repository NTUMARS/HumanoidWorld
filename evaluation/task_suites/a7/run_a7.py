"""Collect and evaluate cabinet closing through one SONIC/INSPIRE action executor."""
from __future__ import annotations

import argparse
import gc
from collections import deque
from dataclasses import asdict
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
from ..policy_socket import short_policy_directory
from ..sonic_runtime import controller_receipt, require_standard_sonic
from .action_dataset import ActionJournal, read_episode_actions, write_checked_episode
from .episode_runner import run_b4_episode
from .deterministic_start import deterministic_scene_setup, transfer_observation_buffers
from .capture_only import a7_capture_runtime
from .stable_start import LIMITS, STABLE_FRAMES
from .training_start_snapshot import restore_boundary, save_boundary
from .deterministic_runner import B4RobotManager, SonicTokenTransport, json_default, send_token
from .policy_action import FPS
from .policy_control import PolicyControl, terminal_success
from .scene_cases import prepare_execution, prepare_neutral, verify_hinge_start, visual_settings
from .room_transfer import context_for as room_transfer_context
from .cases import ordinary_cases, generalization_cases
from .. import task_config
from humanoid_newton.env.scene import SceneManager
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.runtime.project_catalog import load_project_task

HINGE = "lower_cabinets_left_3/physics/right_hinge"
PROMPT = "Use the right hand to close the open cabinet door, then withdraw."
STAND_FRAMES = 6
# Caller supplies the controller build compatible with the current simulator.
SONIC = None


def write_json(path, value):
    path.write_text(json.dumps(value, default=json_default, indent=2) + "\n")


def terminal_closure(periods):
    """Check the cabinet over the same terminal window in capture and evaluation."""
    end = periods[-1]["elapsed_s"]
    terminal = [p for p in reversed(periods) if p["elapsed_s"] >= end - .2]
    max_angle = max(p["angle_deg"] for p in terminal)
    hand_contact = any(p["hand_contact"] for p in terminal)
    return max_angle, hand_contact


class CabinetRobot(B4RobotManager):
    def verify_scene_physics(self):
        from .hinge_damping import apply_damping

        if not hasattr(self, "hinge_report"):
            model = self.view.solver.mj_model
            suffix = HINGE.replace("/", "_")
            matches = [idx for idx in range(model.njnt) if model.joint(idx).name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"expected one compiled A7 target hinge, got {len(matches)}")
            joint = matches[0]
            verify_hinge_start(self.execution["collection_randomization"]["initial_right_cabinet_deg"],
                               bool(model.jnt_limited[joint]), *model.jnt_range[joint])
            expected = self.execution["active_hinge_damping"]
            if not np.isclose(expected["native_gain"], .4):
                raise ValueError("Unexpected recorded damping")
            apply_damping(self.scene, self.view, HINGE, expected)
            hinge = self.scene.joint_index(HINGE)
            motor = self.scene._qd_start[hinge]
            compiled = float(self.scene.model.joint_target_kd.numpy()[motor])
            if not np.isclose(compiled, .4):
                raise ValueError(f"Expected 0.4 damping, got {compiled}")
            magnetic = self.execution["b10_cabinet_magnetic_capture"]
            cfg, = (c for c in self.scene.manager._joint_behaviors if c["joint_path"] == magnetic["joint"])
            assert cfg["kind"] == "magnetic_door" and cfg["hold_open_fraction"] == 0.0
            assert cfg["capture_only"] is True
            assert magnetic["joint"] in self.scene.manager._joint_behavior_runtime.joints
            capture = np.degrees(cfg["engage_fraction"] * abs(cfg["open_rad"] - cfg["closed_rad"]))
            np.testing.assert_allclose(capture, 2)
            for field in ("stiffness_nm_per_rad", "damping_nm_s_per_rad"):
                np.testing.assert_allclose(cfg[field], magnetic[field])
            self.hinge_report = dict(damping=compiled, capture_deg=float(capture),
                                     capture_only=cfg["capture_only"], dt=self.scene.dt_s)
        return self.hinge_report


def recorded_fixture_behaviors(definition):
    """Apply each USD fixture's original capture-specific joint properties."""
    from unittest.mock import patch
    from humanoid_newton.engine import scene_objects
    from humanoid_newton.engine.joint_behaviors import validate_joint_behavior

    configured = {fixture["name"]: fixture["joint_behaviors"]
                  for fixture in definition.get("fixed_objects", ()) if "joint_behaviors" in fixture}
    native = scene_objects.fixture_joint_behaviors

    def fixture_behaviors(source, body_root):
        specs = configured.get(body_root.rsplit("/", 1)[-1])
        if specs is None:
            return native(source, body_root)
        behaviors = []
        for recorded in specs:
            spec = dict(recorded)
            # main does not accept this A7-only option; validate its native fields.
            validate_joint_behavior({k: v for k, v in spec.items() if k != 'capture_only'})
            behaviors.append(dict(spec, joint_path=f"{body_root}/physics/{spec['joint']}"))
        return behaviors

    return patch.object(scene_objects, "fixture_joint_behaviors", fixture_behaviors)


class Cabinet(TaskEnv):
    read_contacts = False

    def __init__(self, source, out, case=None, config=None):
        super().__init__(dict(id="a7_cabinet_close_v2", scene="b10_cabinet_close",
                              physics_profile="eai_fridge_pico_collection_sole_outline", instruction=PROMPT,
                              layout=dict(keep_articulated=True), episode=dict(max_duration_s=30.)),
                         dict(out_dir=out, frame_fps=FPS))
        self.execution = json.loads((source / "execution.json").read_text())
        if config is not None:
            # configs/tasks/a7.yaml (or --task-config): the scene layout every case starts from
            self.execution = task_config.apply_layout(self.execution, config)
        if case is not None:
            self.execution = prepare_execution(self.execution, case)
        with (source / "controls.jsonl").open() as controls:
            self.neutral = json.loads(next(controls))
        if case is not None:
            self.execution, self.neutral = prepare_neutral(self.execution, self.neutral, case)
        self.start_index = json.loads((source / "simulation/index.json").read_text())
        self._period_contacts = set()
        self._nonhand_link_ticks = 0
        self._track_door = False

    def setup(self):
        if self.scene is not None:
            return
        out = self.run["out_dir"]
        self.scene = SceneManager(self.config, self.run, out)
        self.scene.profile, _ = load_project_task("eai_fridge_pico_collection_sole_outline", hand="inspire")
        self.scene.definition = self.execution["actual_initial_scene"]
        try:
            self.robot = CabinetRobot(self.scene, out, execution=self.execution, neutral=self.neutral)
            with (recorded_fixture_behaviors(self.scene.definition), a7_capture_runtime(),
                  room_transfer_context(self.execution.get("evaluation_case")),
                  deterministic_scene_setup(os.getenv("A7_GPU_DETERMINISTIC") == "1")):
                self.scene.build()
            if self.execution.get("evaluation_case", {}).get("variant", {}).get("kind") == "scene_transfer":
                for key, actual in (("body_labels", self.scene.labels), ("joint_labels", self.scene.joint_labels)):
                    original = [x for x in self.start_index[key] if "g1/" in x]
                    robot = [x for x in actual if "g1/" in x]
                    if not original or robot != original:
                        raise ValueError("robot label order mismatch: " + key)
            else:
                assert self.scene.labels == self.start_index["body_labels"]
                assert self.scene.joint_labels == self.start_index["joint_labels"]
            self.robot.start()
            hinge = self.scene.joint_index(HINGE)
            self.door_body = int(self.scene.model.joint_child.numpy()[hinge])
            mode = os.getenv('A7_FAST_NATIVE_CONTACTS', 'off')
            if mode not in ('off', 'check', 'on'):
                raise ValueError(f'Invalid A7_FAST_NATIVE_CONTACTS mode: {mode}')
            self.door_contact_ticks_checked = 0
            if mode != 'on':
                self.scene.enable_contacts()
            if mode != 'off':
                from .fast_door_contacts import DoorContactReader
                reader = DoorContactReader(self.scene, self.door_body)
                reader.read()
            original_step = self.scene.step

            def tracked_step():
                original_step()
                if not self._track_door:
                    return
                if mode == 'on':
                    hit = reader.read()
                else:
                    self.contacts = self.scene.read_contacts(self.scene.physics_step)
                    hit = self._door_contacts()
                    if mode == 'check':
                        new = reader.read()
                        if new != set(hit):
                            raise ValueError(f'Door contact reader mismatch at {self.scene.physics_step}: {new} versus {hit}')
                        self.door_contact_ticks_checked += 1
                self._period_contacts.update(hit)
                self._nonhand_link_ticks += sum(b >= 0 and b not in self.right_hand for b in hit)

            self.scene.step = tracked_step
            self.right_palm = {i for i, name in enumerate(self.scene.labels)
                               if name.endswith("/right_hand_base_link")}
            self.right_hand = {i for i, name in enumerate(self.scene.labels)
                               if "/g1/right_hand" in name or "/g1/right_wrist" in name}
            if not self.right_palm or not self.right_hand:
                raise ValueError("Cabinet contact bodies could not be resolved")
            np.testing.assert_allclose(self.angle(), self.execution["collection_randomization"]["initial_right_cabinet_deg"], atol=.03)
        except BaseException:
            self.close()
            raise

    def reset(self, seed, levels=()):
        if self.episode is not None or levels:
            raise RuntimeError("Run each randomized A7 start in a fresh process")
        self.setup()
        self.scene.reset_clock()
        self.episode = dict(seed=seed, randomization=self.execution["collection_randomization"])
        self._frame_index, self._next_frame_step, self._recording = -1, 0, True
        return self.episode

    def angle(self):
        return abs(float(np.degrees(self.scene.joint_q(HINGE))))

    def door_contacts(self):
        result = sorted(self._period_contacts)
        self._period_contacts.clear()
        return result

    def _door_contacts(self):
        hit = set()
        if self.contacts:
            for pair in self.contacts.pairs:
                if pair.body_a == self.door_body:
                    hit.add(pair.body_b)
                elif pair.body_b == self.door_body:
                    hit.add(pair.body_a)
        return sorted(hit)


def hand_checkpoint(robot):
    actuator = vars(robot._actuator).copy()
    actuator["_pending"] = list(actuator["_pending"])
    return dict(actuator=actuator, drive=vars(robot._drive), hand_command=robot.hand_cmd(),
                hand_goal=robot._hand_goal, hand_sensor=robot._hand_state, lockstep_step=robot.lockstep_step)


def restore_start(out, env, destination):
    robot = env.robot
    reference = json.loads((out / "hands_at_start.json").read_text())
    if robot.lockstep_step != reference["lockstep_step"]:
        raise ValueError("Replicate the original neutral history before restoring this A7 boundary")
    restore_boundary(out, robot.view, env.scene)
    robot.view.manager.get_control().mujoco.ctrl.assign(np.load(out / "native_ctrl.npy", allow_pickle=False))
    if os.getenv("A7_SAVE_OBSERVATION_BUFFERS") == "1":
        transfer_observation_buffers(destination, robot.view.solver, out)
    robot.obs = robot.view.prepare_obs()
    actuator = reference["actuator"]
    for key in ("speed_per_s", "_position", "last_command", "_target"):
        if actuator[key] is not None:
            actuator[key] = np.asarray(actuator[key], dtype=float)
    actuator["_pending"] = deque((time, np.asarray(x, dtype=float)) for time, x in actuator["_pending"])
    vars(robot._actuator).update(actuator)
    drive = reference["drive"]
    vars(robot._drive).update(_time=drive["_time"], offset={k: np.asarray(v, dtype=float) for k, v in drive["offset"].items()})
    robot._hand_cmd = {k: np.asarray(v, dtype=float) for k, v in reference["hand_command"].items()}
    robot._hand_goal = {k: np.asarray(v, dtype=float) for k, v in reference["hand_goal"].items()}
    cache = reference["hand_sensor"]
    robot._hand_state = (cache[0], {k: np.asarray(v, dtype=float) for k, v in cache[1].items()})
    report = json.loads((out / "start.json").read_text())
    if os.getenv("A7_RESTORE_HELD_COMMAND") == "1" and robot.lockstep_step % 4:
        # Recording may start between two DDS ticks. The remainder of that
        # period still uses the already acknowledged motor command.
        held = report["standing_control"][-1]
        if held["control_step"] != robot.lockstep_step // 4 * 4:
            raise ValueError("The recorded held motor command is from another control period")
        with robot.bridge.low_cmd_lock:
            low_cmd = robot.bridge.low_cmd
            if not robot.clock.ready(low_cmd, robot.lockstep_step):
                raise ValueError("No acknowledged motor command at the restored frame")
            for motor, values in zip(low_cmd.motor_cmd[:len(robot.names)], held["motor_targets"], strict=True):
                for field, value in zip(held["motor_fields"], values, strict=True):
                    setattr(motor, field, value)
    for key, observed in dict(body_q=robot.obs["body_q"], body_dq=robot.obs["body_dq"],
                              base_pose=robot.obs["floating_base_pose"], base_velocity=robot.base_velocity(),
                              initial_joint_q=env.scene.host("joint_q"), initial_joint_qd=env.scene.host("joint_qd")).items():
        np.testing.assert_array_equal(report[key], observed)
    return report


def run(source, out, action_source, policy_name=None, restore_from=None, case=None, *, policy_duration_s=60, config=None):
    inference_seed = None
    if policy_name:
        if case is None:
            raise ValueError('Model evaluation requires a case from the standard suite')
        from ..prepare_runs import inference_seed_for_case

        inference_seed = inference_seed_for_case('A7', case['case_id'])
        case = {**case, 'inference_seed': inference_seed, 'duration_s': policy_duration_s}
    if case is not None:
        if restore_from is not None:
            raise ValueError("randomized cases cannot restore a different initial snapshot")
        os.environ.update(visual_settings(case))
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    history = os.getenv("A7_EXACT_SONIC_HISTORY") == "1"
    require_standard_sonic()
    if policy_name and (history or restore_from is not None):
        raise ValueError("Model evaluation must start with the standard controller reset")
    out.mkdir(parents=True)
    if history:
        os.environ["SONIC_SIM_HISTORY_JOB"] = str(out / "sonic_history")
    else:
        os.environ.pop("SONIC_SIM_HISTORY_JOB", None)
    actions = None
    if action_source:
        actions = (np.load(action_source, allow_pickle=False) if action_source.suffix == ".npy"
                   else read_episode_actions(action_source))
        if actions.ndim != 2 or actions.shape[1] != 76 or not np.isfinite(actions).all():
            raise ValueError("Invalid SONIC/INSPIRE action rows")
    seed_actions = action_source is not None and action_source.suffix == ".npy"
    saved_standing = None
    if seed_actions and restore_from is not None:
        # Use the original stable action rows as well as the restored physics
        # snapshot. The freshly spun-up encoder can quantize the neutral token
        # differently before the saved decoder history is loaded.
        saved_standing = read_episode_actions(restore_from / "episode_000000.parquet")[:STAND_FRAMES]
        if saved_standing.shape != (STAND_FRAMES, 76) or not np.isfinite(saved_standing).all():
            raise ValueError("The reference checkpoint is missing its recorded standing actions")
    journal, transport = ActionJournal(), SonicTokenTransport()
    frames, periods, applied_targets = [], [], {}
    camera = policy = policy_control = None
    ready_step, first_stand = None, None
    control_aligned_start = os.getenv("A7_CONTROL_ALIGNED_START") == "1"
    minimum_ready_step = 280 if control_aligned_start else 267
    if restore_from is not None:
        minimum_ready_step = json.loads((restore_from / "start.json").read_text())["boundary"]["physics_step"]
    start_time = time.monotonic()
    with Cabinet(source, out, case=case, config=config) as env, short_policy_directory(out, prefix="a7_eval_") as policy_dir:
        randomization = env.execution["collection_randomization"]

        def ready(boundary, randomization):
            nonlocal ready_step, first_stand, camera, policy, policy_control
            ready_step = boundary.physics_step
            if control_aligned_start and ready_step % 4 != 0:
                raise ValueError("The first recorded frame must begin a SONIC control period")
            env._track_door = True
            robot = env.robot
            if restore_from is not None:
                restore_start(restore_from, env, out)
            elif os.getenv("A7_SAVE_OBSERVATION_BUFFERS") == "1":
                transfer_observation_buffers(out, robot.view.solver, None)
            save_boundary(out, robot.view, ready_step)
            np.save(out / "native_ctrl.npy", env.scene.manager.get_control().mujoco.ctrl.numpy(), allow_pickle=False)
            write_json(out / "hands_at_start.json", hand_checkpoint(robot))
            debug = robot.latest_debug()
            hands = robot.hand_cmd()
            first_stand = np.array([*debug["token_state"], *hands["left"], *hands["right"]], dtype=np.float32)
            assert first_stand.shape == (76,) and np.isfinite(first_stand).all()
            metadata = env.scene.metadata()
            metadata["scene"] = env.execution["actual_initial_scene"]
            write_json(out / "scene_metadata.json", metadata)
            write_json(out / "start.json", dict(
                boundary=asdict(boundary), stable_frames=STABLE_FRAMES, thresholds=LIMITS,
                sonic=controller_receipt(robot),
                randomization=randomization, body_q=robot.obs["body_q"], body_dq=robot.obs["body_dq"],
                base_pose=robot.obs["floating_base_pose"], base_velocity=robot.base_velocity(),
                hands=robot.hand_state(), hand_command=hands, door_angle_deg=env.angle(),
                initial_joint_q=env.scene.host("joint_q"), initial_joint_qd=env.scene.host("joint_qd"),
                standing_control=robot.startup_trace, gpu=gpu,
                solver_determinism=robot.view.solver._deterministic.name, **robot.verify_scene_physics()))
            if policy_name:
                import policy_client
                from .live_cameras import LiveCameraProcess
                from ..training_render import validate_assets

                validate_assets("A7", [case] if case is not None else None)
                policy = policy_client.PolicyClient(policy_dir, policy=policy_name, task=PROMPT)
                camera = LiveCameraProcess(out / "camera", dict(
                    metadata=metadata, first=dict(body_q=env.scene.body_q()),
                    steps_per_frame=2, target_body=env.scene.labels[env.door_body]))
                policy_control = PolicyControl(policy, camera, randomization["seed"],
                                               os.environ.get("A7_RGB_CONDITION", "normal"), inference_seed=inference_seed)

        def provider(obs, size):
            i = obs["frame_index"]
            if policy is not None:
                return policy_control(obs, size)
            if not seed_actions:
                return actions[i:i+size]
            rows = np.tile(first_stand, (size, 1))
            first_task = max(i, STAND_FRAMES)
            if saved_standing is not None and i < STAND_FRAMES:
                end = min(i + size, STAND_FRAMES)
                rows[:end-i] = saved_standing[i:end]
            if first_task < i+size:
                rows[first_task-i:] = actions[first_task-STAND_FRAMES:i+size-STAND_FRAMES]
            return rows

        def expect(step, token):
            if history and not periods:
                history_file = (restore_from or out) / "sonic_history.bin"
                operation = "restore" if restore_from else "capture"
                if restore_from and not history_file.is_file():
                    raise FileNotFoundError(history_file)
                (out / "sonic_history.request").write_text(
                    f"{env.robot.lockstep_step * 5} {operation} {history_file}\n")
            env.robot.expected_task_control = (env.robot.lockstep_step, token, transport.before_first_action)

        def observe_step(step, frame, token, hand):
            proof = env.robot.last_task_control
            if policy_control is not None:
                policy_control.record_execution(frame, token)
            angle = env.angle()
            contacts = env.door_contacts()
            elapsed = (env.scene.physics_step - ready_step) * env.scene.dt_s
            periods.append(dict(proof, relative_step=step-ready_step, frame=frame, elapsed_s=elapsed,
                                angle_deg=angle, palm_contact=bool(env.right_palm.intersection(contacts)),
                                hand_contact=bool(env.right_hand.intersection(contacts)),
                                hand_links=[env.scene.labels[b] for b in contacts if b in env.right_hand],
                                other_contacts=[env.scene.labels[b] for b in contacts if b not in env.right_hand and b >= 0]))
            if frame not in applied_targets:
                applied_targets[frame] = dict(body_actuated_joints=np.asarray(proof["motor_targets"])[:, 0],
                                              left_hand=hand[:6], right_hand=hand[6:])
            if frame == 0:
                env.first_action = transport.startup_handoff
            return False  # V4 evaluates the terminal door angle after the full policy budget.

        budget = (policy_duration_s * 30 if policy_name else len(actions)+(STAND_FRAMES if seed_actions else 0))
        def record(frame):
            if restore_from is not None and frame["frame_index"] == 0:
                from policy_client import state44
                live = env.frame_state()
                for key in ("base_pose_world", "body_q", "joint_q_full", "articulation_q", "object_pose", "inspire_state"):
                    frame[key] = live[key]
                hands = frame["inspire_state"]
                frame["g1_debug"]["base_quat"] = frame["base_pose_world"][3:]
                frame["policy_state44"] = state44(frame["measured_body_q"], hands["left"], hands["right"], frame["base_pose_world"][3:])
            if policy_control is not None:
                policy_control.record_measurement(frame["frame_index"], frame["inspire_state"])
            frames.append(frame)

        stop = "time_limit"
        # Long rollouts retain full frame and control dictionaries. A cyclic
        # collection in this process pauses the DDS heartbeat along with the
        # main thread. Defer it until the closed-loop stepping has stopped.
        defer_cyclic_gc = policy_name is not None and gc.isenabled()
        if defer_cyclic_gc:
            gc.disable()
        try:
            _, used = run_b4_episode(
                env, randomization["seed"], (), provider, transport.submit, send_token,
                frames=budget, on_frame=record, on_ready=ready, journal=journal,
                before_step=expect, on_step=observe_step, minimum_ready_step=minimum_ready_step,
                strict_budget=policy_name is not None)
        except ExpertFailure:
            if not policy_name or not periods:
                raise
            used = len(frames)
            stop = "fall"
        finally:
            if defer_cyclic_gc:
                gc.enable()
            if camera is not None:
                camera.close()
            if policy is not None:
                policy.close()
            with (out / "frames.jsonl").open("w") as stream:
                for frame in frames:
                    stream.write(json.dumps(frame, default=json_default, separators=(",", ":")) + "\n")
            with (out / "controls50.jsonl").open("w") as stream:
                for period in periods:
                    stream.write(json.dumps(period, default=json_default, separators=(",", ":")) + "\n")
        frames = frames[:used]
        if history and not (out / "sonic_history.ack").is_file():
            raise RuntimeError("SONIC did not acknowledge the first decoder history")
        if history and restore_from is not None and seed_actions:
            acknowledgement = (out / "sonic_history.ack").read_text().split()
            if len(acknowledgement) != 2 or acknowledgement[1] != "restore":
                raise RuntimeError("SONIC did not restore the requested collection history")
            shutil.copyfile(restore_from / "sonic_history.bin", out / "sonic_history.bin")
        palm_touch = next((p["elapsed_s"] for p in periods if p["palm_contact"]), None)
        first_closed = next((p["elapsed_s"] for p in periods if p["angle_deg"] < 2), None)
        terminal_max_angle, terminal_contact = terminal_closure(periods)
        start_delta = np.degrees(max(np.abs(frame["measured_body_q"][:15]-frames[0]["measured_body_q"][:15]).max()
                                     for frame in frames[:7]))
        report = dict(contact_cadence_hz=200, sonic_history_checkpoint=history, source=env.execution.get("collection_run_id", source.name), seed=randomization["seed"], policy=policy_name,
                      input_mode="reference" if seed_actions else "model" if policy_name else "parquet_replay",
                      recorded_standing_action_rows=0 if saved_standing is None else len(saved_standing),
                      frames=used, control_periods=len(periods), stable_ready_step=ready_step,
                      first_task_control_offset_steps=periods[0]["relative_step"],
                      first_02s_leg_waist_change_deg=float(start_delta), first_palm_contact_s=palm_touch,
                      first_closed_s=first_closed, first_right_hand_contact_s=next((p["elapsed_s"] for p in periods if p["hand_contact"]), None),
                      nonhand_door_contact_periods=sum(bool(p["other_contacts"]) for p in periods),
                      nonhand_door_contact_link_ticks=env._nonhand_link_ticks, terminal_door_deg=periods[-1]["angle_deg"],
                      min_door_deg=min(p["angle_deg"] for p in periods),
                      terminal_max_door_deg=terminal_max_angle,
                      terminal_hand_contact=terminal_contact,
                      first_action_handoff=env.first_action, fast_contact_checked_ticks=env.door_contact_ticks_checked, wall_s={"ended": time.monotonic()-start_time})
        report["success"] = (palm_touch is not None and first_closed is not None
                             and palm_touch <= first_closed and report["terminal_max_door_deg"] < 2
                             and not report["terminal_hand_contact"])
        if policy_name:
            report["stop_reason"] = stop
            report["terminal_door_deg"] = float(env.angle())
            report["success"] = terminal_success(report["terminal_door_deg"])
            report["success_metric"] = "terminal_door_deg_lt_2"
            from ..training_render import training_profile

            report["target_duration_s"] = policy_duration_s
            report["simulated_s"] = (env.scene.physics_step - ready_step) * env.scene.dt_s
            report["cyclic_gc_deferred_during_steps"] = defer_cyclic_gc
            report["scene_seed"] = randomization["seed"]
            report["inference_seed"] = inference_seed
            report["case"] = case
            report["camera_profile"] = training_profile("A7")
            report["policy_queries"] = policy_control.queries
            report["rgb_condition"] = policy_control.sensor.metadata
            write_json(out / "policy_result.json", report)
        if policy_name is None:
            write_checked_episode(out / "episode_000000.parquet", frames, journal, applied_targets, env.robot.names)
        write_json(out / "result.json", report)
        print(json.dumps(report, default=json_default), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="recorded A7 execution reference directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--seed", required=True, type=int, help="must match the planned case scene seed")
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--actions", type=Path)
    options.add_argument("--policy")
    parser.add_argument("--restore-from", type=Path)
    parser.add_argument('--budget-s', type=int, default=60)
    parser.add_argument('--task-config', type=Path, help='A7 task configuration (default configs/tasks/a7.yaml)')
    args = parser.parse_args()
    if args.budget_s <= 0:
        parser.error('--budget-s must be positive')
    # Historical direct replays may still refer to starts 051 through 100.
    cases = {c["case_id"]: c for c in ordinary_cases(count=100) + generalization_cases()}
    case_id = args.case_id.rsplit("/", 1)[-1]
    if case_id not in cases:
        parser.error(f"unknown A7 case: {args.case_id}")
    case = cases[case_id]
    if args.seed != case["scene_seed"]:
        parser.error("seed does not match the selected case")
    from ..preflight_assets import require_cases
    require_cases('A7', [case])
    run(args.source, args.output, args.actions, args.policy, args.restore_from, case=case, policy_duration_s=args.budget_s,
        config=task_config.load('A7', args.task_config))
