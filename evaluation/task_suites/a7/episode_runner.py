"""Run expert collection, export replay, or policy inference on the same B4 clock."""
from __future__ import annotations


import numpy as np

from .policy_action import FPS, REPLAN_FRAMES, PolicyActionPlayer
from .stable_start import NeutralStartGuard, StableStartGate


def run_b4_episode(env, seed, levels, row_source, acknowledged_submit, send_token, *, frames,
                   on_frame, on_ready=None, journal=None, before_step=None, on_step=None,
                   minimum_ready_step=0, strict_budget=False):
    """Reset the randomized scene and use the same measured start for every action source.

    on_ready receives the trigger and reset metadata at the exact physics step, so it
    can save the original snapshot. on_frame records zero-based observations; row_source
    reads those observations (including policy_state44) and returns action rows.
    The requested frame count owns the action budget after startup.
    The normal B4 reset must configure the desired standing arm reference.
    """
    if env.frame_fps != FPS:
        raise ValueError(f'expected {FPS} Hz task frames, got {env.frame_fps}')

    from policy_client import state44

    if frames < 0:
        raise ValueError("The action frame count cannot be negative")

    # TaskEnv.reset advances its optional fixed settle before its first 30 Hz callback.
    # For B4 let the measured gate own this entire waiting period.
    run = env.run
    config = env.config
    episode = config.get("episode")
    limit = (episode or {}).get("max_duration_s")
    env.run = dict(run, settle_s=0.0)
    try:
        reset = env.reset(seed, levels)
    finally:
        env.run = run
    startup = NeutralStartGuard(env.robot)
    gate = StableStartGate(env.robot)
    startup_limit_s = 5.0

    latest_observation = None

    def record(raw):
        nonlocal latest_observation
        if not startup.retired:
            startup.verify()
        was_waiting = gate.ready is None
        ready = gate.observe(raw)
        if ready is not None and ready.physics_step < minimum_ready_step:
            gate.ready = None
            gate.consecutive = max(0, gate.consecutive - 1)
            return
        if ready is None:
            return
        if was_waiting and on_ready is not None:
            on_ready(ready, reset["randomization"])
        index = raw["frame_index"] - ready.source_frame_index
        if index < max(frames, 1):
            robot = env.robot
            hands = raw["inspire_state"]
            body_q = np.asarray(robot.obs["body_q"], dtype=float).copy()
            body_dq = np.asarray(robot.obs["body_dq"], dtype=float).copy()
            observation = state44(body_q, hands["left"], hands["right"], raw["base_pose_world"][3:])
            # The exporter reads these state keys from g1_debug. Take them from the
            # same physics frame as the DFX readings and images, alongside native debug.
            export_debug = dict(raw["g1_debug"] or {}, body_q=body_q.tolist(),
                                base_quat=raw["base_pose_world"][3:])
            latest_observation = dict(
                raw,
                g1_debug=export_debug,
                policy_state44=observation,
                measured_body_q=body_q,
                measured_body_dq=body_dq,
                measured_base_velocity=robot.base_velocity(),
                source_frame_index=raw["frame_index"],
                source_physics_step=raw["physics_step"],
                source_sim_time_s=raw["sim_time_s"],
                frame_index=index,
                physics_step=raw["physics_step"] - ready.physics_step,
                sim_time_s=raw["sim_time_s"] - ready.sim_time_s,
            )
            on_frame(latest_observation)

    def observation_at(frame):
        if latest_observation is None or latest_observation["frame_index"] != frame:
            raise RuntimeError(f"B4 action query has no matching observation at frame {frame}")
        return latest_observation

    env.on_frame.append(record)
    try:
        while gate.ready is None:
            if env.scene.sim_time_s >= startup_limit_s:
                raise RuntimeError(
                    f"Stable start was not reached within {startup_limit_s:g} s "
                    f"with a {gate.minimum_stable_s:g} s stability requirement"
                )
            startup.verify()
            env.control_period(1)
        startup.verify()
        if frames == 0:
            return gate.ready, 0
        if limit is not None:
            # The action loop owns its frame budget. TaskEnv still performs fall and task checks.
            env.config = dict(config, episode={k: v for k, v in episode.items() if k != "max_duration_s"})
        consumed = _execute_episode(
            env, observation_at, row_source, acknowledged_submit, send_token,
            frames=frames, ready=gate.ready, startup=startup, journal=journal,
            before_step=before_step, on_step=on_step, strict_budget=strict_budget,
        )
        return gate.ready, consumed
    finally:
        if limit is not None:
            env.config = config
        env.on_frame.remove(record)


def _execute_episode(env, observation_at, row_source, acknowledged_submit, send_token, *,
                     frames, ready, startup, journal=None, before_step=None, on_step=None,
                     strict_budget=False):
    """Use the first SONIC tick after the trigger and the original 30 Hz frame phase."""
    from humanoid_newton.env.robot import CONTROL_STEPS
    from humanoid_newton.env.task_env import frame_physics_step

    if frames < 1:
        raise ValueError("An episode needs at least one action frame")

    scene, robot = env.scene, env.robot
    absolute_starts = [
        frame_physics_step(ready.source_frame_index + frame, scene.dt_s, FPS)
        for frame in range(frames + 1)
    ]
    origin = ready.physics_step
    first_control_offset = scene.physics_step - origin
    if absolute_starts[0] != origin or not 0 <= first_control_offset < CONTROL_STEPS:
        raise ValueError("The ready observation must precede the first control tick by less than one period")
    starts = [step - origin for step in absolute_starts]
    player = PolicyActionPlayer(robot, send_token, acknowledged_submit, journal=journal)
    frame = 0
    # Do not start a 20 ms period that would step beyond the evaluation budget.
    stop_offset = starts[-1] - CONTROL_STEPS + 1 if strict_budget else starts[-1]
    for offset in range(first_control_offset, stop_offset, CONTROL_STEPS):
        while frame + 1 < frames and offset >= starts[frame + 1]:
            frame += 1
        time_s = offset * scene.dt_s
        if frame == player.next_query_frame:
            size = min(REPLAN_FRAMES, frames - frame)
            observation = observation_at(frame)
            hands = observation["inspire_state"]
            hand_anchor = np.r_[hands["left"], hands["right"]]
            rows = np.asarray(row_source(observation, size))
            if rows.ndim != 2 or not 1 <= len(rows) <= size:
                raise ValueError(f"Expected 1 to {size} action rows at frame {frame}, got {rows.shape}")
            player.start_chunk(frame, time_s, rows, hand_anchor)
        step = scene.physics_step
        if offset == first_control_offset:
            # First observation/inference may take time. Keep the neutral heartbeat
            # until its action is validated, then retire it under the transport lock.
            startup.retire()
        token, hand_target = player.execute(frame, time_s, robot.lockstep_step // CONTROL_STEPS)
        if before_step is not None:
            before_step(step, token)
        env.control_period(1)
        if step != origin + offset or scene.physics_step != step + CONTROL_STEPS:
            raise RuntimeError("The environment advanced an unexpected number of physics steps")
        if on_step is not None and on_step(step, frame, token, hand_target):
            break
    return frame + 1
