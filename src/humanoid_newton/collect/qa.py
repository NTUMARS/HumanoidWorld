"""Acceptance gates of a collected episode, computed from its recorded evidence and written to ``qa.json``.

An episode is accepted when all gates pass:

- ``task_success``: the task's ``run_reward()`` was true and the expert finished without ExpertFailure or error
  (``result.json``);
- ``props_unmoved``: no recorded object moved from its first-frame pose by ``prop_tolerance_m`` or more at any
  frame (props must not move; checked as < 0.5 cm). Objects the task is meant to move are
  listed in the task config under ``qa.movable_objects`` (exact label or last path component(s));
- ``robot_standing``: the pelvis (``base_pose_world`` z) stays at or above ``min_pelvis_z_m`` on every frame (collect
  profile ``qa.min_pelvis_z_m``; a task that squats sets its own ``qa.min_pelvis_z_m`` in its config);
- ``recording``: at least one frame, contiguous ``frame_index``, a base pose on every frame, and SONIC's
  ``g1_debug`` on every frame from the first one carrying it (leading frames before SONIC publishes are trimmed by
  the export; a gap later would break the action stream).

Manual checks (contact sheet, prop clearance, video review) cannot be decided here; ``qa.json`` lists
them as ``pending`` so nobody mistakes the automatic gates for them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .recorder import FRAMES_FILE, RESULT_FILE, read_jsonl, write_json

QA_FILE = 'qa.json'
DEFAULT_PROP_TOLERANCE_M = 0.005
DEFAULT_MIN_PELVIS_Z_M = 0.6

MANUAL_CHECKS = (
    {'check': 'contact_sheet', 'status': 'pending',
     'how': 'render the episode (hb render) and review a contact sheet with one tile per 2 s with state/action '
            'overlay, plus a close-up of any failure or contact (every trial)'},
    {'check': 'prop_clearance', 'status': 'pending',
     'how': 'PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python '
            'evaluation/runners/eai_prop_clearance.py <episode_dir> (eai props; reads states.jsonl + metadata.json), '
            'plus close-up frames of every prop near the robot'},
    {'check': 'video_review', 'status': 'pending',
     'how': 'watch the rendered views with common sense before metrics: natural, smooth human-like motion (full '
            'strides, elbows off the ribs, both hands open while walking), hands clear of moving fixtures, no frozen '
            'splat ghosts of moved props'},
)


def _movable(label: str, movable: tuple[str, ...]) -> bool:
    # a whole path segment matches, so an instance name covers every body of a multi-body prop (as props_unmoved)
    return any(f'/{name.strip("/")}/' in f'/{label}/' for name in movable)


def _angle_deg(q0, q1) -> float:
    """Rotation angle between two unit quaternions given as w x y z."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = abs(float(np.dot(q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1))))
    return float(np.degrees(2.0 * np.arccos(min(1.0, dot))))


def props_check(frames: list[dict], *, tolerance_m: float, movable=()) -> dict:
    movable = tuple(movable)
    first = frames[0].get('object_pose') or {}
    per_object, ignored = {}, []
    for label, pose0 in first.items():
        if _movable(label, movable):
            ignored.append(label)
            continue
        p0 = np.asarray(pose0[:3], float)
        worst_d, worst_frame, worst_rot, missing = 0.0, 0, 0.0, None
        for frame in frames:
            pose = (frame.get('object_pose') or {}).get(label)
            if pose is None:  # a recorded object vanished: cannot show it stayed put
                missing = frame.get('frame_index')
                break
            d = float(np.linalg.norm(np.asarray(pose[:3], float) - p0))
            worst_rot = max(worst_rot, _angle_deg(pose0[3:7], pose[3:7]))
            if d > worst_d:
                worst_d, worst_frame = d, frame.get('frame_index')
        per_object[label] = {'max_displacement_m': worst_d, 'at_frame': worst_frame, 'max_rotation_deg': worst_rot,
                             **({'missing_from_frame': missing} if missing is not None else {})}
    worst = max(per_object.items(), key=lambda item: item[1]['max_displacement_m'], default=(None, None))
    passed = all(v['max_displacement_m'] < tolerance_m and 'missing_from_frame' not in v for v in per_object.values())
    return {'passed': passed, 'tolerance_m': tolerance_m, 'checked': len(per_object), 'ignored': ignored,
            'worst': worst[0], 'max_displacement_m': worst[1]['max_displacement_m'] if worst[1] else 0.0,
            'per_object': per_object,
            **({} if first else {'note': 'no object poses recorded: nothing to check'})}


def articulation_report(frames: list[dict]) -> dict:
    """Largest change of each recorded articulation joint (rad or m); reported, not gated (task-dependent)."""
    first = frames[0].get('articulation_q') or {}
    out = {}
    for name, q0 in first.items():
        values = [(frame.get('articulation_q') or {}).get(name, q0) for frame in frames]
        out[name] = float(max(abs(float(v) - float(q0)) for v in values))
    return out


def standing_check(frames: list[dict], *, min_pelvis_z_m: float) -> dict:
    heights = [(frame['base_pose_world'][2], frame.get('frame_index')) for frame in frames]
    low, at = min(heights)
    return {'passed': bool(low >= min_pelvis_z_m), 'min_pelvis_z_m': float(low), 'at_frame': at,
            'threshold_m': min_pelvis_z_m}


def recording_check(frames: list[dict]) -> dict:
    issues = []
    if not frames:
        return {'passed': False, 'frames': 0, 'issues': ['no frames recorded']}
    indices = [frame.get('frame_index') for frame in frames]
    if any(b != a + 1 for a, b in zip(indices, indices[1:])):
        issues.append('frame_index is not contiguous')
    if any(frame.get('base_pose_world') is None for frame in frames):
        issues.append('base_pose_world missing on some frames')
    has_debug = [frame.get('g1_debug') is not None for frame in frames]
    leading = next((i for i, flag in enumerate(has_debug) if flag), None)
    if leading is None:
        issues.append('no g1_debug on any frame (SONIC never published)')
    elif not all(has_debug[leading:]):
        issues.append('g1_debug missing after SONIC started publishing')
    return {'passed': not issues, 'frames': len(frames), 'leading_frames_without_g1_debug': leading,
            'issues': issues}


def evaluate_episode(episode_dir: Path, *, prop_tolerance_m: float = DEFAULT_PROP_TOLERANCE_M,
                     min_pelvis_z_m: float = DEFAULT_MIN_PELVIS_Z_M, movable_objects=(), write: bool = True) -> dict:
    """Run the gates on ``episode_dir`` (result.json + frames.jsonl); write qa.json; return it."""
    episode_dir = Path(episode_dir)
    result = json.loads((episode_dir / RESULT_FILE).read_text())
    frames_path = episode_dir / FRAMES_FILE
    frames = read_jsonl(frames_path) if frames_path.exists() else []
    checks = {
        'task_success': {'passed': bool(result.get('success')), 'reward': result.get('reward'),
                         'stop_reason': result.get('stop_reason'), 'expert_failure': result.get('expert_failure'),
                         'predicates': result.get('predicates')},
        'recording': recording_check(frames),
    }
    if frames and all(frame.get('base_pose_world') is not None for frame in frames):
        checks['robot_standing'] = standing_check(frames, min_pelvis_z_m=min_pelvis_z_m)
        checks['props_unmoved'] = props_check(frames, tolerance_m=prop_tolerance_m, movable=movable_objects)
    else:
        checks['robot_standing'] = {'passed': False, 'note': 'no base poses recorded'}
        checks['props_unmoved'] = {'passed': False, 'note': 'no frames recorded'}
    failed = [name for name, check in checks.items() if not check['passed']]
    qa = {'accepted': not failed, 'failed': failed, 'checks': checks,
          'articulation_max_change': articulation_report(frames) if frames else {},
          'pending_manual': [dict(item) for item in MANUAL_CHECKS]}
    if write:
        write_json(episode_dir / QA_FILE, qa)
    return qa
