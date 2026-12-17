"""Opt-in recording metadata for the registered G1 reference-PD controller.

Capturing these packets never sends a command or changes the physical model.
The native SONIC action remains a policy proposal, not the complete hybrid action.
"""
from copy import deepcopy
from pathlib import Path

from .recorder import write_json


G1_REFERENCE_PD_CONTRACT = 'g1_inspire_reference_pd_stance_v1'


def snapshot_reference_pd_command(robot) -> dict:
    """Snapshot the held planner input at the caller's existing physics frame."""
    if robot.arm_control != 'reference_pd':
        raise ValueError('This recording contract requires G1 reference_pd control')
    command = deepcopy(robot.held_command())
    command['coordinate_frame'] = 'world'
    command['planner_frame_yaw_rad'] = robot.planner_yaw
    cursor = robot.motion_frame()
    length = robot.motion_length()
    return dict(action_contract=G1_REFERENCE_PD_CONTRACT,
                planner_command=command,
                sonic_motion_frame=cursor,
                sonic_motion_phase=None if cursor is None else cursor/max(length-1, 1),
                body_control_mode=robot.arm_control)


def write_reference_pd_contract(episode: Path, *, task_config: dict,
                                actuation_schema: dict, source_manifest: dict | None) -> None:
    """Bundle small interpretation files for the existing hybrid sidecar exporter.

    Every referenced file stays inside this episode, as the shared exporter
    requires. This does not export a dataset or certify its trim calibration.
    """
    episode = Path(episode)
    if not episode.is_dir():
        raise ValueError('An existing recording episode directory is required')
    names = ['action_contract.json', 'task_config.yaml', 'actuation_schema.json']
    if source_manifest is not None:
        names.append('source_manifest.json')
    if any((episode/name).exists() for name in names):
        raise FileExistsError('Preserve existing recording-contract artifacts')
    import yaml
    (episode/'task_config.yaml').write_text(yaml.safe_dump(task_config, sort_keys=False), encoding='utf-8')
    write_json(episode/'actuation_schema.json', actuation_schema)
    if source_manifest is not None:
        write_json(episode/'source_manifest.json', source_manifest)
    write_json(episode/'action_contract.json', dict(
        contract=G1_REFERENCE_PD_CONTRACT,
        native_policy_action_is_complete=False,
        command_fields=['planner_command', 'arm_reference_applied', 'stance_reference_applied',
                        'arm_contact_force_reference', 'inspire_cmd', 'g1_debug.token_state'],
        measurement_fields=['joint_q_full', 'base_pose_world', 'inspire_state'],
        clock='Each frames.jsonl row and states.jsonl row share frame_index, physics_step and simulation time.',
        planner_coordinates='movement and facing_yaw are world-frame values; planner_frame_yaw_rad records the native conversion origin.',
        control_sampling='Recording samples delivered references at frame_fps; it is not every native control/solver tick.',
        native_last_action='Retains SONIC policy-proposal semantics; never relabel as the complete overridden command.',
        motion_reference_file=None,
        additional_reference_files=names[1:],
        source_manifest_present=source_manifest is not None,
        calibrated_trim_profile=False,
        scope='Hybrid recording interpretation, not a calibrated training-dataset release or native task-success certificate.'))
