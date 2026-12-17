"""Write the archived stationary pose in the standard SONIC motion format."""
import csv
import math
from pathlib import Path

# The motion CSV uses SONIC's IsaacLab order, and the A7 archive uses MuJoCo order.
# Match mujoco_to_isaaclab in gear_sonic_deploy's policy_parameters.hpp.
MUJOCO_TO_ISAACLAB = (0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                       16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
REFERENCE_FRAMES = 50


def write_standing_reference(directory, neutral):
    directory = Path(directory)
    motion = directory / 'a7_recorded_neutral'
    motion.mkdir(parents=True, exist_ok=True)
    angles = neutral['reference']['full_body_row']
    height = neutral['observation_before']['floating_base_pose'][2]
    if len(angles) != 29 or not all(math.isfinite(v) for v in (*angles, height)):
        raise ValueError('A7 needs a finite archived standing pose')
    (motion / 'metadata.txt').write_text(f'Body part indexes:\n[0]\nTotal timesteps: {REFERENCE_FRAMES}\n')
    joints = [f'joint_{j}' for j in range(len(angles))]
    xyz = [f'body_0_{axis}' for axis in 'xyz']
    for name, headers, row in (
        ('joint_pos', joints, [angles[index] for index in MUJOCO_TO_ISAACLAB]),
        ('joint_vel', joints, [0.] * len(angles)),
        ('body_pos', xyz, [0., 0., height]),
        ('body_quat', [f'body_0_{axis}' for axis in 'wxyz'], [1., 0., 0., 0.]),
        ('body_lin_vel', xyz, [0.] * 3),
        ('body_ang_vel', xyz, [0.] * 3),
    ):
        with (motion / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows([row] * REFERENCE_FRAMES)
    return directory
