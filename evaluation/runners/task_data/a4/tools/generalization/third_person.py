"""Render third-person stills of the first A4 policy frame.

Trim the recording to the first policy frame, adding one frame for the clock.
Render it with the fixed world cameras for A4. The renderer uses recorded cloth particles to draw the garment.
Save each image to <out dir>/<camera>.png
and keep the trimmed recording in <out dir>/episode.

Cameras, in the room's wall frame (a4_generalization.py: the robot starts near (u -0.20, v -0.15) facing -u, the rack
stands at (u -1.90, v 0.35) before the window wall u -2.4): overview (from 2.3 m up behind the robot's right: the whole
robot, the walk, the rack and the window), rack (close on the rack and the garment); with `robot`, only `robot`
instead: 1.2 m in front of the robot's pelvis, looking back at its chest (the D arm postures).

    PYTHONPATH=src:evaluation/runners .venv_sim/bin/python evaluation/runners/task_data/a4/tools/generalization/third_person.py \\
        <run dir> <out dir> [robot]
"""
import json
import math
import shutil
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[6]/'evaluation/runners'))
import a4_generalization as g  # noqa: E402


def world(u, v, z):
    x, y = g.to_world([u, v])
    return (float(x), float(y), float(z))


CAMERAS = {
    'overview': (world(1.75, .95, 2.30), world(-1.25, .05, .60)),
    'rack': (world(-.55, -.45, 1.30), world(-1.88, .33, .85)),
}
argv = list(sys.argv[1:])
while '--camera' in argv:  # --camera NAME eu ev ez tu tv tz: another fixed camera in the wall frame (trying a view)
    i = argv.index('--camera')
    v = [float(x) for x in argv[i + 2:i + 8]]
    CAMERAS[argv[i + 1]] = (world(*v[:3]), world(*v[3:]))
    del argv[i:i + 8]
run, out = Path(argv[0]), Path(argv[1])
robot_cam = len(argv) > 2 and argv[2] == 'robot'
src = run/'episode'
frames = [line for line in (src/'frames.jsonl').read_text().splitlines() if line.strip()]
states = [line for line in (src/'states.jsonl').read_text().splitlines() if line.strip()]
k0 = next(i for i, line in enumerate(frames) if json.loads(line).get('stage') == 'policy')
ep = out/'episode'
if ep.exists():
    shutil.rmtree(ep)
ep.mkdir(parents=True)
shutil.copy(src/'metadata.json', ep/'metadata.json')
if (src/'garment_states.npz').is_file():
    shutil.copy(src/'garment_states.npz', ep/'garment_states.npz')
(ep/'frames.jsonl').write_text('\n'.join(frames[k0:k0 + 2]) + '\n')
(ep/'states.jsonl').write_text('\n'.join(states[k0:k0 + 2]) + '\n')
if robot_cam:  # in front of the pelvis along its own heading
    pose = json.loads(states[k0])['body_q'][0]
    px, py = pose[:2]
    qx, qy, qz, qw = pose[3:7]
    yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
    ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    eye = np.array([px, py]) + 1.20*ahead + .30*left
    CAMERAS = {'robot': ((float(eye[0]), float(eye[1]), 1.30), (float(px), float(py), .95))}

from humanoid_newton.rendering.episode_render import render_episode  # noqa: E402

render_episode(ep, views=('ego_view',), size=(960, 720), fps=30, world_cameras=CAMERAS)
for name in CAMERAS:
    with av.open(str(ep/f'{name}.mp4')) as container:
        Image.fromarray(next(container.decode(video=0)).to_ndarray(format='rgb24')).save(out/f'{name}.png')
print('THIRD_PERSON_DONE', run.name, 'policy frame', k0)
