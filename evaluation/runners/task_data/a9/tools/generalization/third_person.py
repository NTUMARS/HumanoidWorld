"""Render third-person stills of the first A9 policy frame.

Trim the recording to the first policy frame, adding one frame for the clock.
Render it with the fixed world cameras for A9. Save each image to <out dir>/<camera>.png
and keep the trimmed recording in <out dir>/episode.

Cameras (the robot starts near (-3.19, -1.85) facing -x, the bin stands at (-5.16, -1.99) against the wall x -5.31):
overview (from 2.3 m up behind the robot's left, east of every B start: the whole robot, the walk and the bin; a
lower camera nearer the bin cut the robot off once it started 0.75 m back), bin (close on the bin and its pedal); with `robot`, only `robot` instead: 1.2 m in front of the robot's pelvis,
looking back at its chest (the D arm postures). --bin-scale S: the run is a C case, the bin is drawn scaled by S
(the renderer composes the scene through the loader scaled_bin.install wraps).

    PYTHONPATH=src:evaluation/runners .venv_sim/bin/python evaluation/runners/task_data/a9/tools/generalization/third_person.py \\
        <run dir> <out dir> [robot] [--bin-scale 1.15]
"""
import json
import shutil
import sys
from pathlib import Path

import av
from PIL import Image

CAMERAS = {
    'overview': ((-1.00, -2.75, 2.30), (-4.30, -2.00, .45)),
    'bin': ((-4.30, -2.85, .95), (-5.12, -1.99, .33)),
}
argv = list(sys.argv[1:])
bin_scale = None
if '--bin-scale' in argv:
    i = argv.index('--bin-scale')
    bin_scale = float(argv[i + 1])
    del argv[i:i + 2]
while '--camera' in argv:  # --camera NAME ex ey ez tx ty tz: another fixed world camera (trying a view)
    i = argv.index('--camera')
    v = [float(x) for x in argv[i + 2:i + 8]]
    CAMERAS[argv[i + 1]] = (tuple(v[:3]), tuple(v[3:]))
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
(ep/'frames.jsonl').write_text('\n'.join(frames[k0:k0 + 2]) + '\n')
(ep/'states.jsonl').write_text('\n'.join(states[k0:k0 + 2]) + '\n')
if robot_cam:  # the robot faces about -x at the start
    px, py, _ = json.loads(states[k0])['body_q'][0][:3]
    CAMERAS = {'robot': ((px - 1.20, py - .30, 1.30), (px, py, .95))}
if bin_scale:
    sys.path.insert(0, str(Path(__file__).resolve().parents[6]/'evaluation/runners'))
    import a9_gen_cameras
    a9_gen_cameras.install_scaled_bin(bin_scale)

from humanoid_newton.rendering.episode_render import render_episode  # noqa: E402

render_episode(ep, views=('ego_view',), size=(960, 720), fps=30, world_cameras=CAMERAS)
for name in CAMERAS:
    with av.open(str(ep/f'{name}.mp4')) as container:
        Image.fromarray(next(container.decode(video=0)).to_ndarray(format='rgb24')).save(out/f'{name}.png')
print('THIRD_PERSON_DONE', run.name, 'policy frame', k0)
