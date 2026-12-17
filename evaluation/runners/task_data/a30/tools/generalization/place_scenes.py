"""place_scenes.py SCENE_DIR: for each Sharpa scene, the placement of the a30 task (E cross scene, visual swap) whose
task footprint holds the fewest occupied 10 cm cells of the scene's collision surfaces between 5 cm and 1.8 m; writes
SCENE_DIR/placements_a30.json (read by a30_generalization.render_options). b1's tool (b6's method and obstacle
sampling) with the a30 start and footprint: candidates are every capture-trajectory point of candidate_cameras.json
(walkable floor) x 8 headings (view heading + k x 45 deg); the footprint (task world) x 5.3..7.3, y -3.2..-0.6: the
start area, the walk round the shoe cabinet and the stand.
"""
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

NOMINAL = np.array([5.86, -1.07]); NOMINAL_YAW = -73.0
BOX = ((5.3, 7.3), (-3.2, -0.6))
B6_TOOL = Path(__file__).resolve().parents[3]/'b6/tools/generalization/place_scenes.py'


def main():
    spec = importlib.util.spec_from_file_location('b6_place_scenes', B6_TOOL)
    b6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b6)
    root = Path(sys.argv[1])
    result = {}
    for d in sorted(p for p in root.iterdir() if (p/'scene.usdc').is_file() and (p/'candidate_cameras.json').is_file()):
        obs = b6.obstacles(d/'scene.usdc')[:, :2]
        best = None
        for view in json.loads((d/'candidate_cameras.json').read_text()):
            eye, target = np.asarray(view['eye'][:2]), np.asarray(view['target'][:2])
            base = math.degrees(math.atan2(*(target - eye)[::-1]))
            for k in range(8):
                phi = NOMINAL_YAW - (base + 45*k)
                c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
                w = (obs - eye) @ np.array([[c, -s], [s, c]]).T + NOMINAL
                sel = (w[:, 0] > BOX[0][0]) & (w[:, 0] < BOX[0][1]) & (w[:, 1] > BOX[1][0]) & (w[:, 1] < BOX[1][1])
                inside = len(np.unique(np.floor(w[sel]/.1).astype(np.int64), axis=0)) if sel.any() else 0
                if best is None or inside < best['inside']:
                    best = dict(view=int(view['index']), view_name=view['name'], extra_yaw_deg=45.*k, inside=inside)
        result[d.name] = best
        print(d.name, best, flush=True)
    (root/'placements_a30.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
