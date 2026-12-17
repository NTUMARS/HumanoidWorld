"""render_probe.py RUN_DIR OUT_PNG [--gen JSON | --case CATEGORY/KIND/VARIANT] [--frame policy|N]: the policy views
(head | chest) of one recorded frame of an a4 evaluation run, rendered again by the suite's live renderer
(a4_gen_cameras.GenGarmentCameras) with render-stage conditions: a quick look at A3 (floor), A7 (camera pitch) and
E (a kosmo environment) without running the simulation again. --gen: the renderer's options as JSON
(a4_generalization.render_options's result, or parts of it); --case: the options of that case.

    PYTHONPATH=src:evaluation/runners .venv_sim/bin/python evaluation/runners/task_data/a4/tools/generalization/render_probe.py \\
        <run dir> out.png --case E/cross_scene/10_080_residential_interior
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO/'evaluation/runners'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--gen', default=None)
    p.add_argument('--case', default=None)
    p.add_argument('--frame', default='policy')
    p.add_argument('--kosmo-dir', default=str(REPO/'data/kosmo_assets'))
    a = p.parse_args()
    import a4_generalization as g
    from a4_gen_cameras import GenGarmentCameras
    from humanoid_newton.rendering.garment_display import at_frames, read_states
    gen = json.loads(a.gen) if a.gen else {}
    if a.case:
        gen = g.render_options(g.forced_case(a.case, 0), scene_dir=a.kosmo_dir)
    episode = a.run/'episode'
    frames = [json.loads(line) for line in (episode/'frames.jsonl').read_text().splitlines() if line.strip()]
    k = (next(i for i, f in enumerate(frames) if f.get('stage') == 'policy') if a.frame == 'policy' else int(a.frame))
    with (episode/'states.jsonl').open() as stream:
        for i, line in enumerate(stream):
            if i == k:
                body_q = np.asarray(json.loads(line)['body_q'], float)
                break
    garments = at_frames(read_states(episode/'garment_states.npz'), [frames[k]['frame_index']])
    metadata = json.loads((episode/'metadata.json').read_text())
    work = Path(tempfile.mkdtemp(prefix='a4_render_probe_'))
    try:
        cameras = GenGarmentCameras(work, metadata, dict(body_q=body_q, garments=garments, gen=gen),
                                    colour_look_views=('ego_view', 'chest'))
        images = cameras.render(dict(index=0, body_q=body_q, particle_q=garments['positions'][0]))
        cameras.close()
        applied = json.loads((work/'generalization_applied.json').read_text())
    finally:
        shutil.rmtree(work, ignore_errors=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([images['ego_view'], images['chest']], 1)).save(a.out)
    print('RENDER_PROBE_DONE', a.out, json.dumps({k: (v if k != 'scene' else v.get('scene_id')) for k, v in applied.items()})[:300])


if __name__ == '__main__':
    main()
