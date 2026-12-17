"""wake_test.py --scale S --output DIR [--seed N] [--seconds 3]: how still the (scaled) garment hangs once it is
simulated. A frozen garment hangs at its file's settled hang until a hand comes within 10 cm
(engine/home_soft/garment.py); a C case's hang is the registered one scaled
(tools/generalization/scaled_garment.py), which no simulation settled. Here the task's scene is built and reset as
an evaluation rollout does (a4_generalization.edit_config for the scale), the garment is woken at once with the robot
standing at its start, far from it, and the cloth is simulated for --seconds: the vertices' displacement from the
hang, the lowest point, the rack's motion, the garment's state. Writes DIR/wake_test.json.

    bwrap --dev-bind / / --unshare-net -- env PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/task_data/a4/tools/generalization/wake_test.py --scale 1.15 --output <dir>
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[6]/'evaluation/runners'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scale', type=float, default=1.)
    p.add_argument('--seed', type=int, default=230000)
    p.add_argument('--seconds', type=float, default=3.)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import a4_generalization as g
    from humanoid_newton.engine.home_soft import garment as runtime
    from humanoid_newton.env.registry import load_task
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    env = load_task('a4', dict(name='wake_test', output_dir=str(out), frame_fps=30))
    record = dict(scale=a.scale, seed=a.seed)
    if a.scale != 1.:
        case = dict(category='C', kind='larger_garment' if a.scale > 1 else 'smaller_garment',
                    params=dict(scale=a.scale), seed=a.seed)
        record['config'] = g.edit_config(env.config, case)
    env.setup()
    try:
        env.reset(a.seed, ['L1', 'L3'])
        scene, solver = env.scene, env.scene.garments
        cloth = solver.garments[0]
        rack = next(i for i, label in enumerate(scene.metadata()['body_labels']) if f'/objects/{cloth.stand}/' in label + '/')
        q0 = np.asarray(scene.host('particle_q'), float)[cloth.start:cloth.stop].copy()
        rack0 = np.asarray(scene.body_q(), float)[rack].copy()
        record.update(vertices=len(q0), mass_kg=cloth.mass_kg, hang_height_m=[float(q0[:, 2].min()), float(q0[:, 2].max())],
                      state_before=solver.states[0])
        solver.set_state(0, runtime.HANGING, 0.)
        period_s = 1./50.
        rows, marks = [], (.1, .25, .5, 1., 2., a.seconds)
        t = 0.
        for k in range(int(round(a.seconds/period_s))):
            env.control_period(1)
            t = (k + 1)*period_s
            if any(abs(t - m) < period_s/2 for m in marks):
                q = np.asarray(scene.host('particle_q'), float)[cloth.start:cloth.stop]
                d = np.linalg.norm(q - q0, axis=1)
                rows.append(dict(t_s=round(t, 2), moved_mean_m=round(float(d.mean()), 4),
                                 moved_max_m=round(float(d.max()), 4), lowest_m=round(float(q[:, 2].min()), 4),
                                 top_moved_m=round(float(d[cloth.pins].max()), 4), state=solver.states[0]))
                print(json.dumps(rows[-1]), flush=True)
        rack1 = np.asarray(scene.body_q(), float)[rack]
        record.update(rows=rows, rack_moved_m=round(float(np.linalg.norm(rack1[:3] - rack0[:3])), 5),
                      state_after=solver.states[0], events=solver.events[-5:])
    finally:
        (out/'wake_test.json').write_text(json.dumps(record, indent=1, default=float))
        env.close()
    print('WAKE_TEST_DONE', json.dumps(record.get('rows', [])[-1:]), flush=True)


if __name__ == '__main__':
    main()
