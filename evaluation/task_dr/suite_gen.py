"""Shared pieces of the per-task generalization suites (evaluation/b17_tray, evaluation/a5_box_trolley): the A10
protocol (evaluation/a10_dr/gen_a10_350.py) for a registered TaskEnv task run by evaluation/runners/task_policy_eval.py.

Every trial changes ONE factor against the task's base configuration on a base seed (B draws its own layouts):
  plain 50   base configuration, 50 held-out seeds
  A 100      appearance: light 15, distractors 15, floor 14, colour cast 14, over-exposure 14, blur + noise 14,
             camera pitch 14 (render stage / policy frames only: physics and the checker are untouched)
  B 50       spatial layout: wider L1 + L3 ranges, seeds screened on CPU (screen.py)
  C 50       geometry: the task object at two uniform scales (25 + 25)
  D 50       robot state: ten initial arm postures x five seeds (layout.robot_initial_joints_deg)
E (cross-scene) is per task and is written only by a suite that defines it.
A job row is [name, seed, task config, None, condition file], paths relative to the jobs file (dr_fast.py).
"""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'evaluation/a10_dr'))
import gen_a10_350 as a10  # noqa: E402  (light table, distractor pool, floor textures, colour gains)

# Ten initial arm postures (degrees), the A10 set (evaluation/a10_dr/task_configs/d).
POSTURES = {
    'd00_default': {},
    'd01_both_raised': {'left_shoulder_pitch_joint': -25, 'right_shoulder_pitch_joint': -25},
    'd02_both_back': {'left_shoulder_pitch_joint': 18, 'right_shoulder_pitch_joint': 18},
    'd03_elbows_bent': {'left_elbow_joint': 45, 'right_elbow_joint': 45},
    'd04_arms_out': {'left_shoulder_roll_joint': 18, 'right_shoulder_roll_joint': -18},
    'd05_arms_in': {'left_shoulder_roll_joint': -10, 'right_shoulder_roll_joint': 10},
    'd06_right_raised': {'right_shoulder_pitch_joint': -25, 'right_elbow_joint': 30},
    'd07_left_raised': {'left_shoulder_pitch_joint': -25, 'left_elbow_joint': 30},
    'd08_asym_reach': {'left_shoulder_pitch_joint': -18, 'left_shoulder_roll_joint': 12, 'left_elbow_joint': 25,
                       'right_shoulder_pitch_joint': 10, 'right_shoulder_roll_joint': -6},
    'd09_ready_pose': {'left_shoulder_pitch_joint': -12, 'left_shoulder_roll_joint': 8, 'left_elbow_joint': 35,
                       'right_shoulder_pitch_joint': -12, 'right_shoulder_roll_joint': -8, 'right_elbow_joint': 35},
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + '\n')


def real_asset(asset_id):
    """False when the asset's files in this checkout are git-LFS pointers (cannot be rendered)."""
    folder = REPO/'assets'/{'object': 'objects', 'articulated': 'articulated'}[asset_id.split(':')[0]]/asset_id.split(':')[1]/asset_id.split(':')[2]
    files = [p for p in folder.glob('*') if p.suffix in ('.usd', '.usdc', '.usda', '.glb')]
    return bool(files) and all(p.stat().st_size > 1024 for p in files)


class Suite:
    """here: the suite folder; base: the resolved base task configuration; base_seed: seeds base_seed+1..+50;
    regions: {key: (x0, x1, y0, y1)} free floor for display-only distractors (render stage; no collision);
    big_region / small_region: which region takes the large and the small items;
    floor: dict(center_xy_m, size_m) of the textured floor overlay; has_lights: the render stage has non-dome
    lights (else A1 changes the dome and the scan gain only); main_light_xy: A10-style main light, when has_lights."""

    def __init__(self, here, base, base_seed, *, regions, big_region, small_region, floor, has_lights=False,
                 main_light_xy=None, camera_pitch_deg=-12.0):
        self.here, self.base, self.base_seed = Path(here), base, int(base_seed)
        self.seeds = [self.base_seed + i for i in range(1, 51)]
        self.regions, self.big_region, self.small_region = regions, big_region, small_region
        self.floor, self.has_lights, self.main_light_xy = floor, has_lights, main_light_xy
        self.camera_pitch_deg = float(camera_pitch_deg)

    def tag(self, seed):
        return f's{seed - self.base_seed:02d}'

    # ------------------------------------------------------------ plain
    def build_plain(self):
        dump(self.here/'task_configs/base.json', self.base)
        dump(self.here/'jobs/plain_350.json', [[f'p_{self.tag(s)}', s, '../task_configs/base.json'] for s in self.seeds])

    # ------------------------------------------------------------ A
    def _distractor_sets(self, count=15, seed=20261209):
        rng = np.random.default_rng(seed)
        pool = {k: v for k, v in a10.POOL.items() if v[0] is None or real_asset(v[0])}
        big = [k for k in ('fridge_silver', 'fridge_black', 'fridge_compact', 'clothes_rack', 'tote', 'floor_washer', 'bin') if k in pool]
        small = [k for k in ('tote_half', 'reserved', 'side_table', 'bin', 'tote', 'floor_washer') if k in pool]
        if not big or not small:
            raise RuntimeError('no renderable distractor asset in this checkout (git-LFS pointers?)')
        sets = []
        for k in range(count):
            chosen = [(big[k % len(big)], self.big_region), (small[k % len(small)], self.small_region)]
            if k % 3 != 2:
                chosen.append((big[(k + 3) % len(big)] if k % 2 else small[(k + 2) % len(small)], self.big_region))
            items = []
            for j, (key, region) in enumerate(chosen):
                asset, radius = pool[key]
                x0, x1, y0, y1 = self.regions[region]
                if x1 - x0 < 2*radius or y1 - y0 < 2*radius:
                    continue
                for _ in range(200):
                    xy = [round(float(rng.uniform(x0 + radius, x1 - radius)), 3),
                          round(float(rng.uniform(y0 + radius, y1 - radius)), 3)]
                    if all(math.dist(xy, o['position_xy_m']) >= radius + pool[o['_key']][1] + .1 for o in items):
                        items.append(dict(name=f'{key}_{j}', asset_id=asset, position_xy_m=xy,
                                          yaw_deg=round(float(rng.uniform(-180, 180)), 1), _key=key))
                        break
            if not items:
                raise RuntimeError(f'distractor set {k}: nothing fits the regions')
            sets.append([{a: b for a, b in item.items() if a != '_key'} for item in items if item['asset_id']])
        return sets

    def build_a(self):
        out = self.here/'conditions/A'
        rows, presets = [], {}

        def row(name, condition_file):
            seed = self.seeds[len(rows) % 50]
            rows.append([f'{name}_{self.tag(seed)}', seed, '../task_configs/base.json', None,
                         f'../conditions/A/{condition_file}'])
        for k, (offset, main_gain, gain, temperature, dome) in enumerate(a10.A1, 1):
            name = f'a1_light_{k:02d}'
            presets[name] = dict(light_intensity_scale=1.0, light_temperature_k=None,
                                 scan_rgb_gain=a10.a1_scan_gain(gain, temperature), camera_exposure_ev=None)
            lights = dict(intensity_scale=gain, temperature_k=temperature, dome_intensity_scale=dome)
            if self.has_lights:
                lights['main_light'] = dict(nearest_xy_m=self.main_light_xy, offset_m=offset, intensity_scale=main_gain)
            dump(out/f'{name}.json', dict(schema_version=1, name=name, category='A1',
                 note='Lights re-gained and re-coloured, dome changed' + (', main light moved and boosted' if self.has_lights else
                      ' (this render stage has a dome light only)') + '; the unlit scan follows through a mild display '
                      'gain (a1_appearance.json).',
                 appearance=dict(config='a1_appearance.json', preset=name), display=dict(lights=lights)))
            row(name, f'{name}.json')
        dump(out/'a1_appearance.json', dict(schema_version=1, algorithm='scene_appearance_v1',
             description='A1 lighting conditions: scan RGB gain only (lights are edited by the display conditions).',
             presets=presets))
        for k, items in enumerate(self._distractor_sets(), 1):
            name = f'a2_distractor_{k:02d}'
            dump(out/f'{name}.json', dict(schema_version=1, name=name, category='A2',
                 note='Registered objects added to the render stage only (no collision), off the working path.',
                 display=dict(distractors=items)))
            row(name, f'{name}.json')
        k = 0
        for variant in range(2):
            for texture, repeat in a10.TEXTURES:
                k += 1
                name = f'a3_floor_{k:02d}'
                dump(out/f'{name}.json', dict(schema_version=1, name=name, category='A3',
                     note='Textured floor overlay over the working area, render stage only (4 mm above the scan floor).',
                     display=dict(floor_overlay=dict(texture=texture, repeat_m=repeat*(1. if variant == 0 else .5),
                                                     roughness=.6 if variant == 0 else .3, **self.floor))))
                row(name, f'{name}.json')
        for k, gain in enumerate(a10.A4_GAINS, 1):
            name = f'a4_colorcast_{k:02d}'
            dump(out/f'{name}.json', dict(schema_version=1, name=name, category='A4',
                 note='Per-channel RGB gain on the policy frames.', image=dict(rgb_gain=gain)))
            row(name, f'{name}.json')
        dump(out/'a5_overexposure.json', dict(schema_version=1, name='a5_overexposure', category='A5',
             note='+1 EV in linear light with highlight clipping, on the policy frames.', image=dict(exposure_ev=1.0)))
        for k in range(1, 15):
            row(f'a5_overexpose_{k:02d}', 'a5_overexposure.json')
        for k in range(1, 15):
            name = f'a6_blurnoise_{k:02d}'
            dump(out/f'{name}.json', dict(schema_version=1, name=name, category='A6',
                 note='Gaussian blur sigma 2.5 px then Gaussian noise sigma 18/255 on the policy frames.',
                 image=dict(blur_sigma_px=2.5, noise_sigma=18.0, noise_seed=k)))
            row(name, f'{name}.json')
        dump(out/'a7_camera_pitch.json', dict(schema_version=1, name='a7_camera_pitch', category='A7',
             note=f'Head and chest camera mounts pitched {abs(self.camera_pitch_deg):g} degrees further down.',
             display=dict(camera_pitch_deg=dict(head=self.camera_pitch_deg, chest=self.camera_pitch_deg))))
        for k in range(1, 15):
            row(f'a7_campitch_{k:02d}', 'a7_camera_pitch.json')
        assert len(rows) == 100 and len({r[0] for r in rows}) == 100
        dump(self.here/'jobs/A_350.json', rows)

    # ------------------------------------------------------------ B
    def build_b(self, config):
        dump(self.here/'task_configs/b_wide.json', config)
        screen = self.here/'screen_b.json'
        if not screen.exists():
            print('B: task_configs/b_wide.json written; run screen.py, then this again for jobs/B_350.json')
            return
        selected = json.loads(screen.read_text())['selected'][:50]
        if len(selected) < 50:
            print(f'B: screen_b.json has {len(selected)} seeds (stale?); run screen.py, then this again')
            return
        dump(self.here/'jobs/B_350.json', [[f'b_wide_{seed}', seed, '../task_configs/b_wide.json'] for seed in selected])

    # ------------------------------------------------------------ C
    def build_c(self, scaled):
        """scaled(scale) -> the base configuration with the task object at that uniform scale."""
        rows = []
        for scale, seeds in ((1.10, self.seeds[:25]), (0.90, self.seeds[25:])):
            tag = f'{round(scale*100):03d}'
            dump(self.here/f'task_configs/c_scale{tag}.json', scaled(scale))
            rows += [[f'c{tag}_{self.tag(s)}', s, f'../task_configs/c_scale{tag}.json'] for s in seeds]
        dump(self.here/'jobs/C_350.json', rows)

    # ------------------------------------------------------------ D
    def build_d(self):
        rows = []
        for j, (name, joints) in enumerate(POSTURES.items()):
            config = copy.deepcopy(self.base)
            if joints:  # on top of the base's own start posture, if the suite sets one (A29)
                start = config['layout'].get('robot_initial_joints_deg') or {}
                config['layout']['robot_initial_joints_deg'] = {**start, **joints}
            dump(self.here/f'task_configs/d/{name}.json', config)
            rows += [[f'{name}_{self.tag(s)}', s, f'../task_configs/d/{name}.json'] for s in self.seeds[5*j:5*j + 5]]
        assert len(rows) == 50
        dump(self.here/'jobs/D_350.json', rows)
