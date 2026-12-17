"""Fixed A2 evaluation cases adapted from the A18 v2 protocol.

B draws new layouts inside the collection distribution. A/C/D/E are paired
with plain layouts. Kosmo E placements and payload identities are frozen in e_scenes.lock.json.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

COUNTS = dict(plain=50, A=100, B=50, C=50, D=50, E=50)
VISUAL = ('lighting', 'distractors', 'table_linen', 'colour_cast', 'overexposure', 'noise_blur', 'camera_pitch')
E_LOCK = json.loads(Path(__file__).with_name('e_scenes.lock.json').read_text())
SCENES = tuple(sorted(E_LOCK['scenes']))
if (len(SCENES) != 10 or len({s['environment'] for s in E_LOCK['scenes'].values()}) != 10
        or E_LOCK['repository']['id'] != 'humanoid-benchmark/kosmo_assets'):
    raise ValueError('E requires ten distinct owner Kosmo environments')
REFERENCE_PDF_SHA256 = '3dedd39d76e15633771d0de267d14b1a24bc073029e6f936350112f96a5fde4a'


def cases(version='e10_v1'):
    if version not in ('e10_v1', 'unique350_v2'):
        raise ValueError(f'Unknown A2 protocol: {version}')
    rows = []
    for category, count in COUNTS.items():
        for i in range(count):
            base = i % 50
            row = dict(id=f'{category}{i:03d}', category=category, index=i,
                       layout_seed=1050+i if category == 'B' else 1000+base,
                       policy_seed=200000+(50+i if category == 'B' else base),
                       paired_plain=None if category == 'B' else f'plain{base:03d}')
            params = {}
            if category == 'A':
                kind = VISUAL[i % len(VISUAL)]
                params = {
                    'lighting': dict(dome_scale=.15, key_rgb=[1., .72, .45], key_down_deg=35., key_side='robot_right'),
                    'distractors': dict(count=4, visual_only=True),
                    'table_linen': dict(repeat_m=.27, roughness=.85, z_offset_m=.0005, visual_only=True),
                    'colour_cast': dict(rgb_gains=[.72, .92, 1.28]),
                    'overexposure': dict(gain=2.),
                    'noise_blur': dict(blur_sigma_px=2.5, noise_sigma=18/255),
                    'camera_pitch': dict(extra_pitch_down_deg=12.),
                }[kind]
            elif category == 'B':
                kind = 'heldout_training_distribution'
            elif category == 'C':
                kind = 'cup_larger' if i % 2 == 0 else 'cup_smaller'
                params = dict(scale=1.15 if i % 2 == 0 else .85, anchor='bottom_center', mass_power=3, inertia_power=5)
            elif category == 'D':
                kind = 'arm_posture'
                params = dict(draw_seed=20261116+i, room_margin_m=.03, max_draws=64)
            elif category == 'E':
                kind = SCENES[i % len(SCENES)]
                spec = E_LOCK['scenes'][kind]
                params = dict(scene=kind, asset_repository=E_LOCK['repository']['id'],
                              revision=E_LOCK['repository']['revision'], environment=spec['environment'],
                              table_xy_m=spec['table_xy_m'], repeat=i // len(SCENES) + 1,
                              carry=['robot', 'a2_table', 'tumbler', 'tray'], transform='one rigid transform')
            else:
                kind = 'training_distribution'
            if version == 'unique350_v2':
                row.update(rollout_seed=2700000+len(rows), policy_seed=2700000+len(rows))
            rows.append(dict(row, kind=kind, parameters=params))
    return rows


def pick(case_id, version='e10_v1'):
    matches = [x for x in cases(version) if x['id'] == case_id]
    if len(matches) != 1:
        raise ValueError(f'Unknown A2 case {case_id!r}')
    return matches[0]


def smoke_cases():
    # One representative of every subkind, including every geometry and scene variant.
    selected = {}
    for row in cases():
        selected.setdefault((row['category'], row['kind']), row)
    return list(selected.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    lock = json.loads(Path(__file__).with_name('assets.lock.json').read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(schema_version=1, task='a2_cup_to_tray', fps=50,
        source_protocol='A18 generalization v2; task geometry adapted to A2',
        reference_pdf_sha256=REFERENCE_PDF_SHA256,
        assets=lock['repository'], counts=COUNTS, cases=cases(), smoke_ids=[x['id'] for x in smoke_cases()]), indent=2)+'\n')
    print(json.dumps(dict(cases=len(cases()), smoke=len(smoke_cases()), counts=dict(Counter(x['category'] for x in cases())))))


if __name__ == '__main__':
    main()
