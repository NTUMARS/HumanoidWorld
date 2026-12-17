"""A11 trials in fixed queue order: the published 70 with their recorded starts, then the rows parcel/extend_cases.py
added with a live start (parcel/live_start.py). Supplementary trials are excluded."""
import hashlib
import json
from pathlib import Path

from . import assets
from ..parcel import policy_start
from ..parcel.live_start import is_live


def cases():
    return json.loads(Path(__file__).with_name('cases.json').read_text())


def ordinary_cases():
    return [row for row in cases() if row['category'] == 'plain']


def generalization_cases():
    return [row for row in cases() if row['category'] != 'plain']


def adapt_limits(config):
    rand = config['randomization']
    limits = rand.pop('xy_limits_m')
    rand['limits'] = dict(object_xy_m=limits['L1'], robot_xy_m=limits['L3'])


def plan_row(source, case):
    """The case's seeds, conditions, configuration digest and start digest. A case with a live start uses the
    configuration and conditions of the published case with the same variant, and has no start digest."""
    name = case['case_id']
    plan = json.loads(assets.verify(source / 'official.json', assets.PLAN_SHA).read_text())
    if is_live(case):
        if case not in cases():
            raise ValueError(f'{name}: not in the A11 case list')
        same = next(item for item in plan if (item['group'], item['variant']) == (case['category'], case['variant']))
        return dict(same, case=name, seed=case['scene_seed'], layout_seed=case['layout_seed'],
                    inference_seed=case['inference_seed'], snapshot=None)
    row = next(item for item in plan if item['case'] == name)
    if case != dict(case_id=name, category=row['group'], variant=row['variant'], scene_seed=row['seed'],
                    layout_seed=row['layout_seed'], inference_seed=row['inference_seed']):
        raise ValueError(f'{name}: case differs from the published A11 protocol')
    return row


def load_case(source, case):
    """The case's plan row, task configuration and recorded start (None for a live start)."""
    name, row = case['case_id'], plan_row(source, case)
    config_sha = row['config_sha256']
    config = json.loads((source / 'configs' / (config_sha + '.json')).read_text())
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != config_sha:
        raise ValueError(f'{name}: changed task configuration')
    if is_live(case):
        return row, config, None
    start = source / 'starts' / name
    assets.verify(start / 'policy_start.json', row['snapshot'])
    saved = policy_start.load(start, dict(task='A11', layout_seed=row['layout_seed'], task_config_sha256=config_sha))
    return row, config, saved
