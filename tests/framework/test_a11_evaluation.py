"""CPU contract and scoring tests for the A11 release."""
from collections import Counter
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import yaml

from evaluation.task_suites.a11 import assets
from evaluation.task_suites.a11.cases import adapt_limits, cases, load_case
from evaluation.task_suites.a11.report import score
from evaluation.task_suites.prepare_runs import inference_seed_for_case, select_cases

ROOT = Path(__file__).resolve().parents[2]


def test_official_protocol():
    spec = yaml.safe_load((ROOT / 'evaluation/tasks/g1/a11.yaml').read_text())
    assert 'blocked' not in spec and spec['runner']['task'] == 'A11'
    plan = select_cases('A11', 'all')
    assert cases() == plan
    assert len({r['case_id'] for r in plan}) == len(plan) == 350
    assert Counter(r['category'] for r in plan) == spec['categories']
    rooms = Counter(r['variant'] for r in select_cases('A11', 'generalization', 'E'))
    assert len(rooms) == 5 and set(rooms.values()) == {10}
    assert sum('start' not in r for r in plan) == 70  # the published cases, with a recorded start
    for row in plan:
        assert inference_seed_for_case('A11', row['case_id']) == row['inference_seed']
    assert select_cases('A11', 'ordinary')[6]['layout_seed'] == 1122306


def test_shared_queue_dry_run(tmp_path):
    out = tmp_path / 'trial'
    result = subprocess.run(
        [sys.executable, 'evaluation/run.py', '--task', 'a11', '--policy', 'ACT/a11_grasp',
         '--dry-run', '--category', 'E', '--n', '1', '--out', str(out)],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
    )
    # The CLI prints the suite command. The suite's own dry run writes the queue inputs.
    module = 'evaluation.task_suites.run_suite'
    commands = [shlex.split(line[2:]) for line in result.stdout.splitlines() if line.startswith('+ ')]
    suite, = [cmd for cmd in commands if cmd[1:3] == ['-m', module]]
    subprocess.run([sys.executable, '-m', module, '--dry-run', *suite[3:]], cwd=ROOT, check=True)
    assert (out / 'runs.txt').read_text().split() == ['ACT/a11_grasp', '1110300', 'ACT/a11_grasp/E-001']
    seeds = json.loads((out / 'seeds.json').read_text())
    assert seeds['budget_s'] == 60
    assert seeds['cases'] == select_cases('A11', 'generalization', 'E')[:1]


def predicates(top='room/window_table_top', overlap=.80, released=True, drift=.025, pelvis=.68):
    return [
        dict(name='parcel_on_window_table', value=True, measured=dict(
            supported=True, footprint_overlap_fraction=overlap, contact_shapes=[top], support_surface=top)),
        dict(name='released', value=released),
        dict(name='feet_planted', value=True, measured={'max_unplanned_foot_drift_m': drift}),
        dict(name='standing', value=True, measured={'pelvis_z_m': pelvis}),
    ]


def test_dual_table_rule_and_boundaries():
    assert score(predicates())['success']
    assert score(predicates('room/window_side_table_top'))['success']
    for row in [predicates('room/floor'), predicates(overlap=.79999), predicates(released=False),
                predicates(drift=.025001), predicates(pelvis=.679)]:
        assert not score(row)['success']
    mixed = predicates()
    mixed[0]['measured']['contact_shapes'].append('room/floor')
    assert not score(mixed)['success']
    with pytest.raises(ValueError):
        score(predicates()[:-1])
    with pytest.raises(ValueError):
        score(predicates() + predicates()[:1])


def test_asset_conflicts_are_preserved(tmp_path):
    target = tmp_path / 'checkpoint'
    target.write_text('different')
    with pytest.raises(ValueError, match='preserving'):
        assets._place(tmp_path, 'checkpoint', None, '0' * 64, False)
    assert target.read_text() == 'different'
    with pytest.raises(ValueError, match='Unsafe'):
        assets._place(tmp_path, '../unexpected', None, '0' * 64, False)


@pytest.mark.skipif(not (assets.CACHE / 'official.json').exists(), reason='requires installed HF evaluation assets')
def test_all_archived_layouts_and_starts():
    from humanoid_newton.env.seed import resolve_episode
    from humanoid_newton.collect.recorder import dumps_line

    for case in cases():
        row, config, saved = load_case(assets.CACHE, case)
        if case.get('start') == 'live':
            assert saved is None and row['config_sha256'] and row['conditions']['variant'] == case['variant']
            continue
        assert saved['binding']['layout_seed'] == case['layout_seed']
        start = assets.CACHE / 'starts' / case['case_id'] / 'start.json'
        expected = json.loads(start.read_text())['randomization']['randomization']
        adapt_limits(config)
        episode = resolve_episode(config, row['layout_seed'], ['L1', 'L3'])
        assert json.loads(dumps_line(episode)) == expected


def test_receipt_required_for_success(tmp_path, monkeypatch):
    from evaluation.task_suites.a11 import report

    case = cases()[0]
    name = case['case_id']
    policy = 'ACT/a11_grasp'
    plan = tmp_path / 'official.json'
    plan.write_text(json.dumps([dict(
        case=name, group=case['category'], variant=case['variant'], seed=case['scene_seed'],
        layout_seed=case['layout_seed'], inference_seed=case['inference_seed'], snapshot='start',
        config_sha256='config')]))
    monkeypatch.setattr(assets, 'PLAN_SHA', assets.digest(plan))
    path = tmp_path / policy / name / 'policy_result.json'
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match='Missing A11 run receipt'):
        report.summarize(tmp_path, [case], policy, tmp_path)
    receipt = dict(task='A11', policy=policy, budget_s=60, cases=[case], checkpoint_sha256=assets.MODEL_SHA)
    (tmp_path / 'evaluation_protocol.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='No completed A11 result'):
        report.summarize(tmp_path, [case], policy, tmp_path)
    row = dict(case_id=name, category=case['category'], variant=case['variant'], seed=case['scene_seed'],
               layout_seed=case['layout_seed'], inference_seed=case['inference_seed'], snapshot='start',
               task='A11', policy=policy, status='completed', budget_s=60, sim_time_s=.4, action_fps=30,
               model_sha256=assets.MODEL_SHA, stop_reason='success', policy_queries=1,
               sonic_acknowledged_periods=20, predicates=predicates(), **score(predicates()),
               execution=dict(queries=1, control_periods=20, control_rate_hz=50, replan_frames=12),
               binding=dict(task='A11', policy=policy, case=name, seed=case['scene_seed'],
                            layout_seed=case['layout_seed'], inference_seed=case['inference_seed'],
                            checkpoint_sha256=assets.MODEL_SHA, task_config_sha256='config'),
               start=dict(sonic_history='live_settle', max_restored_state_error=0))
    path.write_text(json.dumps(row))
    assert report.summarize(tmp_path, [case], policy, tmp_path)['plain'] == dict(successes=1, total=1)
    for key, value in [('sonic_acknowledged_periods', 19), ('snapshot', 'wrong'), ('success', False),
                       ('start', dict(row['start'], sonic_history='wrong')), ('model_sha256', 'wrong'),
                       ('binding', dict(row['binding'], inference_seed=case['inference_seed'] + 1))]:
        path.write_text(json.dumps({**row, key: value}))
        with pytest.raises(ValueError):
            report.summarize(tmp_path, [case], policy, tmp_path)
