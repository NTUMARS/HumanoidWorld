"""Release portability, paired starts, seed isolation and ordinary-first gates."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from evaluation.task_suites.collection_tasks import case_table, selected_cases
from evaluation.task_suites.collection_queue import phase_verdict


@pytest.mark.parametrize('task,definition', [('A2','policy_seed * 100000'),('A26','rollout_seed + 1234')])
def test_public_plan_labels_the_actual_query_seed_mapping(task, definition, tmp_path, monkeypatch):
    import sys
    from evaluation.task_suites.run_suite import main
    monkeypatch.setattr(sys,'argv',['run_suite','--task',task,'--policy','ACT/test',
                                    '--out',str(tmp_path),'--prepare-only'])
    assert main()==0
    plan=json.loads((tmp_path/'seeds.json').read_text())
    assert plan['policy_seed_protocol']=='collection_query_frame_v1'
    assert plan['inference_seed_definition']==definition
    assert plan['scope']=='standard' and len(plan['cases'])==350
    for case in plan['cases']:
        expected=case['policy_seed']*100000 if task=='A2' else case['seed']+1234
        assert case['inference_seed']==expected


@pytest.mark.parametrize('task', ['A2', 'A26'])
def test_unique_rollouts_and_balanced_complete_suite(task):
    rows = case_table(task)
    assert Counter(r['category'] for r in rows) == dict(plain=50, A=100, B=50, C=50, D=50, E=50)
    assert len({r['scene_seed'] for r in rows}) == 350
    assert len({r['inference_seed'] for r in rows}) == 350
    e = [r for r in rows if r['category'] == 'E']
    assert len(Counter(r['kind'] for r in e)) == 10
    assert set(Counter(r['kind'] for r in e).values()) == {5}
    assert len(selected_cases(task, 'ordinary')) == 50
    assert len(selected_cases(task, 'generalization')) == 300
    assert len(selected_cases(task, 'generalization', 'E')) == 50


@pytest.mark.parametrize('case_id', ['plain000', 'A000', 'B000', 'C000', 'C001', 'D000', 'E000', 'E049'])
def test_a2_new_rng_preserves_legacy_layout_draw(case_id):
    from evaluation.a2.protocol import pick
    from evaluation.a2.conditions import prepare
    from humanoid_newton.env.seed import resolve_episode
    old = pick(case_id, 'e10_v1')
    new = pick(case_id, 'unique350_v2')
    a, _ = prepare(old)
    b, run = prepare(new)
    start_a = resolve_episode(a, old['layout_seed'], ['L1', 'L3'])
    start_b = resolve_episode(b, new['rollout_seed'], ['L1', 'L3'])
    for field in ('position_xy_m', 'yaw_deg'):
        np.testing.assert_allclose(start_a['robot_start'][field], start_b['robot_start'][field], atol=1e-12)
    for key in start_a['free_bodies']:
        for field in ('position_m', 'rotation_deg'):
            np.testing.assert_allclose(start_a['free_bodies'][key][field], start_b['free_bodies'][key][field], atol=1e-12)
    assert run['a2_rollout_seed'] != old['layout_seed']


def test_legacy_a2_remains_a_distinct_reproducible_protocol():
    old = case_table('A2', 'e10_v1')
    assert len({r['scene_seed'] for r in old}) == 100
    assert old[0]['scene_seed'] == old[50]['scene_seed'] == 1000
    assert old[0]['inference_seed'] == old[50]['inference_seed'] == 20000000000
    assert case_table('A2')[0]['protocol'] == 'unique350_v2'


def test_ordinary_gate_never_treats_infrastructure_as_task_failure():
    failure = dict(invalid=False, success=False)
    assert phase_verdict([failure]*50) == 'complete'
    assert phase_verdict([failure]*29+[dict(invalid=True, success=False)]) == 'infrastructure_error'


def test_runtime_install_preserves_different_existing_assets_and_rejects_escape(tmp_path, monkeypatch):
    from evaluation import collection_install as install
    monkeypatch.setattr(install, 'ROOT', tmp_path)
    path = tmp_path/'assets/switch.usdc'
    path.parent.mkdir()
    path.write_bytes(b'existing original')
    archive = tmp_path/'runtime.zip'
    payload = b'release'
    record = dict(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('assets/switch.usdc', payload)
    with pytest.raises(ValueError, match='changed release input'):
        install.extract_runtime(archive, {'assets/switch.usdc': record})
    assert path.read_bytes() == b'existing original'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../escape', payload)
    with pytest.raises(ValueError, match='Unsafe'):
        install.extract_runtime(archive, {'../escape': record})


def test_runtime_installer_hydrates_only_the_matching_lfs_pointer(tmp_path, monkeypatch):
    from evaluation import collection_install as install
    monkeypatch.setattr(install, 'ROOT', tmp_path)
    payload = b'original collection asset'
    sha = hashlib.sha256(payload).hexdigest()
    target = tmp_path/'tray.usdc'
    target.write_text(f'version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {len(payload)}\n')
    archive = tmp_path/'runtime.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('tray.usdc', payload)
    install.extract_runtime(archive, {'tray.usdc': dict(size=len(payload), sha256=sha)})
    assert target.read_bytes() == payload


def test_trace_rejects_shifted_commands_and_nonuniform_physics(tmp_path):
    from evaluation.task_suites.collection_trace import validate
    episode=tmp_path/'episode';episode.mkdir()
    (episode/'metadata.json').write_text(json.dumps(dict(frame_fps=50,dt_s=.005)))
    states=[dict(sim_time=i*.02,physics_step=4*i) for i in range(3)]
    actions=[dict(frame=i,physics_step=4*i) for i in range(2)]
    def write():
        (episode/'states.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in states))
        (tmp_path/'actions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in actions))
    write();assert validate(tmp_path)['passed']
    actions[1]['physics_step']=5;write()
    with pytest.raises(ValueError,match='pre-command'):
        validate(tmp_path)
    actions[1]['physics_step']=4;states[2]['physics_step']=9;write()
    with pytest.raises(ValueError,match='20 ms'):
        validate(tmp_path)
    states[2]['physics_step']=8;states[2]['sim_time']=.2;write()
    with pytest.raises(ValueError):
        validate(tmp_path)


def test_startup_pins_original_motion_and_rejects_contamination(tmp_path, monkeypatch):
    from evaluation.task_suites import collection_startup as startup
    monkeypatch.setattr(startup, 'ROOT', tmp_path)
    (tmp_path/'evaluation').mkdir()
    motion='original'
    prefix='whole_body_controller/gear_sonic_deploy/reference/example/'
    file=tmp_path/prefix/motion/'reference.csv'
    file.parent.mkdir(parents=True);file.write_bytes(b'original main reference')
    record=dict(size=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (tmp_path/'evaluation/collection_releases.json').write_text(json.dumps(dict(A2=dict(startup_motion=motion))))
    (tmp_path/'evaluation/collection_startup_files.json').write_text(json.dumps({motion:{str(file.relative_to(tmp_path)):record}}))
    directory,expected=startup.prepare('A2')
    assert expected==motion and [p.name for p in directory.iterdir()]==[motion]
    assert (directory/motion).resolve()==file.parent
    log=tmp_path/'controller/sonic/sonic.log';log.parent.mkdir(parents=True)
    log.write_text('Started with motion: original (paused at frame 0)\n')
    assert startup.verify(tmp_path,motion)['passed']
    log.write_text('Started with motion: another (paused at frame 0)\n')
    with pytest.raises(ValueError,match='Actual SONIC'):
        startup.verify(tmp_path,motion)
    (directory/'extra').mkdir()
    with pytest.raises(ValueError,match='only the pinned'):
        startup.prepare('A2')
    (directory/'extra').rmdir();file.write_bytes(b'mutated reference')
    with pytest.raises(ValueError,match='pinned main-owned'):
        startup.prepare('A2')
