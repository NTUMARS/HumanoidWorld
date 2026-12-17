"""CPU contract checks for the B1 replay path and the Kosmo visual intervention."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'evaluation/runners')]
import b1_generalization as suite
import b1_gen_eval as dispatcher
import b1_policy_eval as runner


def test_seeds_and_rooms():
    cases = [dispatcher.pick_case(['--seed', str(i)]) for i in range(210000, 210300)]
    assert all(dispatcher.pick_case(['--seed', str(i)]) is None for i in range(200000, 200050))
    assert Counter(c['category'] for c in cases) == dict(A=100, B=50, C=50, D=50, E=50)
    rooms = Counter(c['params']['scene'] for c in cases if c['category'] == 'E')
    assert len(rooms) == 5 and rooms == {s: 10 for s in suite.E_SCENES}
    assert {s[:2] for s in rooms} == {'02', '11', '12', '14', '20'}
    for i, case in enumerate(cases):
        assert case['seed'] == 210000+i
        assert (case['category'] == 'E') == (i % 60 >= 50)
    # The pre-migration A-D cases (main 5b411f37), in the original seed order.
    legacy = [x for x in suite.PIPELINE if x[0] != 'E']
    digest = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    assert digest == 'd9dfd9e86ce6ce2028bc9d5cc645ed5841ea499311c3effbcda436fb09e75621'


def test_missing_or_wrong_room_fails_before_simulation(tmp_path, monkeypatch):
    case = suite.suite_case(210050)
    monkeypatch.delenv('HB_KOSMO_ASSETS_DIR', raising=False)
    with pytest.raises(ValueError, match='HB_KOSMO_ASSETS_DIR'):
        suite.render_options(case)
    with pytest.raises(FileNotFoundError):
        suite.render_options(case, tmp_path)
    target = tmp_path/suite.kosmo_manifest()[case['params']['scene']]['usd']
    target.parent.mkdir(parents=True)
    target.write_bytes(b'wrong archive')
    with pytest.raises(ValueError, match='Unverified'):
        suite.render_options(case, tmp_path)


def test_expert_uses_recorded_seed_and_action_clock():
    assert dispatcher.pick_case(['--replay-episode', '0']) is None
    with pytest.raises(SystemExit):
        dispatcher.pick_case(['--replay-episode', '1', '--gen-case', 'E/cross_scene/1'])
    ep = dict(token30=np.array([[0.], [1.]]), hands=np.array([[0.2], [0.3]]),
              token50=np.array([[0.], [4.], [1.]]), commands=np.array([[0.5], [0.6], [0.7]]),
              frame_at_tick=np.array([0, 0, 1]))
    assert [tuple(float(a[0]) for a in runner.replay_action(ep, i, 30, 'measured30')) for i in range(3)] == [
        (0., .2), (0., .2), (1., .3)]
    assert tuple(float(a[0]) for a in runner.replay_action(ep, 1, 50, 'command50')) == (4., .6)
    with pytest.raises(IndexError):
        runner.replay_action(ep, 3, 30, 'measured30')


def test_shared_queue_binds_all_cases_and_seeds(tmp_path, monkeypatch):
    from evaluation.task_suites import prepare_runs, run_suite
    from evaluation.task_suites.b1.cases import kosmo_files
    monkeypatch.delenv('HB_SHARPA11_DIR', raising=False)
    monkeypatch.delenv('HB_KOSMO_ASSETS_DIR', raising=False)
    policy = 'ACT/b1v2_b512_s4000'
    cases = prepare_runs.select_cases('B1', 'all')
    rows = prepare_runs.prepare('B1', 'all', [policy])
    assert run_suite.task_runner('B1') == 'evaluation/runners/b1_gen_eval.py'
    assert len(cases) == len(rows) == 350
    for i, (case, row) in enumerate(zip(cases, rows)):
        name, seed, path = row.split()
        assert name == policy and path == f"{policy}/{case['case_id']}"
        args = ['--case-id', path, '--seed', seed, '--kosmo-dir', str(tmp_path)]
        actual = dispatcher.pick_case(args)
        assert args == ['--seed', seed, '--inference-seed', str(42+i)]
        assert (actual is None) == (i < 50)
        if actual:
            assert actual['category'] == case['category']
    assert os.environ['HB_KOSMO_ASSETS_DIR'] == str(tmp_path.resolve())
    assert len(kosmo_files(cases)) == 5
    assert not kosmo_files(cases[:50])
    e = prepare_runs.prepare('B1', 'generalization', [policy], 'E')
    assert len(e) == 50 and e == [row for row in rows if '/E0' in row]
    assert dispatcher.fixed_case(e[0].split()[-1], 210050)[1] == 142


def test_case_overrides_fail_closed():
    for extra in (['--gen-case', 'E/cross_scene/0'], ['--inference-seed', '9'], ['--replay-episode', '0']):
        with pytest.raises(SystemExit):
            dispatcher.pick_case(['--case-id', 'normal_001', '--seed', '200000', *extra])
    with pytest.raises(SystemExit, match='requires seed'):
        dispatcher.pick_case(['--case-id', 'normal_001', '--seed', '210050'])


def test_checkpoint_provenance(tmp_path):
    from evaluation.task_suites.b1.checkpoints import verify
    data = b'abc'
    model = dict(revision='test', files={'model.pt': dict(size=3, sha256=hashlib.sha256(data).hexdigest()),
                                          'config.json': dict(size=3, git_blob=hashlib.sha1(b'blob 3\x00abc').hexdigest())})
    for name in model['files']:
        (tmp_path/name).write_bytes(data)
    verify(tmp_path, model)
    for name in model['files']:
        (tmp_path/name).write_bytes(b'xyz')
        with pytest.raises(ValueError, match='differs'):
            verify(tmp_path, model)
        (tmp_path/name).write_bytes(data)


def test_layout_drift_rejected():
    v = dict(dx_m=0., dy_m=0., dyaw_deg=0.)
    ep = dict(seed=123, meta=dict(randomization=dict(robot=v, rice=v)))
    with pytest.raises(ValueError, match='rice dx_m'):
        runner.check_replay_layout(ep, dict(L3=v, L1=dict(rice_ball=dict(v, dx_m=.001))))


@pytest.mark.skipif(not os.getenv('HB_KOSMO_ASSETS_DIR'), reason='Requires the five pinned Kosmo files')
@pytest.mark.parametrize('sid', suite.E_SCENES)
def test_room_composes_in_usd(tmp_path, sid):
    from pxr import Usd, UsdGeom
    import b1_gen_cameras as camera
    path = tmp_path/'probe.usda'
    stage = Usd.Stage.CreateNew(str(path))
    for name in (*suite.KEEP_OBJECTS, 'other'):
        UsdGeom.Xform.Define(stage, f'{camera.ENV}/objects/{name}')
    UsdGeom.Xform.Define(stage, f'{camera.ENV}/gaussian_background')
    stage.GetRootLayer().Save()
    del stage
    case = next(suite.suite_case(210000+i) for i, (c, _, p) in enumerate(suite.PIPELINE)
                if c == 'E' and p['scene'] == sid)
    opts = suite.render_options(case)
    camera.edit_stage(path, opts)
    stage = Usd.Stage.Open(str(path))
    room = stage.GetPrimAtPath('/GeneralizationScene/Gaussians')
    assert room and len(room.GetChildren()) > 0
    assert not stage.GetCompositionErrors()
    def visible(relative):
        prim = stage.GetPrimAtPath(f'{camera.ENV}/{relative}')
        return UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
    assert all(visible(f'objects/{n}') for n in suite.KEEP_OBJECTS)
    assert not visible('objects/other') and not visible('gaussian_background')
    xf = UsdGeom.XformCache().GetLocalToWorldTransform(room.GetParent())
    assert np.isfinite(np.asarray(xf)).all()
    assert np.allclose(np.asarray(xf)[3, :3], opts['scene']['translate_m'], atol=1e-6)


def test_door_opening_matches_signed_hinge():
    track = [dict(body_q=[0.], base=[0., 0.], rice=[0., 0., 0.], door_deg=d) for d in (-105., -15., 0.)]
    sim = dict(measured_body_q=np.zeros((3, 1)), base_pose_world=np.zeros((3, 2)),
               rice_pose_world=np.zeros((3, 3)), door_deg=np.array([105., 10., 0.]))
    assert runner.replay_comparison(track, sim)['door_err_deg'] == dict(mean=1.6667, max=5., end=0.)
