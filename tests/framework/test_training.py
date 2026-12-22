"""CPU tests of training/: data views, the action-MSE protocol, checkpoint rules and the idle-hand normalization.

They use a small synthetic dataset and need neither a GPU nor an upstream checkout.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

pa = pytest.importorskip('pyarrow')
import pyarrow.parquet as pq  # noqa: E402

from training import check_data, launchers, paths, train  # noqa: E402
from training.common import metrics, steps  # noqa: E402
from training.common.data import G1_BODY_JOINTS, Source, read_jsonl, spans, write_json, write_jsonl  # noqa: E402
from training.common.monitor import Monitor  # noqa: E402
from training.fastwam import normalization  # noqa: E402

LENGTHS = (40, 33, 35)
HAND = ['pinky', 'ring', 'middle', 'index', 'thumb_bend', 'thumb_rotation']


def video(path, frames):
    av = pytest.importorskip('av')
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('mpeg4', rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        for i in range(frames):
            image = np.full((48, 64, 3), 4 * i, np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    """Three G1 episodes; the left hand is idle: open, with a measured jitter of 1e-4."""
    root, rng = tmp_path_factory.mktemp('data') / 'toy', np.random.default_rng(0)
    (root / 'meta').mkdir(parents=True)
    columns = {'observation.state': 41, 'observation.inspire_left_hand_state': 6,
               'observation.inspire_right_hand_state': 6, 'observation.projected_gravity': 3, 'action.motion_token': 64,
               'teleop.inspire_left_hand_cmd': 6, 'teleop.inspire_right_hand_cmd': 6}
    names = {'observation.state': list(G1_BODY_JOINTS) + [f'hand_{i}' for i in range(12)]}
    features = {k: dict(dtype='float32', shape=[n], names=names.get(k, HAND if n == 6 else None))
                for k, n in columns.items()}
    features.update({k: dict(dtype='float32' if k == 'timestamp' else 'int64', shape=[1], names=None)
                     for k in ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')})
    features.update({f'observation.images.{c}': dict(dtype='video', shape=[48, 64, 3], names=None)
                     for c in ('ego_view', 'chest', 'third_person')})
    stats, offset = [], 0
    for e, n in enumerate(LENGTHS):
        data = {k: rng.uniform(0.1, 0.9, (n, width)).astype(np.float32) for k, width in columns.items()}
        data['observation.inspire_left_hand_state'] = (1 - 1e-4 * rng.random((n, 6))).astype(np.float32)
        data['teleop.inspire_left_hand_cmd'] = np.ones((n, 6), np.float32)
        low = dict(timestamp=(np.arange(n) / 30 + 0.01 * (e == 1)).astype(np.float32), frame_index=np.arange(n),
                   episode_index=np.full(n, e), index=offset + np.arange(n), task_index=np.zeros(n, np.int64))
        target = root / f'data/chunk-000/episode_{e:06d}.parquet'
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({**{k: list(v) for k, v in data.items()}, **low}), target)
        rows = {**data, **{k: v.reshape(n, 1) for k, v in low.items()}}
        stats.append(dict(episode_index=e, stats={k: dict(
            min=v.min(0).tolist(), max=v.max(0).tolist(), mean=v.mean(0).tolist(), std=v.std(0).tolist(), count=[n])
            for k, v in rows.items()}))
        for camera in ('ego_view', 'chest'):
            video(root / f'videos/chunk-000/observation.images.{camera}/episode_{e:06d}.mp4', n)
        offset += n
    write_json(root / 'meta/info.json', dict(
        codebase_version='v2.1', fps=30, chunks_size=1000, total_episodes=3, total_frames=sum(LENGTHS), total_chunks=1,
        total_videos=6, total_tasks=1, splits={'train': '0:3'}, features=features,
        data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'))
    write_jsonl(root / 'meta/episodes.jsonl', [dict(episode_index=e, tasks=['Wave.'], length=n)
                                               for e, n in enumerate(LENGTHS)])
    write_jsonl(root / 'meta/tasks.jsonl', [dict(task_index=0, task='Wave.')])
    write_jsonl(root / 'meta/episodes_stats.jsonl', stats)
    return root


@pytest.fixture
def source(dataset):
    return Source(dataset, 'g1_sonic_cmd', '0:2')


def test_source_rejects_what_would_train_silently_wrong(dataset, tmp_path):
    with pytest.raises(ValueError, match='first N'):
        Source(dataset, 'g1_sonic_cmd', '1:3')
    info = json.loads((dataset / 'meta/info.json').read_text())
    names = info['features']['observation.state']['names']
    names[0], names[1] = names[1], names[0]
    (tmp_path / 'meta').mkdir()
    write_json(tmp_path / 'meta/info.json', info)
    for name in ('episodes.jsonl', 'tasks.jsonl'):
        (tmp_path / 'meta' / name).write_text((dataset / 'meta' / name).read_text())
    with pytest.raises(ValueError, match='benchmark order'):
        Source(tmp_path, 'g1_sonic_cmd')


def test_merged_view(source, tmp_path):
    from training.common.view import build
    out = tmp_path / 'merged'
    build(source, out)
    info = json.loads((out / 'meta/info.json').read_text())
    assert info['features']['observation.state']['shape'] == [44] and info['features']['action']['shape'] == [76]
    assert (info['total_episodes'], info['total_frames'], info['total_videos']) == (2, sum(LENGTHS[:2]), 4)
    assert 'observation.images.third_person' not in info['features']
    table, rows = pq.read_table(out / 'data/chunk-000/episode_000001.parquet'), source.lowdim()
    state = np.asarray(table['observation.state'].to_pylist(), np.float32)
    np.testing.assert_array_equal(state, rows['state'][LENGTHS[0]:])
    np.testing.assert_allclose(table['timestamp'].to_numpy(), np.arange(LENGTHS[1]) / 30, atol=1e-6)
    assert (out / 'videos/chunk-000/observation.images.chest/episode_000001.mp4').is_file()
    stats = json.loads((out / 'meta/policy_stats.json').read_text())
    assert {k: len(v['q99']) for k, v in stats.items()} == {'observation.state': 44, 'action': 76}
    assert len(read_jsonl(out / 'meta/episodes_stats.jsonl')) == 2
    # a finished view is reused; one of other data is refused
    before = (out / 'view.json').stat().st_mtime_ns
    build(source, out)
    assert (out / 'view.json').stat().st_mtime_ns == before
    with pytest.raises(SystemExit, match='rebuild'):
        build(Source(source.dataset.root, 'g1_sonic_cmd', '0:3'), out)


def test_groot_view(source, tmp_path):
    from training.groot.layout import ACTION, STATE
    from training.groot.prepare import build
    out = tmp_path / 'groot'
    build(source, out, lambda folder: write_json(folder / 'meta/stats.json', {}))
    layout = json.loads((out / 'meta/modality.json').read_text())
    assert layout['state']['right_arm'] == dict(original_key='observation.state', start=22, end=29)
    assert layout['state']['right_hand'] == dict(original_key='observation.inspire_right_hand_state', start=0, end=6)
    assert layout['action']['left_hand_joints']['original_key'] == 'teleop.inspire_left_hand_cmd'
    assert list(layout['state']) == list(STATE['g1']) and list(layout['action']) == list(ACTION[76])
    features = json.loads((out / 'meta/info.json').read_text())['features']
    assert 'observation.images.third_person' not in features and 'action.motion_token' in features


def test_group_layouts_cover_the_vectors():
    from training.groot.layout import ACTION, STATE
    for width, groups in [(44, STATE['g1']), *ACTION.items()]:
        edges = list(groups.values())
        assert edges[0][0] == 0 and edges[-1][1] == width
        assert all(a[1] == b[0] for a, b in zip(edges, edges[1:]))


def test_mse_cache_and_metric(source, tmp_path):
    from training.common.mse_cache import build
    build(source, tmp_path / 'mse')
    cache = metrics.Cache(tmp_path / 'mse')
    assert cache.meta['split'] == 'held_out' and cache.episodes == [2]
    data = cache.episode(2)
    assert data['query_t'].tolist() == [0, 16, 32] and data['img_chest'].shape == (3, 48, 64, 3)
    assert abs(float(data['img_ego_view'][1].mean()) - 64) < 4  # frame 16 has the grey value 4 x 16
    assert np.isinf(cache.divisor[64:70]).all()  # the idle hand's command never changes
    perfect = metrics.Accumulator(cache.divisor, cache.groups)
    for t in data['query_t']:
        target, valid = metrics.target_chunk(data['action'], int(t))
        perfect.add(2, target, target, valid)
    assert perfect.result()['nmse'] == 0
    assert cache.meta['trivial_nmse']['train_mean'] > 0.5


def test_inloop_decides_and_leaves_training_alone(source, tmp_path):
    torch = pytest.importorskip('torch')
    from training.common.inloop import InLoop
    from training.common.mse_cache import build
    build(source, tmp_path / 'mse')
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout())
    model[0].eval()
    monitor = Monitor([300, 400, 1000], 1000, 100, patience=2, best_after=0)

    def predict(batch):
        assert not model.training
        torch.rand(3), np.random.rand(3)
        return np.stack([np.zeros((30, 76)) for _ in batch])

    loop = InLoop(tmp_path / 'mse', tmp_path / 'log.jsonl', predict, monitor=monitor)
    torch.manual_seed(7), np.random.seed(7)
    state = torch.get_rng_state()
    first = loop.evaluate(250, model)
    assert first.best and not first.stop
    assert model.training and not model[0].training and torch.equal(torch.get_rng_state(), state)
    assert not loop.evaluate(500, model).stop and loop.evaluate(750, model).stop
    # an interrupted run takes its state from the log
    again = InLoop(tmp_path / 'mse', tmp_path / 'log.jsonl', predict, monitor=Monitor([300, 1000], 1000, 100, 2))
    again.evaluate(750, model)
    assert again.monitor.stale == 2
    # a first measurement that fails stops the run, a later one only the measurements
    with pytest.raises(RuntimeError):
        InLoop(tmp_path / 'mse', tmp_path / 'x.jsonl', lambda batch: np.zeros((1, 2, 3))).evaluate(250, model)
    loop.predict = lambda batch: 1 / 0
    assert loop.evaluate(1000, model) is None and not loop.due(1250)


def test_steps():
    assert steps.scaled_steps(20000, 54433, 100) == 20000
    assert steps.scaled_steps(20000, 125 * 280.6, 125) == 11000
    assert steps.checkpoint_steps(11000) == [7000, 9000, 11000]


def test_early_stop_waits_for_the_warmup_and_the_first_checkpoint():
    monitor = Monitor([600, 800, 1000], 1000, 200, patience=2)
    values = {100: 0.1, 300: 0.5, 400: 0.6, 500: 0.6, 600: 0.6, 700: 0.55}
    decisions = {step: monitor.update(step, value) for step, value in values.items()}
    assert [s for s, d in decisions.items() if d.stop] == [700]
    assert [s for s, d in decisions.items() if d.best] == [600, 700]


def test_check_data_finds_the_idle_hand(dataset, capsys):
    found = check_data.near_constant(dataset, 'g1_sonic_cmd', '0:2')
    assert [r['dim'] for r in found['state']] == list(range(29, 35))
    assert [r['dim'] for r in found['action']] == list(range(64, 70))
    assert check_data.main([str(dataset), '--contract', 'g1_sonic_cmd']) == 0
    assert 'constant' in capsys.readouterr().out


def fastwam_stats(source):
    rows = source.lowdim()
    return {side: {'default': dict(global_min=rows[side].min(0).tolist(), global_max=rows[side].max(0).tolist(),
                                   global_mean=rows[side].mean(0).tolist())} for side in ('state', 'action')}


def test_fastwam_normalization(source):
    from evaluation.baselines.normalization import dim_layout
    stats = fastwam_stats(source)
    native = json.loads(json.dumps(stats))
    changes = normalization.apply(stats, dim_layout(source.contract, source.features))
    state, action = stats['state']['default'], stats['action']['default']
    assert state['global_min'][:29] == native['state']['default']['global_min'][:29]
    assert action['global_min'][:64] == native['action']['default']['global_min'][:64]
    assert state['global_min'][29:35] == state['global_max'][29:35]
    assert (state['global_min'][35], state['global_max'][35]) == (0.0, 1.0)
    # FastWAM passes values with a float32 range below 1e-4 through unscaled; a held command must stay above that
    width = np.float32(action['global_max'][64]) - np.float32(action['global_min'][64])
    assert 1e-4 < width < 1e-3
    assert {c['rule'] for c in changes} == {'constant', 'physical range'}


@pytest.mark.parametrize('model', train.LARGE)
def test_launch_command(dataset, model):
    _, args = train.parse(['--task', 'toy', '--model', model, '--contract', 'g1_sonic_cmd', '--data-dir', str(dataset),
                           '--episodes', '0:2', '--nnodes', '2', '--node-rank', '1'])
    source, name = train.open_source(args)
    run, recipe = train.settings(args, source, name)
    assert run['per_gpu_batch'] * run['world'] == 512 and run['save_steps'][-1] == run['max_steps']
    cluster = dict(nnodes=2, node_rank=1, gpus_per_node=8, master_addr='node0', master_port=29500)
    command = launchers.launch_command(model, run, recipe, cluster)
    assert all(isinstance(x, str) for x in command)
    text = ' '.join(command)
    assert f'training.{"groot" if model == "gr00t" else model}.launch' in text and str(run['max_steps']) in text
    assert json.loads(launchers.environment(model, run)['HB_TRAIN_RUN'])['seed'] == recipe['seed']


def test_unsupported_contract_is_refused(dataset):
    _, args = train.parse(['--task', 'toy', '--model', 'gr00t', '--data-dir', str(dataset), '--contract', 'nope'])
    with pytest.raises(SystemExit, match='not supported'):
        train.open_source(args)


def test_upstream_pins():
    for lock in paths.LOCK.values():
        assert re.fullmatch(r'[0-9a-f]{40}', lock['commit'])
        assert all(re.fullmatch(r'[0-9a-f]{40}', w['revision']) for w in lock['weights'])


def test_the_download_starts_without_a_pythonpath(tmp_path):
    """`python evaluation/train.py --fetch-only` as a user runs it: only the (stubbed) Hub is outside the checkout."""
    (tmp_path / 'huggingface_hub.py').write_text(
        'from pathlib import Path\n'
        'class HfApi:\n'
        '    def dataset_info(self, repo):\n'
        '        return type("Info", (), {"sha": "0" * 40})\n'
        'def snapshot_download(repo, *, repo_type, revision, local_dir, allow_patterns):\n'
        '    for pattern in allow_patterns:\n'
        '        name = Path(local_dir) / pattern.replace("*", "info.json")\n'
        '        name.parent.mkdir(parents=True, exist_ok=True)\n'
        '        name.write_text("{}")\n'
        '    print("STUB", repo, revision, allow_patterns)\n')
    command = [sys.executable, str(paths.ROOT / 'evaluation/train.py'), '--task', 'a9', '--fetch-only', '--data-dir',
               str(tmp_path / 'a9'), '--fetch-pattern', 'meta/*']
    done = subprocess.run(command, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(tmp_path)), text=True,
                          capture_output=True)
    assert done.returncode == 0, done.stderr
    assert "STUB ntumars/HumanoidWorld 0000000000000000000000000000000000000000 ['data/a9-pedal-open/meta/*']" in done.stdout
    assert (tmp_path / 'a9/meta/info.json').is_file()
    assert (tmp_path / 'a9/.hb_dataset').read_text() == f'ntumars/HumanoidWorld:data/a9-pedal-open meta/*@{"0" * 40}\n'


def test_planned_steps():
    pytest.importorskip('torch')
    from training.fastwam.launch import PlannedSteps
    every = PlannedSteps([600, 800])
    assert every > 0 and [s for s in range(200, 1001, 200) if s % every == 0] == [600, 800]


def test_training_code_is_ascii():
    for path in (Path(__file__).resolve().parents[2] / 'training').rglob('*'):
        if path.suffix in ('.py', '.md', '.yaml', '.json', '.txt'):
            assert path.read_bytes().isascii(), path


def test_small_models_measure_the_same_error(source, dataset, tmp_path, capfd):
    """evaluation/baselines uses the cache of training/common and refuses one of other data."""
    pytest.importorskip('torch')
    from evaluation.baselines.inloop import check_cache
    from training.common.mse_cache import build
    build(source, tmp_path / 'mse')
    episodes = metrics.Cache(tmp_path / 'mse').episodes
    rows = source.lowdim(episodes)
    assert check_cache(tmp_path / 'mse', episodes, rows) == list(episodes)
    with pytest.raises(ValueError, match='differs'):
        check_cache(tmp_path / 'mse', episodes, dict(rows, action=rows['action'] + 1e-3))

    assert train.main(['--task', 'a4', '--model', 'flash', '--data-dir', str(dataset), '--dry-run', '--episodes', '0:2',
                       '--', '--norm', 'range']) == 0
    command = capfd.readouterr().out
    assert '--inloop-cache' in command and '--norm range' in command and '--allow-no-inloop' not in command
