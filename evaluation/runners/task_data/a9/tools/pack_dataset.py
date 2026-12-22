"""pack_dataset.py: a9's dataset as it is delivered, in the layout of data/b6-pedal-bin of ntumars/HumanoidWorld (v6 at its root,
HF revision 555bfe62): the choice of the episodes, then everything that dataset holds beside what `hb export` writes.

    P="PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools"
    $P/assemble.py --out <run> <round> [...]                       # the screen's passes
    $P/end_crop.py <run> --out <cropped run>                       # the long standstill at the end cut
    bash scripts/hb.sh export --run-dir <run> --out-dir <uncropped export>      # the rows the cut is checked against
    bash scripts/hb.sh export --run-dir <cropped run> --out-dir <cropped export>
    $P/pack_dataset.py select <cropped run> <cropped export> --out <final run> [--count 100]
    bash scripts/hb.sh export --run-dir <final run> --out-dir <dataset>
    $P/pack_dataset.py pack <final run> <dataset> --uncropped <uncropped export> [--gitattributes FILE]

select: the passes whose measured arms stay within b6's ready-start limit (START_ARM_DEG of the ready posture in
the first START_FRAMES frames), and of those the --count with the shortest longest pause in the action: the longer of
two measurements, a9_pauses on the recording (with the torso) and b6's limits on the dataset's columns (equal
pauses: the smaller displacement of the bin first). Writes the final run (episodes/<seed> as links into the cropped
run, seed.txt, end_crop.jsonl, passes.json, selection.json).

pack, on the export of the final run, b6's files by name:
    extras/left/chunk-000/episode_*.mp4   the third-person view of every episode (b6: extras/bin), cut as the others
    meta/sim_episodes.jsonl               b6's closing keys (ready_start, training_frame_trim, uncut_pauses, ...);
                                          home directories written as ~
    meta/cutpoints.jsonl                  per episode: b6's ready-start record at frame 0, and the cut at the end
    meta/a9_end_crop.json                 the cut's rule, limits and totals (b6: meta/b6_trim_v2.json)
    meta/stats.json                       LeRobot's aggregate of meta/episodes_stats.jsonl
    meta/review.jsonl, meta/owner_approval.json   what was viewed and decided, as far as it is on record
    meta/validation.json                  the checks run here: rows against the uncropped export, statistics, every
                                          video decoded in full and compared with the uncropped render
    reproduce/                            the task file and class the episodes were recorded with
    README.md                             the dataset card
    meta/payload_sha256.json              size and SHA-256 of every other file (written last)
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(REPO/'src'), str(Path(__file__).resolve().parent)]
import a9_pauses  # noqa: E402
import end_crop  # noqa: E402

FPS = 30
START_ARM_DEG, START_FRAMES = 7., 5
# b6's ready-start thresholds (its meta/b6_trim_v2.json), measured here at the first frames of every episode
READY = dict(max_arm_error_deg=7, max_arm_speed_deg_s=10, max_hand_error=.02, base_speed_m_s=.04,
             base_angular_speed_rad_s=.08, max_leg_waist_speed_rad_s=.15)
# b6's near-static plateau limits (the A20 rule), reported for the action: nothing of a9 is cut by them
A20 = dict(body_rad=.06, hands_fraction=.02, body_target_rad=.17, hand_target_fraction=.0001, token=.125,
           base_xyz_m=.009, base_quaternion=.008, wrist_xyz_m=.008, bin_xyz_m=.001, bin_quaternion=.004,
           articulation_rad=.002)
B6_KEYS = ('exporter_trimmed_leading_frames', 'sim_time_offset_s', 'ready_start', 'training_frame_trim', 'uncut_pauses')
SAMPLE_SEEDS = (3211, 3237, 3263, 3270, 3283, 3301, 3321, 3363, 3395, 3401)  # rendered first


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(row) + '\n' for row in rows))


def _column(table, name):
    return np.array(table.column(name).to_pylist(), float)


def _arm_rows(names):
    return [i for i, n in enumerate(names) if any(k in n for k in ('shoulder', 'elbow', 'wrist')) and 'hand' not in n]


def _ready_posture(names):
    import yaml
    arms = yaml.safe_load((REPO/'configs/tasks/a9.yaml').read_text())['expert']['real_arms']
    return np.array([float(arms[f"start_{n.split('_')[0]}"]['_'.join(n.split('_')[1:-1])])
                     for n in (names[i] for i in _arm_rows(names))])


def _episode(dataset: Path, k: int):
    import pyarrow.parquet as pq
    return (pq.read_table(dataset/f'data/chunk-000/episode_{k:06d}.parquet'),
            pq.read_table(dataset/f'sim/chunk-000/episode_{k:06d}.parquet'))


def _yaw(q_wxyz):
    w, x, y, z = q_wxyz.T
    return np.unwrap(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))


def _start_metrics(data, sim, names, posture, upto) -> list[dict]:
    """b6's ready-start measurements for the frames [0, upto): one dict per frame (speeds over the frame's step)."""
    state = _column(data, 'observation.state')[:upto + 1]
    arms = _arm_rows(names)
    hands = np.concatenate([_column(data, f'observation.inspire_{s}_hand_state') for s in ('left', 'right')], 1)
    command = np.concatenate([_column(data, f'teleop.inspire_{s}_hand_cmd') for s in ('left', 'right')], 1)
    base = _column(sim, 'sim.base_pose_world')[:upto + 1]
    yaw = _yaw(_column(data, 'observation.root_orientation')[:upto + 1])
    rate = np.abs(np.diff(state, axis=0))*FPS
    out = []
    for i in range(min(upto, len(state) - 1)):
        out.append(dict(
            max_arm_error_deg=float(np.degrees(np.abs(state[i, arms] - posture).max())),
            max_arm_speed_deg_s=float(np.degrees(rate[i, arms].max())),
            max_hand_error=float(np.abs(hands[i] - command[i]).max()),
            base_speed_m_s=float(np.linalg.norm(base[i + 1, :2] - base[i, :2])*FPS),
            base_angular_speed_rad_s=float(abs(yaw[i + 1] - yaw[i])*FPS),
            max_leg_waist_speed_rad_s=float(rate[i, :15].max())))
    return out


def _scaled(data, sim, limits) -> np.ndarray:
    """The dataset's measured (and, where the limits name them, commanded) state divided by ``limits``."""
    quat = _column(data, 'observation.root_orientation')
    base = _column(sim, 'sim.base_pose_world')
    eef = _column(data, 'observation.eef_state')
    w, x, y, z = (quat/np.linalg.norm(quat, axis=1, keepdims=True)).T
    rot = np.stack([np.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], -1),
                    np.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], -1),
                    np.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], -1)], 1)
    wrists = np.concatenate([base[:, :3] + np.einsum('nij,nj->ni', rot, eef[:, a:a + 3]) for a in (0, 7)], 1)
    bin_ = _column(sim, 'sim.object_pose.garbage_bin')
    groups = dict(
        body_rad=_column(data, 'observation.state')[:, :29],
        hands_fraction=np.concatenate([_column(data, f'observation.inspire_{s}_hand_state')
                                       for s in ('left', 'right')], 1),
        body_target_rad=_column(data, 'action.wbc')[:, :29],
        hand_target_fraction=np.concatenate([_column(data, f'teleop.inspire_{s}_hand_cmd')
                                             for s in ('left', 'right')], 1),
        token=_column(data, 'action.motion_token'), base_xyz_m=base[:, :3],
        base_quaternion=a9_pauses._continuous(base[:, 3:7]), wrist_xyz_m=wrists, bin_xyz_m=bin_[:, :3],
        bin_quaternion=a9_pauses._continuous(bin_[:, 3:7]), articulation_rad=_column(sim, 'sim.articulation_q'))
    return np.column_stack([groups[key]/limit for key, limit in limits.items()])


def _stillness(data, sim, lid_open_deg=45.) -> dict:
    """Frames: the start's standing, the still tail, the longest whole-body pause anywhere and in the action (the
    start's standing to the lid at ``lid_open_deg``), and the action's longest near-static plateau by b6's A20."""
    pause = {key: limit for key, limit in a9_pauses.PAUSE.items() if not key.startswith('torso_')}
    sp, sa = _scaled(data, sim, pause), _scaled(data, sim, A20)
    n = len(sp)
    lid = np.abs(np.degrees(_column(sim, 'sim.articulation_q')[:, 0]))
    opened = int(np.argmax(lid >= lid_open_deg)) if (lid >= lid_open_deg).any() else n
    start = a9_pauses._reach(sp, 0, n)
    reach = [a9_pauses._reach(sp, i, n) - i for i in range(n)]
    tail = next(n - i for i in range(n) if i + reach[i] >= n)
    return dict(start=start, tail=tail, longest=max(reach), opened=opened,
                action_pause=max((min(i + reach[i], opened) - i for i in range(start, opened)), default=0),
                action_plateau=max((min(a9_pauses._reach(sa, i, n), opened) - i for i in range(start, opened)),
                                   default=0),
                # whole-body pauses of 1 s and more, each once (a stretch that does not end with the one before it)
                pauses_1s=[[i, i + reach[i]] for i in range(n)
                           if reach[i] >= FPS and (i == 0 or reach[i - 1] < reach[i] + 1)])


# select --------------------------------------------------------------------------------------------------------------

def select(run: Path, export: Path, out: Path, count: int) -> None:
    import pyarrow.parquet as pq
    names = json.loads((export/'meta/info.json').read_text())['features']['observation.state']['names']
    arms, posture = _arm_rows(names), _ready_posture(names)
    metrics = {p['seed']: p['metrics'] for p in json.loads((run/'passes.json').read_text())}
    rows = []
    for k, row in enumerate(_jsonl(export/'meta/sim_episodes.jsonl')):
        table = pq.read_table(export/f'data/chunk-000/episode_{k:06d}.parquet', columns=['observation.state'])
        state = np.array(table.column(0).to_pylist(), float)[:START_FRAMES]
        m = metrics[row['seed']]
        error = float(np.degrees(np.abs(state[:, arms] - posture).max()))
        on_columns = round(_stillness(*_episode(export, k))['action_pause']/FPS, 2)
        rows.append(dict(seed=row['seed'], start_arm_error_deg=round(error, 2),
                         action_pause_s=max(on_columns, m['action_pause_max_s']), action_pause_b6_limits_s=on_columns,
                         action_pause_recording_s=m['action_pause_max_s'], bin_mm=m['bin_mm']))
    over = [r for r in rows if r['start_arm_error_deg'] > START_ARM_DEG]
    ranked = sorted((r for r in rows if r['start_arm_error_deg'] <= START_ARM_DEG),
                    key=lambda r: (r['action_pause_s'], r['bin_mm'], r['seed']))
    kept, late = ranked[:count], ranked[count:]
    if len(kept) < count:
        raise SystemExit(f'{len(kept)} passes within the start limit, {count} asked for')
    seeds = sorted(r['seed'] for r in kept)
    (out/'episodes').mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        link = out/'episodes'/str(seed)
        if not (link.is_symlink() or link.exists()):
            link.symlink_to((run/'episodes'/str(seed)).resolve(), target_is_directory=True)
    (out/'seed.txt').write_text(' '.join(map(str, seeds)) + ' ')
    _write_jsonl(out/'end_crop.jsonl', [r for r in _jsonl(run/'end_crop.jsonl') if r['seed'] in set(seeds)])
    (out/'passes.json').write_text(json.dumps([p for p in json.loads((run/'passes.json').read_text())
                                               if p['seed'] in set(seeds)], indent=1))
    rule = (f'of the {len(rows)} passes of the screen: not those whose measured arms are more than '
            f'{START_ARM_DEG:g} deg from the ready posture in the first {START_FRAMES} frames (the ready-start limit '
            f'of b6-pedal-bin); of the rest the {count} with the shortest longest whole-body pause in the action '
            f'(the longer of two measurements: on the recording with the torso, on the dataset columns with the '
            f'limits of b6; equal pauses: the smaller displacement of the bin first)')
    (out/'selection.json').write_text(json.dumps(dict(
        rule=rule, candidates=len(rows), kept=sorted(kept, key=lambda r: r['seed']),
        dropped=[dict(r, reason='start posture') for r in over] + [dict(r, reason='longest pause') for r in late]),
        indent=1))
    print(f'{len(kept)} of {len(rows)} kept in {out}; dropped for the start posture '
          f"{[(r['seed'], r['start_arm_error_deg']) for r in over]}, for the longest pause "
          f"{[(r['seed'], r['action_pause_s']) for r in late]}; the kept ones' longest pause "
          f"{kept[-1]['action_pause_s']} s at most")


# pack ----------------------------------------------------------------------------------------------------------------

def _aggregate(stats: list[dict]) -> dict:
    """LeRobot's aggregate_stats over the episodes' statistics (reproduces b6's meta/stats.json from its
    episodes_stats.jsonl exactly)."""
    out = {}
    for feature in stats[0]:
        count = np.array([s[feature]['count'][0] for s in stats], float)
        mean = np.array([s[feature]['mean'] for s in stats], float)
        std = np.array([s[feature]['std'] for s in stats], float)
        weight = count.reshape((-1,) + (1,)*(mean.ndim - 1))
        total = count.sum()
        centre = (mean*weight).sum(0)/total
        spread = np.sqrt(((std**2 + (mean - centre)**2)*weight).sum(0)/total)
        out[feature] = dict(min=np.min([s[feature]['min'] for s in stats], 0).tolist(),
                            max=np.max([s[feature]['max'] for s in stats], 0).tolist(), mean=centre.tolist(),
                            std=spread.tolist(), count=[int(total)])
    return out


def _decode(path, limit=None) -> list:
    import av
    frames = []
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(container.streams.video[0])):
            if limit is not None and i >= limit:
                break
            frames.append(frame.to_ndarray(format='rgb24'))
    return frames


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _plain_home(value):
    """Home directories as ~ in every string of a JSON value (the provenance holds the collector's paths)."""
    home = str(Path.home())
    if isinstance(value, str):
        return value.replace(home, '~')
    if isinstance(value, list):
        return [_plain_home(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain_home(v) for k, v in value.items()}
    return value


def pack(run: Path, dataset: Path, uncropped: Path, gitattributes: Path | None) -> None:
    import pyarrow.parquet as pq
    info = json.loads((dataset/'meta/info.json').read_text())
    names = info['features']['observation.state']['names']
    posture = _ready_posture(names)
    cuts = {r['seed']: r for r in _jsonl(run/'end_crop.jsonl')}
    passes = {p['seed']: p for p in json.loads((run/'passes.json').read_text())}
    rows = [{k: v for k, v in row.items() if k not in B6_KEYS} for row in _jsonl(dataset/'meta/sim_episodes.jsonl')]
    source = {row['seed']: row['episode_index'] for row in _jsonl(uncropped/'meta/sim_episodes.jsonl')}
    episodes = _jsonl(dataset/'meta/episodes.jsonl')
    n = len(rows)
    if sorted(cuts) != [row['seed'] for row in rows]:
        raise SystemExit('the run and the dataset do not hold the same seeds')

    # every episode: rows against the uncropped export, the start, the stillness, the videos ------------------------
    cutpoints, per_episode, still = [], [], []
    rows_match = sidecar_match = success_last = counts = True
    worst_mae, videos, index = 0., 0, 0
    for k, row in enumerate(rows):
        seed, cut = row['seed'], cuts[row['seed']]
        data, sim = _episode(dataset, k)
        full_data, full_sim = _episode(uncropped, source[seed])
        end = data.num_rows
        if end != cut['end'] or end != episodes[k]['length']:
            raise SystemExit(f'seed {seed}: {end} rows, the cut {cut["end"]}, episodes.jsonl {episodes[k]["length"]}')
        for name in data.schema.names:
            mine, theirs = data.column(name).to_pylist(), full_data.column(name).to_pylist()[:end]
            if name == 'index':
                rows_match &= mine == list(range(index, index + end))
            elif name == 'episode_index':
                rows_match &= set(mine) == {k}
            else:
                rows_match &= mine == theirs
        for name in sim.schema.names:
            mine, theirs = sim.column(name).to_pylist(), full_sim.column(name).to_pylist()[:end]
            if name == 'sim.success':
                success_last &= bool(mine[-1]) and not any(mine[:-1])
            elif name != 'episode_index':
                sidecar_match &= mine == theirs
        index += end
        stage = np.array(sim.column('sim.stage_id').to_pylist())
        walk = int(np.argmax(stage != stage[0])) if (stage != stage[0]).any() else end
        start = _start_metrics(data, sim, names, posture, walk)
        at_cut = {key: round(max(m[key] for m in start[:START_FRAMES]), 6) for key in READY}
        stable = all(m[key] <= READY[key] for m in start for key in READY)
        s = _stillness(data, sim)
        still.append(s)
        times = _column(sim, 'sim.time_s')
        removed = [end, cut['source_frames']]
        trim = dict(rule='end_rest', source_rest=[cut['rest_frame'], cut['source_frames']], removed=removed,
                    retained_rest_frames=cut['keep_frames'], lid_45_frame=cut['lid_45_frame'],
                    lid_full_frame=cut['lid_full_frame'], lid_deg_at_cut=cut['lid_end_deg'],
                    still_tail_frames_source=cut['still_tail_frames_source'])
        ready_start = dict(cut=0, walk=walk, stable_until_walk=stable, source_frames=cut['source_frames'],
                           cut_sim_time_s=0.0, retained_standing_frames=walk, metrics_at_cut=at_cut,
                           thresholds=dict(READY), consecutive_frames=START_FRAMES,
                           standing_before_first_frame=(row.get('randomization') or {}).get('start_standing'))
        row = _plain_home(row)
        row.update(exporter_trimmed_leading_frames=0, sim_time_offset_s=0.0, ready_start=ready_start,
                   training_frame_trim=[trim], uncut_pauses=s['pauses_1s'],
                   trimmed_trailing_frames=cut['removed_frames'])
        rows[k] = row
        source_dir = Path(cut['source'])
        cutpoints.append(dict(
            episode_index=k, seed=str(seed), review_id=k + 1, run=source_dir.parents[3].name.removeprefix('a9_'),
            source_node=(row.get('provenance') or {}).get('host'),
            source_episode=str(source_dir.relative_to(REPO)) if source_dir.is_relative_to(REPO) else source_dir.name,
            source_frames=cut['source_frames'], cut_frame_zero_based=0, cut_sim_time_s=0.0, cut_video_time_s=0.0,
            walk_source_frame_zero_based=walk, retained_standing_frames=walk, stable_until_walk=stable,
            metrics_at_cut=at_cut, thresholds=dict(READY), consecutive_frames=START_FRAMES, later_cuts=1,
            pause_cuts=0, retained_frames=end, end_cut_frame_zero_based=end, end_cut_sim_time_s=float(times[-1]),
            end_rest_frame_zero_based=cut['rest_frame'], end_retained_rest_frames=cut['keep_frames'],
            removed_trailing_frames=cut['removed_frames']))
        per_episode.append(dict(episode_index=k, seed=seed, source_frames=cut['source_frames'], training_frames=end,
                                start_cut=0, cuts=1, removed_s=round(cut['removed_frames']/FPS, 2)))
        # the third-person view beside the two dataset views, then all three against the uncropped renders
        extra = dataset/f'extras/left/chunk-000/episode_{k:06d}.mp4'
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run/'episodes'/str(seed)/'left.mp4', extra)
        pairs = [(dataset/f'videos/chunk-000/{key}/episode_{k:06d}.mp4',
                  uncropped/f'videos/chunk-000/{key}/episode_{source[seed]:06d}.mp4')
                 for key in ('observation.images.ego_view', 'observation.images.chest')]
        pairs.append((extra, source_dir/'left.mp4'))
        for cut_video, full_video in pairs:
            mine, theirs = _decode(cut_video), _decode(full_video, end)
            counts &= len(mine) == end == len(theirs)
            worst_mae = max(worst_mae, max(float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
                                           for a, b in zip(mine, theirs)))
            videos += 1
        print(f'episode {k} (seed {seed}): {end} frames, checked', flush=True)

    # the metadata ---------------------------------------------------------------------------------------------------
    order = [key for key in rows[0] if key not in B6_KEYS and key != 'trimmed_trailing_frames']
    rows = [{**{key: row[key] for key in order}, **{key: row[key] for key in B6_KEYS},
             'trimmed_trailing_frames': row['trimmed_trailing_frames']} for row in rows]
    _write_jsonl(dataset/'meta/sim_episodes.jsonl', rows)
    _write_jsonl(dataset/'meta/cutpoints.jsonl', cutpoints)
    (dataset/'meta/end_crop.jsonl').unlink(missing_ok=True)  # folded into cutpoints.jsonl and a9_end_crop.json
    source_frames = sum(c['source_frames'] for c in cuts.values())
    frames = sum(e['length'] for e in episodes)
    pause = {k: v for k, v in a9_pauses.PAUSE.items()}
    (dataset/'meta/a9_end_crop.json').write_text(json.dumps(dict(
        rule='an episode ends after the first keep_frames frames of rest on the pedal: the first frame, with the lid '
             'at lid_deg or more, from which keep_frames consecutive frames are a whole-body pause (the range of '
             'every signal over them within the limits). Frames [0, end) are kept as recorded; nothing inside is '
             'removed.',
        tool='evaluation/runners/task_data/a9/tools/end_crop.py', keep_frames=end_crop.KEEP, lid_deg=end_crop.LID_DEG, fps=FPS,
        limits=pause, range_convention='source [start, end)', source_frames=source_frames, training_frames=frames,
        removed_frames=source_frames - frames, start_cut_frames=0, cuts=n,
        episodes=[dict(episode_index=k, seed=row['seed'], source_frames=cuts[row['seed']]['source_frames'],
                       training_frames=episodes[k]['length'], start_cut=0,
                       cuts=[rows[k]['training_frame_trim'][0]]) for k, row in enumerate(rows)]), indent=1))
    episode_stats = [r['stats'] for r in _jsonl(dataset/'meta/episodes_stats.jsonl')]
    stats = _aggregate(episode_stats)
    (dataset/'meta/stats.json').write_text(json.dumps(stats, indent=1))
    stats_match = all(int(s['observation.state']['count'][0]) == episodes[k]['length']
                      for k, s in enumerate(episode_stats))
    for k in range(0, n, 10):  # the episode statistics recomputed from the rows, every tenth episode
        data, _ = _episode(dataset, k)
        for feature in ('observation.state', 'action.wbc', 'action.motion_token'):
            values = _column(data, feature)
            stats_match &= bool(np.allclose(values.min(0), episode_stats[k][feature]['min'])
                                and np.allclose(values.max(0), episode_stats[k][feature]['max'])
                                and np.allclose(values.mean(0), episode_stats[k][feature]['mean'], atol=1e-9))
    stats_match &= int(stats['observation.state']['count'][0]) == frames == info['total_frames']
    sample = [k for k, row in enumerate(rows) if row['seed'] in SAMPLE_SEEDS]
    _write_jsonl(dataset/'meta/review.jsonl', [
        # b6's keys (its two trims have no counterpart here: the owner has viewed none of these), then a9's own
        dict(episode_index=k, seed=str(row['seed']), name=f"a9_{cutpoints[k]['run']}_{row['seed']}", review_id=k + 1,
             owner_viewed_first_trim=False, owner_sample_of_this_trim=False,
             sample_rendered_for_assignee=row['seed'] in SAMPLE_SEEDS)
        for k, row in enumerate(rows)])
    selection = json.loads((run/'selection.json').read_text()) if (run/'selection.json').exists() else {}
    (dataset/'meta/owner_approval.json').write_text(json.dumps(dict(
        decision_source='owner, review of the first version (smoke 20261119_234234_smoke1), 2026-11-20 01:09; group '
                        'leads, review of the first randomized passes, 2026-11-20 15:43-15:49; a group lead on the '
                        'videos of the present recipe, 2026-11-20 about 21:50; all relayed by the assignee',
        decision='The owner approved the first version (in translation: "the result is very good, this can go '
                 'straight to mass production of 100"), with the thumbs fixed from the start of the recording (done). '
                 'The group leads then asked for the start from 5 s of detected stable standing, a walk straight to '
                 'the bin and three-view review videos (done); a group lead found the resulting videos fine. The '
                 'episodes of this batch pass the automatic screen built on the approved sample. Neither the owner '
                 'nor the leads have viewed or accepted this batch yet: approved_ids stays empty until they do.',
        status='awaiting the acceptance of this batch', batch=f'a9-{frames}-{n}', episodes=n, frames=frames,
        screened_ids=list(range(n)), owner_viewed_episode_indexes=[], owner_sample_episode_indexes=[],
        assignee_sample_episode_indexes=sample, approved_ids=[]), indent=1))
    ok = rows_match and sidecar_match and success_last and counts and stats_match
    (dataset/'meta/validation.json').write_text(json.dumps(dict(
        status='pass' if ok else 'FAIL', episodes=n, source_frames=source_frames, training_frames=frames,
        removed_frames=source_frames - frames, cuts=n, predictions_match=None, seams=0, seams_within_limits=True,
        all_numeric_rows_match_source_mask=bool(rows_match and sidecar_match),
        success_flag_on_last_frame_only=bool(success_last),
        sim_clock_rebased=False, episode_and_global_statistics_match=bool(stats_match), videos_checked=videos,
        video_check='every video decoded in full with its episode\'s frame count; every frame against the same frame '
                    'of the uncropped render (the cut videos are a second encoding)',
        video_frame_counts_match=bool(counts), max_rgb_mae=worst_mae,
        notes='The only cut is at the end of every episode (no seam inside one), so there are no seam limits to meet '
              'and no predictions; the sim clock starts at 0 at the first recorded frame and is not rebased. Rows are '
              'compared with the export of the same recordings without the cut.',
        per_episode=per_episode), indent=1))

    # reproduce/, the card, .gitattributes, and the hashes last ------------------------------------------------------
    (dataset/'reproduce').mkdir(exist_ok=True)
    shutil.copyfile(REPO/'configs/tasks/a9.yaml', dataset/'reproduce/a9.yaml')
    shutil.copyfile(REPO/'src/humanoid_newton/tasks/a9.py', dataset/'reproduce/a9.py')
    task_sha = (rows[0].get('config_sha256') or {}).get('task', '')
    (dataset/'reproduce/README.md').write_text(_REPRODUCE.format(commit=info['script_config'].get('git_commit'),
                                                                task_sha=task_sha))
    (dataset/'README.md').write_text(_card(info, rows, episodes, still, passes, selection, cuts, worst_mae, task_sha))
    if gitattributes is not None:
        shutil.copyfile(gitattributes, dataset/'.gitattributes')
    skip = {'meta/payload_sha256.json', '.gitattributes'}
    payload = {}
    for path in sorted(p for p in dataset.rglob('*') if p.is_file()):
        relative = path.relative_to(dataset).as_posix()
        if relative not in skip and not relative.startswith('.cache/'):
            payload[relative] = dict(bytes=path.stat().st_size, sha256=_sha256(path))
    (dataset/'meta/payload_sha256.json').write_text(json.dumps(payload, indent=1))
    print(f"{'PASS' if ok else 'FAIL'}: {n} episodes, {frames} frames ({source_frames - frames} cut at the ends), "
          f'rows '
          f'match {rows_match and sidecar_match}, statistics {stats_match}, {videos} videos decoded (counts {counts}), '
          f'largest mean absolute pixel difference {worst_mae:.2f}; {len(payload)} files hashed')


_REPRODUCE = '''# Reproducing an episode's start

`a9.yaml` (`configs/tasks/a9.yaml`) and `a9.py` (`src/humanoid_newton/tasks/a9.py`, `class a9(b6)`) are the task file
and class these episodes were recorded with. They were not in the repository at the recorded commit
({commit}, `git_dirty`), so they are kept here; the task file's hash in `meta/sim_episodes.jsonl`
(`config_sha256.task`) is {task_sha}.

With both files in place, `bash scripts/hb.sh smoke a9 --seed <seed> --levels L1+L3` rebuilds the start of the episode
with that seed (`meta/sim_episodes.jsonl`: the robot's start pose and the bin's place are drawn from the seed) and runs
the expert from it. The expert's walk is not reproduced step for step from a seed (SONIC runs beside the simulation);
an episode is reproduced from its recorded action instead: `evaluation/runners/task_data/a9/tools/replay.sh <episode>` resets the task
with the episode's seed and feeds the recorded motion tokens and hand commands.
'''


def _span(values, digits=2, scale=1.):
    """'low-high' of the values, 'low to high' where one is negative, the one value where they are equal."""
    values = np.asarray(values, float)*scale
    low, high = f'{values.min():.{digits}f}', f'{values.max():.{digits}f}'
    return low if low == high else f'{low} to {high}' if values.min() < 0 else f'{low}-{high}'


def _card(info, rows, episodes, still, passes, selection, cuts, mae, task_sha) -> str:
    n, frames = len(rows), sum(e['length'] for e in episodes)
    source_frames = sum(cuts[row['seed']]['source_frames'] for row in rows)
    metrics = [passes[row['seed']]['metrics'] for row in rows]
    seeds = [row['seed'] for row in rows]
    lengths = np.array([e['length'] for e in episodes])/FPS
    dropped = selection.get('dropped') or []
    by = lambda reason: [d['seed'] for d in dropped if d['reason'] == reason]  # noqa: E731
    return f'''---
pretty_name: A9 pedal bin lid (G1 simulation expert trajectories)
task_categories:
- robotics
tags:
- LeRobot
- humanoid
- unitree-g1
- simulation
- loco-manipulation
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*/*.parquet
---
# A9 expert trajectories: step on the pedal, the bin's lid opens

LeRobot v2.1 export for the Unitree G1 with INSPIRE hands (simulation, Newton), {n} episodes,
{frames:,} frames at 30 Hz. The robot walks to the pedal bin and presses the pedal with its left foot; the lid opens
(85 deg at the pedal's stop, 45 deg counts as open) and the episode ends with the foot on the pedal and the lid open.
The training camera streams are ego and chest; the synchronized third-person camera (the robot's left side) is under
`extras/left` for review. `sim/` holds the replay state on the same episode and frame indexes. The layout, the
features and the metadata files are those of `data/b6-pedal-bin` of ntumars/HumanoidWorld (v6).

Instruction: "{rows[0]['instruction']}"

Randomization (levels L1+L3, drawn from the seed; `meta/sim_episodes.jsonl`): the robot's start +-30 cm on x and y and
+-20 deg of heading; the bin anywhere in a +-15 cm square around its layout place where it overlaps nothing (not
turned). In these episodes the start lies {_span([m['start_beside_cm'] for m in metrics], 0)} cm beside the line to
the stance and {_span([m['start_yaw_off_deg'] for m in metrics], 0)} deg off its heading. All episodes share task
config {task_sha[:12]}.

Start (`meta/cutpoints.jsonl`, `meta/sim_episodes.jsonl` ready_start): the robot is set down at its randomized pose
and the recording starts once it has been detected standing stable for 5 s under one unchanged command (thumbs, arm
and leg joints, pelvis and its turn under their limits in every control period; `randomization.start_standing`). Those
5 s are before frame 0. Every episode opens with {min(s['start'] for s in still)}-{max(s['start'] for s in still)}
still frames ({rows[0]['ready_start']['retained_standing_frames']} before the walk's command); the ready-start
measurements of b6's rule are recorded for frame 0. No leading frame is cut.

End (`meta/a9_end_crop.json`, `meta/cutpoints.jsonl`, `meta/sim_episodes.jsonl` training_frame_trim): as recorded the
robot stands on the pedal for about 2.3 s after the lid opens. An episode here ends after the first
{cuts[seeds[0]]['keep_frames']} frames of rest on the pedal (the first frame, with the lid at 80 deg or more, from which
{cuts[seeds[0]]['keep_frames']} consecutive frames are a whole-body pause: joints within 0.12 rad, fingers 0.02, pelvis,
torso and wrists 2 cm, the bin 2 mm, lid and pedal 0.004 rad). {100*(1 - frames/source_frames):.1f}% of the recorded
frames were removed, all of them at the ends; nothing inside an episode is removed, thinned or re-timed. The success
flag of `sim/` is on an episode's last frame.

Pauses, measured with b6's limits on these episodes: the longest whole-body pause anywhere is the standing at the start
({_span([s['longest'] for s in still], 2, 1/FPS)} s; none of 1 s); while the robot acts (the start's standing to the lid
at 45 deg) the longest is {_span([s['action_pause'] for s in still], 2, 1/FPS)} s, and the longest near-static plateau by
the A20 limits {_span([s['action_plateau'] for s in still], 2, 1/FPS)} s (b6 trims from 0.4 s); the still end is
{_span([s['tail'] for s in still], 2, 1/FPS)} s.

`meta/validation.json`: every numeric row equals its source row (the export of the same recordings without the cut),
the statistics rebuilt, every video (two dataset views and the review view per episode) decoded in full with the right
frame count, and every frame compared with the uncropped render (largest mean absolute difference {mae:.2f} of 255:
the cut videos are a second encoding).

Selection: {len(selection.get('kept') or rows) + len(dropped)} of 200 attempts (seeds 3210-3409) pass the screen:
success with one press, no corrective motion (correction step, in-place turn, alignment step, second press), no
stop-and-go on the walk, the walk's heading at most 10 deg further from the bin than at its start, the support foot
within 3 cm, the foot on the pedal's plate (3 of the sole's 11 outline spheres, the toe within 5 cm of its middle), the
lid at 80 deg or more at the end, the bin moved at most 5 mm and turned at most 1 deg, 5 s of stable standing before
the first frame. Of those, {len(by('start posture'))} are left out for a start posture more than 7 deg from the ready
posture (b6's ready-start limit; seeds {', '.join(map(str, by('start posture')))}) and {len(by('longest pause'))} for
the longest pauses in the action (0.60 s and more; seeds {', '.join(map(str, sorted(by('longest pause'))))});
`meta/review.jsonl` names every episode. In these {n}: {_span(lengths)} s long, the bin moved {_span([m['bin_mm'] for m in metrics], 1)} mm, the
support foot slid {_span([m['support_slide_cm'] for m in metrics], 1)} cm, the pressing foot rose
{_span([m['swing_peak_cm'] for m in metrics], 1)} cm.

`meta/owner_approval.json`: the owner approved the first version for the production of 100 and a group lead found the
videos of this recipe fine; this batch itself has not been viewed or accepted by them yet (its `approved_ids` is
empty until then).

`meta/payload_sha256.json` records the size and SHA-256 of every other file. `reproduce/` holds the task file and class
the episodes were recorded with.
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('select')
    s.add_argument('run', type=Path, help='the cropped run of every pass')
    s.add_argument('export', type=Path, help='its export')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--count', type=int, default=100)
    p = sub.add_parser('pack')
    p.add_argument('run', type=Path, help='the final run (select)')
    p.add_argument('dataset', type=Path, help='its export')
    p.add_argument('--uncropped', type=Path, required=True, help='the export of the same recordings without the cut')
    p.add_argument('--gitattributes', type=Path, help="a .gitattributes to ship (b6's)")
    args = parser.parse_args()
    if args.command == 'select':
        select(args.run, args.export, args.out, args.count)
    else:
        pack(args.run, args.dataset, args.uncropped, args.gitattributes)


if __name__ == '__main__':
    main()
