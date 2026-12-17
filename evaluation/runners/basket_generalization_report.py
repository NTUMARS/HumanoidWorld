"""Audit all frozen cases, retaining task failures and separating infrastructure errors."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import time

import numpy as np

from basket_generalization import PLAN, ROOT
from basket_policy_eval import FPS, REPLAN
from rigid_live_cameras import SIZE, VIEWS


def score(run):
    report = json.loads((run/'policy_result.json').read_text())
    result = dict(status='infrastructure_error', success=None, stop=report.get('stop_reason'))
    path = run/'basket_contact_trace.json'
    if not path.exists():
        return result
    trace = json.loads(path.read_text())
    if not trace:
        return result
    final = trace[-1]
    full = (report.get('stop_reason') == 'policy budget elapsed' and report.get('frames') == 1800
            and math.isclose(final['time_s'], 59.98, abs_tol=1e-6))
    if not full:
        # A simulator task stop is an actual completed failure; Python/setup errors are infrastructure.
        if report.get('task_failure') or str(report.get('stop_reason', '')).startswith(('robot fell:', 'episode.max_duration_s')):
            result.update(status='completed', success=False, outcome='task_stopped_before_budget')
        return result
    reactions = Counter()
    for contact in final['basket_contact_pairs']:
        a, b = contact['shape_a'], contact['shape_b']
        basket_a, basket_b = '/objects/basket/' in a, '/objects/basket/' in b
        if basket_a != basket_b:
            reactions[b if basket_a else a] += contact['force_native'][2]*(1 if basket_a else -1)
    top = sum(v for k, v in reactions.items() if k.endswith('/basket_table/collision/top'))
    other = sum(v for k, v in reactions.items() if not k.endswith('/basket_table/collision/top') and v > 0)
    loaded = bool(final['loaded_right_hand_pairs'])
    props = report['max_other_prop_displacement_m']
    outcome = ('other_prop_displaced' if props != 0 else 'destination_hand_loaded' if top > 0 and loaded
        else 'destination_other_support' if top > 0 and other > 0 else 'placed' if top > 0
        else 'source_table' if any(v > 0 and k.endswith('/basket_source_table/Collision/GlassTop') for k,v in reactions.items())
        else 'in_hand' if loaded else 'off_tables')
    times = [json.loads(line)['inference_s'] for line in (run/'policy_trace.jsonl').read_text().splitlines()]
    result.update(status='completed', success=outcome == 'placed', outcome=outcome,
        final_time_s=final['time_s'], tabletop_n=top, other_upward_n=other, hand_loaded=loaded,
        other_prop_displacement_m=props, standing_diagnostic=report['standing'],
        inference_median_s=float(np.median(times)), inference_p95_s=float(np.percentile(times,95)))
    return result


def summarize(out, *, quiet=False):
    plan = json.loads(PLAN.read_text())
    rows = []
    cache_path = out/'score_cache.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for model in ('groot', 'psi0'):
        for case in plan['cases']:
            row = dict(model=model, case=case['id'], category=case['class'], condition=case['condition'],
                       seed=case['policy_seed'], status='pending', success=None)
            run = out/model/case['id']
            if (run/'policy_result.json').exists():
                key = f"{model}/{case['id']}"
                stamp = (run/'policy_result.json').stat().st_mtime_ns
                if cache.get(key, {}).get('stamp') != stamp:
                    cache[key] = dict(stamp=stamp, result=score(run))
                row.update(cache[key]['result'])
            elif run.with_suffix('.failed').exists():
                row['status'] = 'infrastructure_error'
            rows.append(row)
    totals = {}
    for model in ('groot','psi0'):
        subset = [r for r in rows if r['model']==model]
        totals[model] = {category:dict(completed=sum(r['status']=='completed' for r in subset if category=='all' or r['category']==category),
            successes=sum(r['success'] is True for r in subset if category=='all' or r['category']==category),
            planned=sum(category=='all' or r['category']==category for r in subset)) for category in ('all','A','B','D','F')}
    result = dict(totals=totals, statuses=dict(Counter(r['status'] for r in rows)), rows=rows)
    cache_path.write_text(json.dumps(cache,indent=2)+'\n')
    temporary = out/'summary.partial.json'; temporary.write_text(json.dumps(result,indent=2)+'\n'); temporary.replace(out/'summary.json')
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (out/'summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    if not quiet:
        print(json.dumps(dict(totals=totals,statuses=result['statuses']), indent=2))
    return result


def has_faststart(path):
    """Check the top-level MP4 index precedes the media payload."""
    moov_seen = False
    with path.open('rb') as stream:
        while header := stream.read(8):
            size, tag = struct.unpack('>I4s', header)
            header_size = len(header)
            if size == 1:
                size = struct.unpack('>Q', stream.read(8))[0]
                header_size += 8
            if tag == b'mdat':
                return moov_seen
            if size < header_size:
                break
            moov_seen |= tag == b'moov'
            stream.seek(size - header_size, 1)
    return False


def check_policy_video(run, frames, budget_frames):
    import av
    from humanoid_newton.rendering.episode_render import check_video
    # The runner writes a 12-frame observation block before executing it; an
    # early task stop can leave up to 11 repeated image frames after the last state.
    video_frames = min(budget_frames, ((frames + REPLAN - 1) // REPLAN) * REPLAN)
    path = run/'policy_cameras.mp4'
    properties = check_video(path, video_frames, (SIZE[0] * len(VIEWS), SIZE[1]), FPS)
    with av.open(str(path)) as video:
        decoded = sum(1 for _ in video.decode(video=0))
    if decoded != video_frames:
        raise ValueError(f'Incomplete video decode: {run}')
    if not has_faststart(path):
        raise ValueError(f'MP4 index follows its media payload: {path}')
    with path.open('rb') as stream:
        sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(properties, decoded_frames=decoded, faststart=True, sha256=sha256, bytes=path.stat().st_size)


def audit_video(run, frames):
    properties = check_policy_video(run, frames, 60 * FPS)
    first = json.loads(next((run/'episode/frames.jsonl').open()))
    report = json.loads((run/'policy_result.json').read_text())
    expected = report['generalization']['robot_joint_q']
    if not np.allclose(first['joint_q_full'][:60], expected, rtol=0, atol=1e-6):
        raise ValueError(f'Policy-boundary pose mismatch: {run}')
    return dict(video=properties, decoded_frames=properties['decoded_frames'], initial_robot_pose_verified=True)


def watch(out):
    audit_path = out/'media_audit.json'
    audits = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    previous = None
    while True:
        result = summarize(out, quiet=True)
        for row in result['rows']:
            key = f"{row['model']}/{row['case']}"
            if row['status'] != 'completed' or key in audits:
                continue
            run = out/key
            report = json.loads((run/'policy_result.json').read_text())
            try:
                audits[key] = audit_video(run, report['frames'])
            except Exception as error:
                audits[key] = dict(error=f'{type(error).__name__}: {error}')
            audit_path.write_text(json.dumps(audits, indent=2)+'\n')
        compact = {m: v['all'] for m,v in result['totals'].items()}
        if compact != previous:
            print(json.dumps(dict(totals=compact, statuses=result['statuses'], media_errors={k:v for k,v in audits.items() if 'error' in v})),flush=True)
            previous = compact
        if result['statuses'].get('completed') == 120:
            break
        time.sleep(30)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'data/eval/a20gen_1117')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    watch(args.out) if args.watch else summarize(args.out)
