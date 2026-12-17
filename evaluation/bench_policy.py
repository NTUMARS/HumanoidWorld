"""Inference latency of a registered policy: step 1 of the speed-up standard (evaluation/README.md#fast-evaluation).

Starts the policy's server in its own interpreter, as an evaluation run does (or attaches to a persistent one through
HB_POLICY_SERVER_DIR), sends --requests synthetic requests of the interface's shapes (480x640 head and chest frames, a
standing state44 with both hands open, an empty action history; the video frames too when the model asks for them)
and reports the model's load time, its own time per request (the server's head_s, other clients' requests excluded)
and the round trip. The first request is reported apart (warm-up: CUDA graphs, cuDNN autotuning, lazy loading).

A model far slower than its size suggests (about 0.05-0.15 s for a 2-3 B VLA on the RTX 5090) is profiled next:
py-spy dump --pid <server pid> (the server's interpreter needs py-spy, ptrace_scope 1: run py-spy as the parent,
`py-spy record -o out.json --format speedscope -- <server command>`) or the torch profiler; a known cause has its
fix in evaluation/inference_speedups.py.

    PYTHONPATH=evaluation .venv_sim/bin/python evaluation/bench_policy.py --policy FLASH/b6v6_b512_s14000 \\
        --task 'Pick up the chip barrel from the cart, walk to the pedal bin, step on its pedal and drop it in.'
Writes <out>/bench.json (default results/outputs/bench_policy/<policy>_<time>/); needs the GPU the evaluation uses.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import time

import numpy as np

from policy_client import ACTION_SPACES, PolicyClient, resolve_policy

REPO = Path(__file__).resolve().parents[1]


def synthetic_request(width, video_frames, seed=0):
    rng = np.random.default_rng(seed)
    images = {view: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for view in ('ego_view', 'chest')}
    hands = [1., 1., 1., 1., 1., 0.]  # DFX6 open, thumb rotation 0 (the benchmark's open hand)
    state = np.r_[np.zeros(29), hands, hands, [0., 0., -1.]].astype(np.float32)
    request = dict(current=images, history=images, state=state, past_actions=np.zeros((40, width), np.float32),
                   history_valid=np.zeros(40, np.float32))
    if video_frames:
        request['video'] = {view: np.repeat(image[None], video_frames, axis=0) for view, image in images.items()}
    return request


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', required=True, help='<Policy>/<checkpoint> (evaluation/policy/<Policy>/deploy.yml)')
    p.add_argument('--task', required=True, help="the instruction the evaluation passes (--task-text), verbatim")
    p.add_argument('--requests', type=int, default=20)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    cfg = resolve_policy(a.policy)
    out = a.out or REPO/'results/outputs/bench_policy'/f"{cfg['name'].replace('/', '_')}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    client = PolicyClient(out, policy=a.policy, task=a.task, device=a.device)
    loaded = time.monotonic() - started
    report = client.report
    request = synthetic_request(ACTION_SPACES[cfg['action_space']], int(report.get('video_frames') or 0))
    heads, walls = [], []
    try:
        for k in range(a.requests):
            t0 = time.monotonic()
            meta, _ = client.predict(frame=k*16, history_frame=k*16, seed=1000 + k, **request)
            walls.append(time.monotonic() - t0)
            heads.append(float(meta['head_s']))
    finally:
        client.close()

    def stats(values):
        return dict(median=round(statistics.median(values), 4), mean=round(statistics.fmean(values), 4),
                    max=round(max(values), 4)) if values else None
    result = dict(policy=cfg['name'], task=a.task, device=a.device, requests=a.requests,
                  shared_server=report.get('shared_server'), load_seconds=report.get('load_seconds'),
                  client_wait_to_ready_s=round(loaded, 1), first_request=dict(head_s=round(heads[0], 4),
                                                                              round_trip_s=round(walls[0], 4)),
                  head_s=stats(heads[1:]), round_trip_s=stats(walls[1:]),
                  speedups={k: report[k] for k in ('patch_embed', 'speedups') if k in report},
                  measured_at=datetime.now().isoformat(timespec='seconds'))
    (out/'bench.json').write_text(json.dumps(result, indent=1, default=str) + '\n')
    print(json.dumps(result, indent=1, default=str))
    print(out/'bench.json')


if __name__ == '__main__':
    main()
