"""Replay saved policy queries directly through ACT, bypassing the socket."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.runtime import BaselinePolicy, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--wait-for-results', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.suite/'manifest.json').read_text())
    if sha256(args.checkpoint/'model.pt') != manifest['checkpoint_identity']['sha256']:
        raise ValueError('Wrong checkpoint for this suite')
    policy = BaselinePolicy(args.checkpoint, device='cuda:0', policy='act', robot='g1')
    pending = {c['id']:c for c in manifest['cases']}
    records = []
    while pending:
        ready = [k for k in pending if (args.suite/k/'result.json').exists()]
        if not ready:
            if not args.wait_for_results or (args.suite/'paused.json').exists():
                raise RuntimeError(f'Missing results for {list(pending)}')
            time.sleep(10)
            continue
        for key in ready:
            case = pending.pop(key)
            folder = args.suite/key
            result = json.loads((folder/'result.json').read_text())
            if result['invalid'] or result['mode'] != 'ACT_closed_loop':
                raise RuntimeError(f'{key}: expected valid ACT rollout')
            trace = [json.loads(s) for s in (folder/'actions.jsonl').read_text().splitlines()]
            executed = np.asarray([r['action'] for r in trace], np.float32)
            if executed.shape != (result['periods'], 76):
                raise ValueError(f'{key}: incomplete action trace')
            max_error = 0.
            for frame in range(0, len(trace), 16):
                with np.load(folder/'query_inputs'/f'{frame:06d}.npz') as q:
                    images = {name:q[name] for name in policy.cameras}
                    predicted, _ = policy.predict(images,q['state'],seed=case['policy_seed']*100000+frame)
                    online = q['action'][:16]
                    np.testing.assert_allclose(predicted,online,rtol=1e-5,atol=1e-6)
                    max_error = max(max_error,float(np.abs(predicted-online).max()))
                    segment = executed[frame:frame+16]
                    np.testing.assert_array_equal(segment,online[:len(segment)])
            records.append(dict(case=key, rows=len(trace), queries=result['queries'],
                                max_abs_error=max_error, action_trace_matches=True))
            print(json.dumps(records[-1]),flush=True)
    out = dict(checkpoint=manifest['checkpoint_identity'], cases=records, passed=True,
               queries=sum(r['queries'] for r in records), rows=sum(r['rows'] for r in records),
               max_abs_error=max(r['max_abs_error'] for r in records))
    (args.suite/'act_inference_parity.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__ == '__main__':
    main()
