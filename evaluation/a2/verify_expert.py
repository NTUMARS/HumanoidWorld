"""Verify expert commands captured on the simulation side of the policy socket."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def verify(dataset, run):
    report = json.loads((run/'result.json').read_text())
    if (report['mode'] != 'expert_socket_diagnostic' or report['invalid']
            or not report['evaluation_started'] or not report['periods']):
        raise ValueError('Expected an executed expert socket diagnostic')
    ep = report['expert_episode']
    columns = ['action.motion_token', 'teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd']
    path = dataset/f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet'
    source = pq.read_table(path, columns=columns).to_pydict()
    expected = np.concatenate([np.asarray(source[c], np.float32) for c in columns], axis=1)
    rows = [json.loads(line) for line in (run/'actions.jsonl').read_text().splitlines()]
    if [r['frame'] for r in rows] != list(range(report['periods'])):
        raise ValueError('Missing, repeated or reordered action rows')
    captured = np.asarray([r['action'] for r in rows], np.float32)
    reference = expected[:len(rows)]
    if captured.shape != reference.shape or captured.tobytes() != reference.tobytes():
        raise ValueError('Policy socket output differs from source float32 commands')
    return dict(episode=ep, rows=len(rows), action_dim=captured.shape[1],
                bitwise_equal_float32=True, native_success=report['success'],
                source_columns=columns, mode=report['mode'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.dataset, args.run), indent=2))
