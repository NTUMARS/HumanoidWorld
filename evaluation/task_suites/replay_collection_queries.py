"""Re-run saved A2/A26 ACT inputs with the installed checkpoint and compare chunks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['A2','A26'],required=True)
    p.add_argument('--run',type=Path,required=True,help='One completed native case directory')
    p.add_argument('--policy',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-queries',type=int)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--atol',type=float,default=1e-6)
    args=p.parse_args()
    from policy_client import resolve_policy
    from baselines.runtime import BaselinePolicy
    config=resolve_policy(args.policy)
    model=BaselinePolicy(config['checkpoint_path'],device=args.device,policy='act',robot='g1')
    result=json.loads((args.run/('result.json' if args.task=='A2' else 'policy_result.json')).read_text())
    folder=args.run/('query_inputs' if args.task=='A2' else 'queries')
    files=sorted(folder.glob('*.npz'))
    if args.max_queries is not None:files=files[:args.max_queries]
    if not files:raise ValueError('No saved native policy inputs')
    records=[]
    for file in files:
        frame=int(file.stem)
        with np.load(file) as query:
            if 'seed' in query:seed=int(query['seed'])
            elif args.task=='A2':seed=result['case']['policy_seed']*100000+frame
            else:seed=1234+result['seed']+frame
            action,_=model.predict({k:query[k] for k in ['ego_view','chest']},query['state'],seed=seed)
            expected=query['action'][:model.horizon]
        delta=float(np.max(np.abs(action-expected)))
        records.append(dict(frame=frame,seed=seed,max_abs_error=delta,passed=delta<=args.atol,
                            exact=bool(np.array_equal(action,expected))))
    checkpoint=Path(config['checkpoint_path'])
    if checkpoint.is_dir():checkpoint=checkpoint/'model.pt'
    with checkpoint.open('rb') as stream:checkpoint_sha256=hashlib.file_digest(stream,'sha256').hexdigest()
    receipt=dict(task=args.task,scope='Saved-input inference parity; not a task-success score',
                 checkpoint_sha256=checkpoint_sha256,queries=len(records),
                 passed=all(r['passed'] for r in records),records=records)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(passed=receipt['passed'],queries=len(records),max_abs_error=max(r['max_abs_error'] for r in records))))
    return 0 if receipt['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
