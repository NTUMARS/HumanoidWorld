"""Close the stalls that re-encoding left in an export (verify.py found them on the decoded videos).

    python fix_decoded.py <source root> <plan.json> <verify.json> <next plan.json>

Re-encoding smooths image differences that sat just above the limit (1.00-1.1x) to just below it, so a 3-frame stall
of the plan can read as a 4-frame stall in the exported video. For each such stall the same rule is applied on the
exported timeline (keep its first two and its last frame; at the start only the last), the removed positions are
mapped back to source rows (the success-flip frame stays protected) and the seams of the changed episodes are
measured again on the source. Writes the next plan and <next plan>.changed (the episodes to re-export and re-check).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import core
import features
import profiles


def main(src, plan_p, ver_p, out_p):
    plan = json.load(open(plan_p, encoding='utf-8'))
    holds = json.load(open(ver_p, encoding='utf-8'))['holds']
    info = json.loads((Path(src) / 'meta/info.json').read_text(encoding='utf-8'))
    prof = profiles.pick(info, plan.get('profile'))
    changed = []
    for r in plan['episodes']:
        i = int(r['ep'][3:9])
        hs = holds.get(str(i))
        if not hs:
            continue
        z = features.extract(src, i, prof)
        protect = core.success_protect(z.get('success'))
        kept = list(r['three']['kept_idx'])
        new = core.close_decoded(kept, hs, protect)
        if len(new) == len(kept):
            print('episode', i, 'nothing removable', hs)
            continue
        ep = core.Episode(z, plan['thr'])
        r['three'].update(kept_idx=new, kept=len(new), removed=r['n'] - len(new), seams=core.seams(ep, np.asarray(new)))
        r['three'].setdefault('decoded_fix_rounds', []).append(dict(holds=hs, removed_source_rows=sorted(set(kept) - set(new))))
        changed.append(i)
    Path(out_p).write_text(json.dumps(plan), encoding='utf-8')
    Path(out_p + '.changed').write_text(','.join(map(str, changed)), encoding='utf-8')
    print(json.dumps(dict(changed_episodes=len(changed), kept_total=sum(len(r['three']['kept_idx']) for r in plan['episodes']))))


if __name__ == '__main__':
    main(*sys.argv[1:5])
