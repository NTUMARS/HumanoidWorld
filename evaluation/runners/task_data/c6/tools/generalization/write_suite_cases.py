"""write_suite_cases.py OUT_JSON: the C6 fixed suite's case table for evaluation/task_suites (run_suite.py --task C6),
from c6_generalization.py: the ordinary 50 (normal_001..050, scene seeds 180000-180049) and the generalization 250 in
seed order (190000-190249; case ids <category><n>_<kind>, n counting within the category). Inference seeds are not
stored: prepare_runs.inference_seed_for_case gives each case its position in the full suite (42-341). As a9's
(evaluation/runners/task_data/a9/tools/generalization/write_suite_cases.py).

    PYTHONPATH=src:evaluation/runners "$HB_PYTHON" evaluation/runners/task_data/c6/tools/generalization/write_suite_cases.py \\
        evaluation/task_suites/c6/cases_20261215.json
"""
import json
from pathlib import Path
import sys

import c6_generalization as g

DURATION_S = 120


def main():
    out = Path(sys.argv[1])
    ordinary = [dict(case_id=f'normal_{k + 1:03d}', category='ordinary', kind='normal', variant={},
                     scene_seed=seed) for k, seed in enumerate(g.PLAIN_SEEDS)]
    counts, general = {}, []
    for k in range(g.PIPELINE_SIZE):
        seed = g.SUITE_FIRST + k
        case = g.suite_case(seed)
        counts[case['category']] = counts.get(case['category'], 0) + 1
        general.append(dict(case_id=f"{case['category']}{counts[case['category']]:03d}_{case['kind']}",
                            category=case['category'], kind=case['kind'], variant=case['params'], scene_seed=seed))
    doc = dict(task='C6', task_id='c6', duration_s=DURATION_S,
               source='evaluation/runners/c6_generalization.py (PIPELINE, PLAIN_SEEDS)',
               tool='evaluation/runners/task_data/c6/tools/generalization/write_suite_cases.py',
               ordinary=ordinary, generalization=general)
    out.write_text(json.dumps(doc, indent=1) + '\n')
    print(out, len(ordinary), len(general), counts)


if __name__ == '__main__':
    main()
