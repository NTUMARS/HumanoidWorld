"""write_suite_cases.py OUT_JSON: the A9 fixed suite's case table for evaluation/task_suites (run_suite.py --task A9),
from a9_generalization.py: the ordinary 50 (normal_001..050, scene seeds 240000-240049) and the generalization 300 in
seed order (250000-250299; case ids <category><n>_<kind>, n counting within the category). Inference seeds are not
stored: prepare_runs.inference_seed_for_case gives each case its position in the full suite (42-391). As A1's
(evaluation/runners/task_data/a1_bread_microwave/tools/generalization/write_suite_cases.py).

    PYTHONPATH=src:evaluation/runners .venv_sim/bin/python evaluation/runners/task_data/a9/tools/generalization/write_suite_cases.py \\
        evaluation/task_suites/a9/cases_20261212.json
"""
import json
from pathlib import Path
import sys

import a9_generalization as g

DURATION_S = 60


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
    doc = dict(task='A9', task_id='a9', duration_s=DURATION_S,
               source='evaluation/runners/a9_generalization.py (PIPELINE, PLAIN_SEEDS)',
               tool='evaluation/runners/task_data/a9/tools/generalization/write_suite_cases.py',
               ordinary=ordinary, generalization=general)
    out.write_text(json.dumps(doc, indent=1) + '\n')
    print(out, len(ordinary), len(general), counts)


if __name__ == '__main__':
    main()
