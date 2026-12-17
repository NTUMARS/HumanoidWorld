"""Validate completed A12 queue results and aggregate by category and room."""

from __future__ import annotations

import json

from .assets import MODEL_SHA
from .checker import score
from .live_start import check_record
from ..policy_binding import matches_binding, run_checkpoint


def summarize(output, cases, policy):
    sha = run_checkpoint(output, cases, policy, task='A12', budget_s=30,
                         reference='ACT/a12_step5000', published_sha=MODEL_SHA)
    counts = {}
    for case in cases:
        name = case['case_id']
        file = output / policy / name / 'policy_result.json'
        if not file.is_file():
            raise ValueError(f'No completed A12 result for {name}. See the queue logs.')
        result = json.loads(file.read_text())
        expected = dict(
            task='A12',
            status='completed',
            policy=policy,
            budget_s=30,
            case_id=name,
            category=case['category'],
            variant=case['variant'],
            seed=case['scene_seed'],
            layout_seed=case['layout_seed'],
            inference_seed=case['inference_seed'],
        )
        if (
            any(result.get(k) != value for k, value in expected.items())
            or not matches_binding(result, sha)
            or not check_record(result['start'], case)
            or not 0 < result['sim_time_s'] <= 30 + 1e-8
        ):
            raise ValueError(f'Invalid A12 rollout metadata for {name}')
        decision = score('A12', result['predicates'])
        passed = decision['success'] and result['stop_reason'] == 'success'
        if result['success'] is not passed:
            raise ValueError(f'Inconsistent A12 score for {name}')
        groups = ['all', case['category']]
        if case['category'] == 'E':
            groups.append(case['variant'])
        for group in groups:
            row = counts.setdefault(group, dict(successes=0, total=0))
            row['successes'] += int(passed)
            row['total'] += 1
    return counts
