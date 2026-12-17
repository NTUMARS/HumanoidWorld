"""Apply the published A11 dual-table criteria to every trial."""
import json

from .assets import CACHE, MODEL_SHA
from .cases import plan_row
from ..parcel.live_start import check_record
from ..policy_binding import matches_binding, run_checkpoint


def score(rows):
    predicates = {r['name']: r for r in rows}
    names = ('parcel_on_window_table', 'released', 'feet_planted', 'standing')
    if len(rows) != len(names) or set(predicates) != set(names):
        raise ValueError('Missing or repeated A11 predicate')
    if any(type(r['value']) is not bool for r in rows):
        raise ValueError('Expected boolean predicates')
    table = predicates['parcel_on_window_table']['measured']
    contacts = table['contact_shapes']
    checks = dict(
        parcel_on_window_table=(
            table['supported'] is True and type(table['footprint_overlap_fraction']) in (float, int)
            and .80 <= table['footprint_overlap_fraction'] <= 1.
            and bool(contacts) and table['support_surface'] in contacts
            and all(c.endswith(('/window_table_top', '/window_side_table_top')) for c in contacts)
        ),
        released=predicates['released']['value'],
        feet_planted=0 <= predicates['feet_planted']['measured']['max_unplanned_foot_drift_m'] <= .025,
        standing=predicates['standing']['measured']['pelvis_z_m'] >= .68,
    )
    failed = [n for n in names if not checks[n] or not predicates[n]['value']]
    return dict(success=not failed, failed_checks=failed, physical_checks=checks)


def summarize(output, cases, policy, source=CACHE):
    sha = run_checkpoint(output, cases, policy, task='A11', budget_s=60,
                         reference='ACT/a11_grasp', published_sha=MODEL_SHA)
    counts = {}
    for case in cases:
        name = case['case_id']
        file = output / policy / name / 'policy_result.json'
        if not file.is_file():
            raise ValueError(f'No completed A11 result for {name}. See the queue logs.')
        plan = plan_row(source, case)
        result = json.loads(file.read_text())
        expected = dict(
            task='A11',
            snapshot=plan['snapshot'],
            model_sha256=sha,
            action_fps=30,
            status='completed',
            policy=policy,
            budget_s=60,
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
            or result['binding']['task_config_sha256'] != plan['config_sha256']
            or result['policy_queries'] < 1
            or result['execution']['queries'] != result['policy_queries']
            or result['execution']['control_periods'] != result['sonic_acknowledged_periods']
            or result['execution']['control_rate_hz'] != 50
            or result['execution']['replan_frames'] != 12
            or result['sonic_acknowledged_periods'] != round(result['sim_time_s'] * 50)
            or (result['stop_reason'] == 'budget' and result['sonic_acknowledged_periods'] != 3000)
            or not check_record(result['start'], case)
            or not 0 < result['sim_time_s'] <= 60 + 1e-8
        ):
            raise ValueError(f'Invalid A11 rollout metadata for {name}')
        decision = score(result['predicates'])
        passed = decision['success'] and result['stop_reason'] == 'success'
        if (result['success'] is not passed or result['physical_checks'] != decision['physical_checks']
                or result['failed_checks'] != decision['failed_checks']):
            raise ValueError(f'Inconsistent A11 score for {name}')
        groups = ['all', case['category']]
        if case['category'] != 'plain':
            groups.append('generalization')
        if case['category'] == 'E':
            groups.append(case['variant'])
        for group in groups:
            row = counts.setdefault(group, dict(successes=0, total=0))
            row['successes'] += int(passed)
            row['total'] += 1
    return counts
