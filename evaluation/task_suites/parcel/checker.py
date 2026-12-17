"""Score measured parcel task predicates from a live environment."""

from __future__ import annotations

import math

from .a12_retention import retained
from .a12_impact import CHECK, within_limit


TASKS = {
    'A12': {
        'title': 'Carry a parcel through the bedroom door',
        'source_id': 'a12',
        'scene': 'task_scan_081',
        'levels': ['L3'],
        'predicates': ('fully_in_bedroom', 'parcel_retained', CHECK, 'carry_arm_posture', 'standing'),
    },
}


def _physical_checks(predicates):
    measured = {name: row.get('measured', {}) for name, row in predicates.items()}
    standing = measured['standing']['pelvis_z_m']
    minimum = predicates['standing']['args']['min_pelvis_z_m']
    checks = {'standing': math.isfinite(standing) and math.isfinite(minimum) and standing >= minimum}
    hands = measured['parcel_retained']
    posture = measured['carry_arm_posture']['stages']
    checks.update(
        fully_in_bedroom=measured['fully_in_bedroom']['rear_clearance_m'] > 0,
        parcel_retained=retained(hands),
        carry_arm_posture=bool(posture)
        and all(
            set(arms) == {'left', 'right'} and all(side['violations'] == 0 for side in arms.values())
            for arms in posture.values()
        ),
    )
    checks[CHECK] = within_limit(measured[CHECK])
    return checks


def score(task, rows):
    """Use the same terminal predicates for plain and generalized episodes.

    Missing measurement/predicate evidence is an invalid rollout. Predicate
    values also capture state-machine events (crossing the doorway and parcel loss)
    that cannot be inferred from a terminal position alone.
    """
    names = TASKS[task]['predicates']
    predicates = {row['name']: row for row in rows}
    if len(predicates) != len(rows) or set(predicates) != set(names):
        raise ValueError(f'{task}: expected exactly these predicates: {", ".join(names)}')
    if any(type(row.get('value')) is not bool for row in rows):
        raise ValueError(f'{task}: each predicate must have a boolean result')
    physical_checks = _physical_checks(predicates)
    checks = {name: predicates[name]['value'] and physical_checks.get(name, True) for name in names}
    return dict(
        success=all(checks.values()),
        physical_checks=checks,
        failed_checks=[name for name, passed in checks.items() if not passed],
    )
