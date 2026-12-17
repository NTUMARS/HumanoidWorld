"""Validate the fixed allocation for a generalization suite."""
from collections import Counter
import json


COUNTS = dict(A=100, B=50, C=50, D=50, E=50)


def case_appearance(plan, row):
    return {**plan['conditions'].get(row['condition'], {}), **row.get('appearance', {})}


def validate_cases(rows, *, seed_key, setting):
    """Count physical settings separately from policy seeds and identifiers."""
    ids = [row['id'] for row in rows]
    seeds = [row[seed_key] for row in rows]
    if Counter(case[0] for case in ids) != COUNTS or len(set(ids)) != len(ids):
        raise ValueError('Invalid generalization case allocation')
    if len(set(seeds)) != len(seeds):
        raise ValueError('Generalization cases must have unique seeds')
    signatures = [json.dumps(setting(row), sort_keys=True) for row in rows]
    if len(set(signatures)) != len(signatures):
        raise ValueError('Generalization cases must have unique settings')
