"""Locate the immutable A3 case archive and receipt for queue execution."""
from pathlib import Path


def case_paths(directory, case_id):
    if not case_id or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_' for c in case_id):
        raise ValueError('invalid case identifier')
    archive = Path(directory) / (case_id + '.tar.gz')
    return archive, archive.with_suffix('.json')
