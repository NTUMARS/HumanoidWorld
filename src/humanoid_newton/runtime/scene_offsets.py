"""Reusable, data-only offsets for authored physical scene items.

Offsets are applied to a copy before USD authoring so visuals, static collision
bounds, and recorded scene metadata all resolve from the same coordinates.
"""
from copy import deepcopy
import math


def offset_named_positions(scene: dict, offsets: list[dict]) -> dict:
    """Translate uniquely named primitives, furniture, or scene instances.

    Each entry has ``kind``, ``name``, and a finite ``translation_m`` vector.
    Callers are responsible for dependent supports and attached decoration.
    """
    result = deepcopy(scene)
    groups = {'primitive': 'primitives', 'furniture': 'furniture',
              'instance': 'instances', 'fixed_object': 'fixed_objects'}
    used = set()
    for offset in offsets:
        kind, name = offset['kind'], offset['name']
        if kind not in groups or (kind, name) in used:
            raise ValueError(f'Invalid or duplicate physical position offset: {kind}/{name}')
        delta = offset['translation_m']
        if (not isinstance(delta, list) or len(delta) != 3 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in delta)):
            raise ValueError('Physical position offset requires three finite coordinates')
        matches = [item for item in result.get(groups[kind], []) if item['name'] == name]
        if len(matches) != 1:
            raise ValueError(f'Physical position offset requires one item: {kind}/{name}')
        item = matches[0]
        item['position_m'] = [a+b for a, b in zip(item['position_m'], delta)]
        used.add((kind, name))
    return result
