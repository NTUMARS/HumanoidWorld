"""Per-rollout evaluation-condition file for the A10 generalization sweep (runner ``--eval-conditions``).

One JSON object; every block is optional and an absent block changes nothing::

    {"schema_version": 1, "name": "a1_light_s01", "category": "A1",
     "appearance": {"config": "<path>", "preset": "<name>"},   # scene_appearance_v1 preset
     "display": {...},   # rendering/display_conditions.py: lights, distractors, floor overlay, camera pitch
     "image": {...}}     # rendering/image_conditions.py: RGB gain, exposure, blur, noise

``appearance.config`` is relative to the condition file (so the set moves with the checkout).
"""
from __future__ import annotations

import json
from pathlib import Path

from .display_conditions import validate_display_conditions
from .image_conditions import validate_image_conditions

_KEYS = {'schema_version', 'name', 'category', 'note', 'appearance', 'display', 'image'}


def load_eval_conditions(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict) or spec.get('schema_version') != 1 or set(spec) - _KEYS:
        raise ValueError(f'{path}: evaluation conditions need schema_version 1 and keys among {sorted(_KEYS)}')
    appearance = spec.get('appearance')
    if appearance is not None:
        if not isinstance(appearance, dict) or set(appearance) != {'config', 'preset'}:
            raise ValueError(f'{path}: appearance needs config and preset')
        spec['appearance'] = dict(appearance, config=str((path.parent / appearance['config']).resolve()))
    validate_display_conditions(spec.get('display'))
    validate_image_conditions(spec.get('image'))
    spec['source'] = str(path)
    return spec
