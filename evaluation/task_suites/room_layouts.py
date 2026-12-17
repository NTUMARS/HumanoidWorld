"""E rooms of A3 and A7: five captured Kosmo environments (HF humanoid-benchmark/kosmo_assets), ten cases each.

The task object stays where training has it (A3: the refrigerator, A7: lower_cabinets_left_3) and is the only fixture
left; the robot keeps its training start. A captured room is placed round it so that a wall stands 3.5 cm behind the
object, the object's own volume is empty and the robot's working area is empty captured floor. The room is a visual
swap: physics is the floor and a wall slab behind the object. configs/scenes/eval_e_rooms_kosmo.json holds the pinned
source, the crop and each task's placement; infra/assets/build_eval_kosmo_rooms.py builds the scene assets from it.

The generalization manifests keep their 50 E cases (slots 1-10, five repeats each); slots 2k-1 and 2k share room k.
"""
from __future__ import annotations

import json
from pathlib import Path

LAYOUT_PATH = Path(__file__).resolve().parents[2] / 'configs/scenes/eval_e_rooms_kosmo.json'
LAYOUT = json.loads(LAYOUT_PATH.read_text(encoding='utf-8'))
ROOMS = LAYOUT['rooms']
LAYOUT_REVISION = 3
SLOTS_PER_ROOM = 2

TARGET = {'A3': 'refrigerator', 'A7': 'lower_cabinets_left_3'}
REAR_DEPTH = {'A3': .545, 'A7': .560}
WALL_GAP_M = LAYOUT['wall_gap_m']
CEILING_M = 2.6


def room_for_slot(slot):
    if slot not in range(1, SLOTS_PER_ROOM * len(ROOMS) + 1):
        raise ValueError(f'invalid E scene slot {slot}')
    return ROOMS[(slot - 1) // SLOTS_PER_ROOM]


def asset_id(task, room):
    return f'scene:project:eval_ek_{task.lower()}_{room["scene"]}'


def variant_for(task, slot):
    room = room_for_slot(slot)
    return {'kind': 'scene_transfer', 'scene': room['scene'], 'environment': room['environment'],
            'layout_revision': LAYOUT_REVISION, 'background_asset': asset_id(task, room)}


def is_rebuilt(case):
    return case['category'] == 'E' and case['variant'].get('layout_revision') == LAYOUT_REVISION


def layout_for(task, case):
    if case['variant'] != variant_for(task, case['slot']):
        raise ValueError(f'{task} E scene does not match its slot')
    return room_for_slot(case['slot'])


def install_room(task, scene, case, target):
    """Swap the room in world coordinates. Keep the robot and the task object untouched."""
    room = layout_for(task, case)
    scene.update(background_asset=case['variant']['background_asset'],
                 background_field='visual_usd', collision_field='collision_usd',
                 fixed_objects=[target], instances=[], visual_instances=[], furniture=[],
                 collision_corrections=[], area_lights=[])
    for key in ('articulated', 'distant_lights', 'shadow_catcher', 'shader_float_overrides',
                'fixture_lights', 'lighting_randomization', 'lighting_initialization', 'light_probe',
                'dome_lower'):
        scene.pop(key, None)

    # The captured room carries its own light. The task object is lit by a diffuse panel over the work area and
    # a smaller one over the object, as in the authored rooms of revision 2.
    from math import cos, radians, sin
    tx, ty, _ = target['position_m']
    angle = radians(target['rotation_deg'][2])
    for key, x, y, size, power in (
        ('room_ceiling', 1.05, 0., (2.25, 1.22), 12000.),
        ('work_ceiling', 1.02, 0., (1.16, .70), 7800.),
    ):
        wx, wy = tx + cos(angle)*x - sin(angle)*y, ty + sin(angle)*x + cos(angle)*y
        scene['area_lights'].append(dict(name=key, position_m=[wx, wy, CEILING_M - .065],
            target_m=[wx, wy, .2], width_m=size[0], height_m=size[1],
            intensity=power, temperature_k=4600))
    scene['scene_transfer_layout'] = room['scene']
