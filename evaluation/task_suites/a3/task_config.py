"""Build task metadata from the recorded refrigerator scene."""

def fridge_task_config(execution):
    scene_id = execution['actual_initial_scene']['id']
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError('recorded refrigerator scene must have an ID')
    return {'id': 'b4_fridge_open', 'scene': scene_id,
            'episode': {'max_duration_s': 60.0}}
