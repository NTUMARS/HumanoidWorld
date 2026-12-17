"""Keep baseline collision overrides compatible with the A7 room swap."""
from contextlib import contextmanager

from ..room_layouts import layout_for


@contextmanager
def context_for(case):
    if not case or case['variant']['kind'] != 'scene_transfer':
        yield
        return
    layout_for('A7', case)
    import humanoid_newton.runtime.project_scene as project_scene
    original = project_scene.apply_contact_overrides

    def apply(builder, overrides):
        adjusted = [dict(item, optional=True) if item.get('shape') == 'garbage_main_.*_collision_box'
                    else item for item in overrides]
        return original(builder, adjusted)

    project_scene.apply_contact_overrides = apply
    try:
        yield
    finally:
        project_scene.apply_contact_overrides = original
