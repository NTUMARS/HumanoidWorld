"""Apply the room-swap contact override without disabling any collision."""
from contextlib import contextmanager

from ..room_layouts import layout_for


@contextmanager
def context_for(case):
    if case['category'] != 'E':
        yield
        return
    layout_for('A3', case)
    import humanoid_newton.runtime.project_scene as project_scene
    original = project_scene.apply_contact_overrides

    def apply(builder, overrides):
        # These replacement scenes contain no B4 garbage can; retain other overrides.
        adjusted = [dict(item, optional=True) if item.get('shape') == 'garbage_main_.*_collision_box'
                    else item for item in overrides]
        return original(builder, adjusted)

    project_scene.apply_contact_overrides = apply
    try:
        yield
    finally:
        project_scene.apply_contact_overrides = original
