"""Resolve scene-authored relative identities into one environment's native roles."""
from pathlib import PurePosixPath

from .physics_bindings import PhysicsBindings


def bind_scene_roles(snapshot, templates, root):
    """Expand explicit environment-relative paths; never suffix-match other worlds.

    body_shapes selects shapes owned by the exact body index, not descendant
    names. The resulting expanded roles must be frozen in episode metadata.
    """
    if not root.startswith('/') or root.endswith('/'):
        raise ValueError('Expected an absolute environment root without trailing slash')

    def path(relative):
        if (not isinstance(relative, str) or not relative or
                PurePosixPath(relative).is_absolute() or
                any(part in ('', '.', '..') for part in relative.split('/'))):
            raise ValueError(f'Invalid environment-relative binding: {relative!r}')
        return root + '/' + relative

    roles = {}
    for name, template in templates.items():
        if set(template) - {'body', 'joint', 'shapes', 'body_shapes'}:
            raise ValueError(f'Unknown binding fields for {name}')
        entry = {key: path(template[key]) for key in ('body', 'joint') if key in template}
        if 'shapes' in template:
            entry['shapes'] = [path(value) for value in template['shapes']]
        if 'body_shapes' in template:
            if template['body_shapes'] is not True or 'body' not in entry or 'shapes' in entry:
                raise ValueError('body_shapes requires one body and no explicit shapes')
            matches = [i for i, label in enumerate(snapshot['body_labels']) if label == entry['body']]
            if len(matches) != 1:
                raise ValueError(f'Expected one body for {name}')
            entry['shapes'] = [label for label, owner in zip(
                snapshot['shape_labels'], snapshot['shape_body'], strict=True) if owner == matches[0]]
        roles[name] = entry
    return PhysicsBindings(snapshot, roles)
