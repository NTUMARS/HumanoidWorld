"""G1 INSPIRE measurement groups resolved through explicit native body paths."""
from .physics_bindings import PhysicsBindings, unique_index


def inspire_body_names():
    """Names from the delivered g1_29dof_with_inspire_hand.xml model."""
    names = ['pelvis']
    for side in ('left', 'right'):
        names.append(f'{side}_hand_base_link')
        names.extend(f'{side}_hand_thumb_{part}' for part in
                     ('proximal_base', 'proximal', 'intermediate', 'distal'))
        names.extend(f'{side}_hand_{finger}_{part}'
                     for finger in ('index', 'middle', 'ring', 'pinky')
                     for part in ('proximal', 'intermediate'))
    return tuple(names)


def resolve_inspire_body_paths(snapshot, robot_root, *, include_feet=False):
    """Resolve source names only inside one explicitly selected USD instance."""
    if not isinstance(robot_root, str) or not robot_root.startswith('/') or robot_root == '/':
        raise ValueError('Explicit non-root robot instance path required')
    prefix = robot_root.rstrip('/') + '/'
    labels = [label for label in snapshot['body_labels'] if label.startswith(prefix)]
    paths = {}
    names = inspire_body_names() + (('left_ankle_roll_link', 'right_ankle_roll_link') if include_feet else ())
    for name in names:
        candidates = [label for label in labels if label.rsplit('/', 1)[-1] == name]
        if len(candidates) != 1:
            raise ValueError(f'Expected one {name} inside {robot_root}, found {len(candidates)}')
        paths[name] = candidates[0]
    return paths


def bind_inspire_task_roles(snapshot, body_paths, *, existing_roles=None):
    """Map XML names to exact imported body labels; never cross-env suffix match.

    Shape groups follow native shape_body ownership rather than guessed geom
    labels. The wrist reference uses the hand base, not a finger joint.
    """
    missing = set(inspire_body_names()) - body_paths.keys()
    if missing:
        raise ValueError(f'Missing G1 INSPIRE body paths: {sorted(missing)}')
    if len(set(body_paths[name] for name in inspire_body_names())) != len(inspire_body_names()):
        raise ValueError('Robot body mappings must be one-to-one')
    indices = {name: unique_index(snapshot['body_labels'], body_paths[name])
               for name in inspire_body_names()}

    def shapes(names):
        selected = []
        for name in names:
            attached = [snapshot['shape_labels'][i] for i, body in enumerate(snapshot['shape_body'])
                        if body == indices[name]]
            if not attached:
                raise ValueError(f'No native shapes for {name}; merged bodies need explicit adapter support')
            selected.extend(attached)
        return selected

    for side in ('left', 'right'):
        name = side + '_ankle_roll_link'
        if name in body_paths:
            indices[name] = unique_index(snapshot['body_labels'], body_paths[name])
    roles = dict(existing_roles or {})
    additions = {'robot': dict(body=body_paths['pelvis'])}
    for side in ('left', 'right'):
        name = side + '_ankle_roll_link'
        if name in indices:
            additions[side + '_foot'] = dict(body=body_paths[name], shapes=shapes([name]))
    hands = {}
    for side in ('left', 'right'):
        base = f'{side}_hand_base_link'
        thumb = [name for name in indices if name.startswith(f'{side}_hand_thumb_')]
        fingers = [name for name in indices if name.startswith(f'{side}_hand_')
                   and name not in thumb and name != base]
        additions[f'{side}_wrist'] = dict(body=body_paths[base])
        additions[f'{side}_thumb'] = dict(shapes=shapes(thumb))
        additions[f'{side}_fingers'] = dict(shapes=shapes(fingers))
        additions[f'{side}_hand'] = dict(shapes=shapes([base]+thumb+fingers))
        hands[side] = dict(wrist=f'{side}_wrist', thumb=f'{side}_thumb', fingers=f'{side}_fingers')
    if roles.keys() & additions.keys():
        raise ValueError('Robot measurement roles collide with scene roles')
    roles.update(additions)
    return PhysicsBindings(snapshot, roles), hands, ('left_hand', 'right_hand')
