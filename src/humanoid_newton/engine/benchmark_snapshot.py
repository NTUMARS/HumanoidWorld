"""Copy coherent Newton state and contact identities for independent task checks."""
import math
import numpy as np


def capture_benchmark_snapshot(model, state, contacts, *, step, sim_time_s,
                               soft_solver=None, soft_prop_paths=()):
    """Call while stepping is paused, after contact collection for this exact step.

    Shape IDs are retained: all static bodies may be -1, so body-only matching
    cannot distinguish table contact from ground contact. Velocities preserve
    Newton's native body_qd convention and are not reinterpreted here.
    """
    if type(step) is not int or step < 0 or contacts.step_id != step or contacts.overflow:
        raise ValueError('Stale or invalid benchmark contact snapshot')
    if not math.isfinite(sim_time_s) or sim_time_s < 0:
        raise ValueError('Invalid simulation timestamp')
    arrays = {}
    for name in ('body_q', 'body_qd', 'joint_q', 'joint_qd'):
        array = getattr(state, name).numpy().copy()
        if not np.isfinite(array).all():
            raise ValueError(f'Nonfinite benchmark state: {name}')
        arrays[name] = array.tolist()
    bodies = list(model.body_label)
    joints = list(model.joint_label)
    shapes = list(model.shape_label)
    if len(set(bodies)) != len(bodies) or len(set(joints)) != len(joints):
        raise ValueError('Ambiguous model body/joint identities')
    if len(arrays['body_q']) != len(bodies) or len(arrays['body_qd']) != len(bodies):
        raise ValueError('Model/state body count mismatch')
    shape_body = model.shape_body.numpy().tolist()
    pairs = []
    for pair in contacts.pairs:
        if (not 0 <= pair.shape_a < len(shapes) or not 0 <= pair.shape_b < len(shapes)
                or shape_body[pair.shape_a] != pair.body_a or shape_body[pair.shape_b] != pair.body_b):
            raise ValueError('Contact identity mismatch')
        pairs.append([pair.shape_a, pair.shape_b])
    snapshot = dict(step=step, sim_time_s=sim_time_s, **arrays,
                body_labels=bodies, joint_labels=joints, shape_labels=shapes,
                shape_body=shape_body, joint_q_start=model.joint_q_start.numpy().tolist(),
                contact_shape_pairs=pairs, contact_overflow=0,
                body_pose_convention='xyz_xyzw', body_velocity_convention='newton_native')
    if hasattr(model, 'joint_qd_start'):
        snapshot['joint_qd_start'] = model.joint_qd_start.numpy().tolist()
    def contact_rows(value, width, name):
        if value is None:
            return None
        if len(value) != len(pairs):
            raise ValueError(f'Mismatched native {name} count')
        try:
            array = np.asarray(value, dtype=float).reshape((-1, width))
        except ValueError as error:
            raise ValueError(f'Invalid native {name} shape') from error
        if array.shape != (len(pairs), width) or not np.isfinite(array).all():
            raise ValueError(f'Invalid native {name} values')
        return array.tolist()

    forces = contact_rows(contacts.spatial_forces_native, 6, 'contact force')
    point_a = contact_rows(contacts.points_a_local_m, 3, 'contact point A')
    point_b = contact_rows(contacts.points_b_local_m, 3, 'contact point B')
    if (point_a is None) != (point_b is None):
        raise ValueError('Native contact points must be paired')
    if forces is not None:
        snapshot.update(contact_spatial_forces_native=forces,
                        contact_force_convention='newton_world_force_on_shape0_by_shape1')
    if point_a is not None:
        snapshot.update(contact_points_a_local_m=point_a,
                        contact_points_b_local_m=point_b,
                        contact_point_convention='body_local_or_world_for_static')
    if soft_prop_paths:
        _capture_soft_snapshot(snapshot, model, state, soft_solver, soft_prop_paths)
    return snapshot


def _capture_soft_snapshot(snapshot, model, state, solver, requested_paths):
    """Copy selected deformables and final-iterate native contact diagnostics.

    This is a version-pinned evidence contract. A force from the private VBD
    diagnostic is retained with its scope; predicate calibration is separate.
    """
    from .home_soft.soft_contact_diagnostics import contact_diagnostics

    paths = tuple(requested_paths)
    if solver is None or solver.model is not model or len(set(paths)) != len(paths):
        raise ValueError('Invalid soft snapshot solver or requested paths')
    props = {prop.path: prop for prop in getattr(model, 'soft_props', ())}
    if set(paths) - props.keys():
        raise ValueError(f'Unknown soft prop paths: {sorted(set(paths) - props.keys())}')
    solver.check_soft_state(state)
    position = state.particle_q.numpy().copy()
    velocity = state.particle_qd.numpy().copy()
    if (position.shape != (model.particle_count, 3) or velocity.shape != position.shape
            or not np.isfinite(position).all() or not np.isfinite(velocity).all()):
        raise ValueError('Invalid soft particle state')
    destination = solver.coupled._entries['soft'].state_1
    destination_position = destination.particle_q.numpy()
    if (destination_position.shape != position.shape
            or not np.allclose(destination_position, position, rtol=0., atol=1.e-6)):
        raise ValueError('Soft contact iterate does not match snapshot particle state')
    objects = {}
    for path in paths:
        prop = props[path]
        if (not 0 <= prop.start < prop.stop <= model.particle_count
                or prop.stop - prop.start != len(prop.vertices)):
            raise ValueError(f'Invalid soft particle range: {path}')
        objects[path] = dict(particle_start=prop.start, particle_stop=prop.stop,
                             positions_world_m=position[prop.start:prop.stop].tolist(),
                             velocities_world_mps=velocity[prop.start:prop.stop].tolist(),
                             triangles=np.asarray(prop.faces).tolist())
    diagnostic = contact_diagnostics(solver, all_contacts=True)
    rows = []
    for pair in diagnostic['pairs']:
        ids = [index for index in pair['particle_indices'] if index >= 0]
        if not ids:
            raise ValueError('Soft contact has no particle identity')
        owners = [path for path, entry in objects.items()
                  if ids and all(entry['particle_start'] <= index < entry['particle_stop'] for index in ids)]
        if not owners:
            if any(prop.start <= index < prop.stop for index in ids
                   for prop in (props[path] for path in paths)):
                raise ValueError('Soft contact spans selected and unselected objects')
            continue
        shape = pair['shape_id']
        values = (pair['normal_force_n'], pair['gap_m'], *pair['force_n'], *pair['point_world_m'],
                  *pair['normal_world'], *pair['barycentric'])
        if (len(owners) != 1 or not 0 <= shape < len(snapshot['shape_labels'])
                or snapshot['shape_labels'][shape] != pair['shape_label']
                or not np.isfinite(values).all() or pair['normal_force_n'] < 0
                or not np.isclose(sum(pair['barycentric']), 1., atol=1.e-4)):
            raise ValueError('Invalid soft contact identity or value')
        rows.append(dict(object_path=owners[0], shape_id=shape,
                         particle_indices=pair['particle_indices'],
                         barycentric=pair['barycentric'], point_world_m=pair['point_world_m'],
                         normal_world=pair['normal_world'], force_world_n=pair['force_n'],
                         gap_m=pair['gap_m'],
                         normal_force_n=pair['normal_force_n'],
                         proxy_offset_m=pair['proxy_offset_m']))
    snapshot.update(soft_objects=objects, soft_contact_pairs=rows,
                    soft_contact_overflow=0,
                    soft_contact_scope=diagnostic['scope'])


def shapes_touch(snapshot, first_shapes, second_shapes):
    """Match explicit shape groups, including independently identified statics."""
    first, second = set(first_shapes), set(second_shapes)
    if not first or not second or first & second:
        raise ValueError('Contact groups must be nonempty and disjoint')
    if any(type(i) is not int or not 0 <= i < len(snapshot['shape_labels']) for i in first | second):
        raise ValueError('Unknown shape ID')
    if snapshot['contact_overflow']:
        raise ValueError('Contact overflow')
    return any((a in first and b in second) or (b in first and a in second)
               for a, b in snapshot['contact_shape_pairs'])
