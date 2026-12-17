"""On-demand readback of the pinned VBD contact law and proxy geometry.

This does not refresh collision buffers or change the simulation state. Forces
are evaluated at the final destination iterate, not inferred from visual overlap.
Private kernel ABI: Newton 1.5.1 rigid_vbd_kernels._eval_soft_ef_contact.
"""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from newton._src.solvers.vbd.rigid_vbd_kernels import _eval_soft_ef_contact


@wp.kernel
def evaluate_contacts(q: wp.array[wp.vec3], previous: wp.array[wp.vec3],
    radius: wp.array[float], corners: wp.array[wp.vec3i], bary: wp.array[wp.vec3],
    ke: wp.array[float], kd: wp.array[float], mu: wp.array[float], epsilon: float,
    shape_body: wp.array[int], body_q: wp.array[wp.transform], body_previous: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector], body_com: wp.array[wp.vec3], shape: wp.array[int],
    body_pos: wp.array[wp.vec3], body_vel: wp.array[wp.vec3], normal: wp.array[wp.vec3],
    margin: wp.array[float], dt: float, forces: wp.array[wp.vec3]):
    i = wp.tid()
    force, hessian, point = _eval_soft_ef_contact(i, corners[i], bary[i], q, previous,
        radius, ke[i], kd[i], mu[i], epsilon, shape_body, body_q, body_previous,
        body_qd, body_com, shape, body_pos, body_vel, normal, margin, dt)
    forces[i] = force


def contact_diagnostics(solver, *, all_contacts=False):
    """Return final-iterate soft forces; optionally include non-hand shapes.

    The force readback uses Newton 1.5.1's private VBD kernel and is diagnostic
    until calibrated against positive and negative physical contact cases.
    """
    c, soft = solver.contacts, solver.soft
    count = int(c.soft_contact_count.numpy()[0])
    if count > c.soft_contact_max:
        raise ValueError('Soft contact diagnostic capacity exceeded')
    if not count or not hasattr(solver, 'last_dt'):
        return dict(pairs=[], scope='final_soft_destination_iterate')
    state = solver.coupled._entries['soft'].state_1
    m = soft.model
    force = wp.empty(count, dtype=wp.vec3, device=m.device)
    wp.launch(evaluate_contacts, count, inputs=[state.particle_q, soft.particle_q_prev,
        m.particle_radius, c.soft_contact_indices, c.soft_contact_barycentric,
        soft.body_particle_contact_penalty_k, soft.body_particle_contact_material_kd,
        soft.body_particle_contact_material_mu, soft.friction_epsilon, m.shape_body,
        state.body_q, soft._coupling_body_q_prev_snapshot, state.body_qd, m.body_com, c.soft_contact_shape,
        c.soft_contact_body_pos, c.soft_contact_body_vel, c.soft_contact_normal,
        m.shape_margin, solver.last_dt, force], device=m.device)
    forces = force.numpy()
    shapes = c.soft_contact_shape.numpy()[:count]
    bodies = m.shape_body.numpy()[shapes]
    local = c.soft_contact_body_pos.numpy()[:count]
    source_pose = solver.current_state().body_q.numpy()
    proxy_pose = state.body_q.numpy()
    source, proxy = local.copy(), local.copy()
    moving = bodies >= 0
    for result, pose in ((source, source_pose), (proxy, proxy_pose)):
        result[moving] = Rotation.from_quat(pose[bodies[moving], 3:]).apply(local[moving]) + pose[bodies[moving], :3]
    normal = c.soft_contact_normal.numpy()[:count]
    indices = c.soft_contact_indices.numpy()[:count]
    weights = c.soft_contact_barycentric.numpy()[:count]
    particle_q = state.particle_q.numpy()
    pairs = []
    for i, body in enumerate(bodies):
        if not all_contacts and (body < 0 or '_hand_' not in m.body_label[body]):
            continue
        fn = max(0., float(np.dot(forces[i], normal[i])))
        valid = indices[i] >= 0
        if not valid.any():
            raise ValueError('Soft contact has no particle identity')
        point = (particle_q[indices[i, valid]] * weights[i, valid, None]).sum(axis=0)
        pair = dict(contact_index=i,
            body=m.body_label[body].rsplit('/', 1)[-1] if body >= 0 else None,
            normal_force_n=fn, force_n=forces[i].tolist(),
            point_world_m=point.tolist(), normal_world=normal[i].tolist(),
            proxy_offset_m=float(np.linalg.norm(proxy[i] - source[i])),
            proxy_normal_offset_m=float(np.dot(proxy[i] - source[i], normal[i])))
        if all_contacts:
            radius = float(m.particle_radius.numpy()[indices[i, valid]].max())
            pair.update(shape_id=int(shapes[i]), shape_label=m.shape_label[int(shapes[i])],
                particle_indices=indices[i].tolist(), barycentric=weights[i].tolist(),
                gap_m=float(np.dot(point - source[i], normal[i]) - radius
                            - m.shape_margin.numpy()[shapes[i]]))
        pairs.append(pair)
    result = dict(pairs=pairs, scope='final_soft_destination_iterate')
    props = getattr(solver, 'props', ())
    if props:
        source_mass = solver.model.particle_mass.numpy()
        soft_mass = m.particle_mass.numpy()
        result['object_materials'] = {p.key: dict(configured_mass_kg=p.mass_kg,
            source_particle_mass_kg=float(source_mass[p.start:p.stop].sum(dtype=np.float64)),
            soft_particle_mass_kg=float(soft_mass[p.start:p.stop].sum(dtype=np.float64)),
            effective_young_pa=p.young_pa, thickness_m=p.thickness_m, sealed=p.sealed) for p in props}
        for prop in props:
            if getattr(prop, 'paper_material', None) is not None:
                result['object_materials'][prop.key].update(
                    constitutive_model='TongLi310_v0.1.1_orthotropic_plastic_paper',
                    source_paper_parameters=prop.paper_material['paper'],
                    particle_thickness_range_m=[float(prop.particle_thickness.min()),
                                                float(prop.particle_thickness.max())],
                    glue_contributions=len(prop.seam_pairs))
            elif prop.key == 'paper_cup_double_wall':
                result['object_materials'][prop.key].update(
                    constitutive_model='native_equivalent_isotropic_shell_explicit_rollback',
                    source_anisotropy_and_plasticity_preserved=False,
                    glue_contributions=len(prop.seam_pairs))
    plastic = getattr(solver, 'plasticity', None)
    if plastic is not None:
        difference = plastic.rest.numpy() - plastic.original.numpy()
        change = np.abs(np.arctan2(np.sin(difference), np.cos(difference)))
        result['plastic_creases'] = dict(edges=int(np.count_nonzero(change > 1.e-4)),
                                        max_rest_angle_change_rad=float(change.max(initial=0.)))
    return result
