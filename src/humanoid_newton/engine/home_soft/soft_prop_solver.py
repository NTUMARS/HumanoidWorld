"""One physics owner for the robot/bin and the configured deformable surfaces.

Pinned Newton 1.5.1 SolverCoupledProxy handles two-way contact impulses. The
robot retains the existing MuJoCo contact backend and motor parameters.
"""
import numpy as np
import os
import newton
import warp as wp
from newton.solvers.experimental.coupled import SolverCoupledProxy

from .shell_vbd import ComovingTranslationVBD
from .soft_props import assert_all_soft

# Deliberately high diagnostic value requested for carry-slip testing; not a
# calibrated material coefficient. The rigid hand's shape materials are intact.
SOFT_CONTACT_FRICTION = float(os.environ.get('G1_SOFT_CONTACT_FRICTION', '10.0'))
if not np.isfinite(SOFT_CONTACT_FRICTION) or not 0 < SOFT_CONTACT_FRICTION <= 100:
    raise ValueError('G1_SOFT_CONTACT_FRICTION must be finite and in (0, 100]')
SOFT_FRICTION_EPSILON = float(os.environ.get('G1_SOFT_FRICTION_EPSILON', '.003'))
if not np.isfinite(SOFT_FRICTION_EPSILON) or not 1.e-6 <= SOFT_FRICTION_EPSILON <= .01:
    raise ValueError('G1_SOFT_FRICTION_EPSILON must be finite and in [1e-6, .01] m/s')
SOFT_SUPPORT_FRICTION = 1.4


def configure_object_contact_pairs(view, grip_friction):
    """High object/hand friction without also pinning the object to the table.

    Newton mixes mu geometrically. Compensate only non-hand shapes in the
    particle destination's private ModelView so those pairs keep the previous
    object-side coefficient. Source/rigid materials and every motor are intact.
    """
    values = view.shape_material_mu.numpy().copy()
    for shape, body in enumerate(view.shape_body.numpy()):
        name = view.body_label[body].rsplit('/', 1)[-1] if body >= 0 else ''
        if not name.startswith(('left_hand_', 'right_hand_')):
            values[shape] *= SOFT_SUPPORT_FRICTION / grip_friction
    view.shape_material_mu = wp.array(values, dtype=float, device=view.device)

@wp.kernel
def add_particle_load(load: wp.array[wp.vec3], force: wp.array[wp.vec3]):
    i = wp.tid()
    force[i] += load[i]


class SoftPropSolver:
    def __init__(self, model, props, rigid_kwargs, *, iterations=10, coupling_iterations=4,
                 source_paper_linear_iterations=None, contact_stiffness_n_per_m=None):
        assert_all_soft(model, props)
        self.forward_contacts = not rigid_kwargs.get('use_mujoco_contacts', True)
        if os.environ.get('G1_PERIODIC_BENDING', '1') == '1':
            from .periodic_bending import install_periodic_bending
            install_periodic_bending()
        self.model, self.props = model, props
        single_prop = len(props) == 1
        authored = [p for p in props if p.paper_material is not None]
        if authored and not single_prop:
            raise ValueError('The source-law intact cup currently requires single-prop mode; select --only-prop intact-cup. No rigid or equivalent-material fallback was applied.')
        source_prop = authored[0] if authored else None
        source_sim = source_prop.paper_material['simulation'] if source_prop else None
        soft_class = ComovingTranslationVBD
        if source_prop is not None:
            from .source_paper import SourcePaperVBD
            soft_class = lambda view, **kwargs: SourcePaperVBD(view, source_prop,
                linear_iterations=source_paper_linear_iterations, **kwargs)
        self.external_particle_load = wp.zeros(model.particle_count, dtype=wp.vec3, device=model.device)
        # Local paper contact compliance, separate from membrane/bending
        # stiffness. The former 100 kN/m contact amplifies lagged finger-proxy
        # impulses at desktop timesteps. Use the tested contact compliance for
        # isolated props; constitutive stiffness and sealed gas stay distinct.
        model.soft_contact_ke = 1.e4 if single_prop else 1.e5
        model.soft_contact_kd = 1.
        # Object-side friction only; robot shape materials and motors retain
        # their original parameters. Finite Coulomb contact is not adhesion.
        model.soft_contact_mu = SOFT_CONTACT_FRICTION
        if source_prop is not None:
            model.soft_contact_ke = source_sim['contact_stiffness']
            model.soft_contact_kd = source_sim['contact_damping']
            model.soft_contact_mu = source_prop.paper_material['paper']['paper_friction']
        if contact_stiffness_n_per_m is not None:
            if not np.isfinite(contact_stiffness_n_per_m) or contact_stiffness_n_per_m <= 0:
                raise ValueError('Soft contact stiffness must be finite and positive')
            model.soft_contact_ke = float(contact_stiffness_n_per_m)
        bodies = list(range(model.body_count))
        self.coupled = SolverCoupledProxy(model=model, entries=[
            SolverCoupledProxy.Entry(name='rigid',
                solver=lambda view: newton.solvers.SolverMuJoCo(view, **rigid_kwargs),
                bodies=bodies, joints=list(range(model.joint_count)),
                shapes=list(range(model.shape_count))),
            SolverCoupledProxy.Entry(name='soft', solver=lambda view: soft_class(view,
                source_owned_rigid_contacts=True,
                friction_epsilon=SOFT_FRICTION_EPSILON,
                iterations=iterations, particle_enable_self_contact=True,
                rigid_body_contact_buffer_size=256,
                particle_enable_tile_solve=True,
                contact_capacity_ranges=[(p.start, p.stop,
                    256 if p.key == 'iros_beverage_bottle_002' else 128,
                    512 if p.key == 'iros_beverage_bottle_002' else
                    (source_sim['self_contact_capacity'] if source_sim else 64)) for p in props],
                particle_self_contact_radius=.000015, particle_self_contact_margin=.00006,
                particle_rest_shape_contact_exclusion_radius=.0003,
                # A reduced single shell cannot justify the dense-paper
                # per-body allocation. Overflow is still checked explicitly.
                rigid_body_particle_contact_buffer_size=512 if model.particle_count < 1000 else 8192),
                bodies=[], particles=list(range(model.particle_count)))],
            coupling=SolverCoupledProxy.Config(proxies=[SolverCoupledProxy.Proxy(
                source='rigid', destination='soft', bodies=bodies, mass_scale=1., mode='lagged',
                proxy_relaxation=.5, collision_pipeline=lambda view: newton.CollisionPipeline(view,
                    # MuJoCo owns every rigid/rigid pair. Keep all rigid/soft
                    # candidates, but do not generate rigid contacts only to
                    # discard them in the particle-only destination.
                    broad_phase='explicit',
                    shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=view.device),
                    soft_contact_margin=source_sim['contact_margin'] if source_sim else .002,
                    soft_contact_max=source_sim['soft_contact_max'] if source_sim else max(8192, min(262144, model.particle_count * 32)),
                    enable_rigid_soft_full_surface_contact=True),
                collide_interval=1)], iterations=coupling_iterations))
        self.rigid = self.coupled.solver('rigid')
        self.soft = self.coupled.solver('soft')
        self.plasticity = None
        if source_prop is not None:
            from .source_paper import SourcePlasticity
            self.plasticity = SourcePlasticity(self.soft.model, source_prop)
        elif os.environ.get('G1_PAPER_PLASTICITY', '0') == '1':
            from .shell_plasticity import PaperPlasticity
            self.plasticity = PaperPlasticity(self.soft.model, props)
        # Compile on-demand readback before the controller's DDS watchdog starts.
        from . import soft_contact_diagnostics
        wp.load_module(module=soft_contact_diagnostics, device=model.device)
        if source_prop is None:
            configure_object_contact_pairs(self.soft.model, SOFT_CONTACT_FRICTION)
        # SONIC and editor adapters use native rigid indices. Delegate only
        # after proving that the complete rigid partition retained their order.
        entry = self.coupled._entries['rigid']
        for mapping, count in ((entry.body_local_to_global, model.body_count),
                               (entry.joint_coord_local_to_global, model.joint_coord_count),
                               (entry.joint_dof_local_to_global, model.joint_dof_count)):
            if not np.array_equal(mapping.numpy(), np.arange(count)):
                raise RuntimeError('Rigid partition changed native SONIC/editor coordinate order')
        self.pressures = []
        from .sealed_shell import SealedShellPressure
        for prop in props:
            if prop.sealed:
                self.pressures.append(SealedShellPressure(prop.vertices, prop.faces, model.device,
                    particle_indices=np.arange(prop.start, prop.stop)))
        # Reuse the actual coupling contact pipeline. A second Cartesian
        # triangle/rigid candidate table needlessly doubles hundreds of MB.
        config = self.coupled._proxy_collision_configs[('rigid', 'soft')]
        self.pipeline = config.pipeline
        self.contacts = self.coupled.get_proxy_contacts('rigid', 'soft')
        soft_entry = self.coupled._entries['soft']
        for mapping, count in ((soft_entry.body_local_to_global, model.body_count),
                               (soft_entry.particle_local_to_global, model.particle_count)):
            if not np.array_equal(mapping.numpy(), np.arange(count)):
                raise RuntimeError('Soft snapshot/contact indices require explicit remapping')
        if list(self.coupled.view('soft').shape_label) != list(model.shape_label):
            raise RuntimeError('Soft contact shape indices require explicit remapping')

    def __getattr__(self, name):
        # Compatibility is restricted to the proven identity-mapped rigid
        # partition, never an arbitrary compact ModelView.
        rigid = self.__dict__.get('rigid')
        if rigid is None:
            raise AttributeError(name)
        return getattr(rigid, name)

    def step(self, state_in, state_out, control, contacts, dt):
        self.last_dt = dt
        wp.launch(add_particle_load, self.model.particle_count,
                  inputs=[self.external_particle_load, state_in.particle_f], device=self.model.device)
        for pressure in self.pressures:
            pressure.apply(state_in)
        # Newton contacts: the rigid MuJoCo partition needs the collision pipeline's contacts.
        self.coupled.step(state_in, state_out, control, contacts if self.forward_contacts else None, dt)
        if self.plasticity is not None:
            self.plasticity.step(state_out, dt)

    def material_state_arrays(self):
        if self.plasticity is None:
            return {}
        arrays = {'paper_rest_angles': self.plasticity.rest}
        if hasattr(self.plasticity, 'alpha'):
            arrays.update(paper_hardening=self.plasticity.alpha,
                          paper_plastic_increment=self.plasticity.increment)
        return arrays

    def reset_materials(self, world_mask=None):
        if self.plasticity is not None:
            self.plasticity.reset(world_mask)

    def reset(self, state, **kwargs):
        # Isaac Lab calls this twice per normal step with an empty device mask.
        # Pinned coupled reset still launches reconciliation/cache rebuilds for
        # that no-op. Read the small mask only outside capture; captured calls
        # must retain device-side masking so replay can observe later resets.
        mask = kwargs.get('world_mask')
        if mask is not None and not wp.get_device(self.model.device).is_capturing and not mask.numpy().any():
            return
        self.coupled.reset(state, **kwargs)
        flags = kwargs.get('flags')
        if flags is None or flags & newton.StateFlags.PARTICLE_Q:
            self.reset_materials(mask)
        self.soft.self_contact_overflow.zero_()

    def notify_model_changed(self, flags):
        self.coupled.notify_model_changed(flags)

    def check_soft_state(self, state):
        if not np.isfinite(state.particle_q.numpy()).all() or not np.isfinite(state.particle_qd.numpy()).all():
            raise ValueError('Nonfinite flexible prop state; reset is required')
        for pressure in self.pressures:
            pressure.check()
        if self.soft.body_particle_contact_overflow_max.numpy().any():
            raise ValueError('Flexible contact buffer overflow; state was not accepted')
        if self.soft.body_body_contact_overflow_max.numpy().any():
            raise ValueError('Flexible contact buffer overflow in rigid proxy; state was not accepted')
        if self.soft.self_contact_overflow.numpy().any():
            detector = self.soft.trimesh_collision_detector
            counts = detector.vertex_colliding_triangles_count.numpy()
            edges = detector.edge_colliding_edges_count.numpy()
            endpoints = self.soft.model.edge_indices.numpy()[:,2]
            diagnostics = {p.key: dict(vertex_count_max=int(counts[p.start:p.stop].max()),
                edge_count_max=int(edges[(endpoints >= p.start) & (endpoints < p.stop)].max()))
                for p in self.props}
            print(f'Flexible self-contact overflow diagnostics: {diagnostics}', flush=True)
            raise ValueError('Flexible self-contact buffer overflow; state was not accepted')

    def surface_contacts(self, *, refresh=False):
        """Current world-space barycentric gaps, including face-interior contact."""
        from scipy.spatial.transform import Rotation
        state = self.current_state()
        if refresh:
            self.pipeline.collide(state, self.contacts)
        c, m = self.contacts, self.model
        count = int(c.soft_contact_count.numpy()[0])
        if count > c.soft_contact_max:
            raise ValueError('Soft-body contact count exceeds the safe capacity. Move objects embedded in the cabinet or overlapping each other apart before continuing the simulation; nothing was switched to rigid.')
        ids = c.soft_contact_indices.numpy()[:count]
        weights = c.soft_contact_barycentric.numpy()[:count]
        q = state.particle_q.numpy()
        point = (q[np.maximum(ids, 0)] * weights[:, :, None] * (ids >= 0)[:, :, None]).sum(axis=1)
        shapes = c.soft_contact_shape.numpy()[:count]
        bodies = m.shape_body.numpy()[shapes]
        surface = c.soft_contact_body_pos.numpy()[:count].copy()
        moving = bodies >= 0
        poses = state.body_q.numpy()
        if moving.any():
            surface[moving] = (Rotation.from_quat(poses[bodies[moving], 3:]).apply(surface[moving])
                               + poses[bodies[moving], :3])
        normal = c.soft_contact_normal.numpy()[:count]
        radii = m.particle_radius.numpy()[np.maximum(ids, 0)]
        radius = np.where(ids >= 0, radii, 0.).max(axis=1)
        gaps = ((point-surface) * normal).sum(axis=1) - radius - m.shape_margin.numpy()[shapes]
        return ids, shapes, bodies, gaps

    def placement_error(self):
        from .release_guard import contact_label
        ids, shapes, bodies, gaps = self.surface_contacts(refresh=True)
        if not np.isfinite(gaps).all():
            return 'Cannot drop: the soft-body positions contain invalid values; reset the simulation.'
        bad = np.flatnonzero(gaps < -.02)
        if not len(bad):
            return None
        i = bad[np.argmin(gaps[bad])]
        particle = ids[i][ids[i] >= 0][0]
        prop = next(p for p in self.props if p.start <= particle < p.stop)
        return (f'Cannot drop: {contact_label(prop.key)} overlaps '
                f'{contact_label(self.model.shape_label[shapes[i]])} by {-gaps[i]*100:.1f} cm. '
                'Move it apart in object adjustment, then press 9; the window keeps running.')

    def hand_contact_pairs(self):
        ids, shapes, bodies, gaps = self.surface_contacts()
        pairs = []
        for i in np.flatnonzero(gaps < 0.):
            b = int(bodies[i])
            if b < 0:
                continue
            name = self.model.body_label[b]
            if '/g1/' not in name or '_hand_' not in name:
                continue
            particle = ids[i][ids[i] >= 0][0]
            prop = next(p for p in self.props if p.start <= particle < p.stop)
            # A geometric closing-contact flag is sufficient for the existing
            # positive motor-preload latch; do not label this a force readback.
            pairs.append(dict(bodies=[name, prop.path], normal_force_n=None,
                              penetrating_contact=True, gap_m=float(gaps[i]),
                              soft_contact_index=int(i),
                              geoms=[self.model.shape_label[shapes[i]], prop.path + '/soft_surface']))
        return pairs
