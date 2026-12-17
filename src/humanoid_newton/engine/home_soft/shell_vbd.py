"""Common-translation coarse block for a free collection of VBD surfaces.

Fine vertex blocks converge slowly on whole-object motion in stiff membranes.
A uniform translation leaves elastic and internal self-contact energies
unchanged. Its exact 3x3 Newton system contains only inertia and external
rigid contact terms. This supplements, rather than replaces, deformable DOFs.
Not a positional attachment or prescribed momentum correction. All surfaces
share one solver and one translation reference; their relative geometry,
including cross-object self-contact, is unchanged by the coarse update.
Individual object motion still uses independent fine vertex DOFs. This is
not a per-object predictor and is not valid with pinned particles.
The variational objective follows Wang et al., Vertex Block Descent (2024),
https://arxiv.org/abs/2403.06321 . Contact evaluation reuses pinned Newton 1.5.1
private functions; no installed dependency is modified.
"""
import newton
import numpy as np
import warp as wp
from newton._src.solvers.vbd.particle_vbd_kernels import _eval_soft_ef_contact
from newton._src.solvers.coupled.interface import CouplingInterface
from newton._src.solvers.vbd.tri_mesh_collision import TriMeshCollisionInfo


@wp.kernel
def contact_consumer_lengths(count: wp.array[int], capacity: wp.array[int],
                             active: wp.array[int], overflow: wp.array[int]):
    i = wp.tid()
    active[i] = wp.min(count[i], capacity[i])
    wp.atomic_max(overflow, 0, wp.max(0, count[i] - capacity[i]))


@wp.kernel
def predict_mass_translation(vel:wp.array[wp.vec3],mass:wp.array[float],external:wp.array[wp.vec3],
                            gravity:wp.array[wp.vec3],world:wp.array[int],dt:float,total_mass:float,
                            delta:wp.array[wp.vec3]):
    i=wp.tid()
    wp.atomic_add(delta,0,(mass[i]*dt*vel[i]+dt*dt*(mass[i]*gravity[world[i]]+external[i]))/total_mass)


@wp.kernel
def move_to_predicted_reference(q:wp.array[wp.vec3],vel:wp.array[wp.vec3],delta:wp.array[wp.vec3],dt:float):
    i=wp.tid()
    q[i]+=delta[0]
    vel[i]-=delta[0]/dt


@wp.kernel
def restore_physical_history(previous:wp.array[wp.vec3],vel:wp.array[wp.vec3],delta:wp.array[wp.vec3],dt:float):
    i=wp.tid()
    previous[i]-=delta[0]
    vel[i]+=delta[0]/dt


@wp.kernel
def translation_inertia(q:wp.array[wp.vec3],target:wp.array[wp.vec3],mass:wp.array[float],
                        dt:float,force:wp.array[wp.vec3],hessian:wp.array[wp.mat33]):
    i=wp.tid()
    k=mass[i]/(dt*dt)
    wp.atomic_add(force,0,k*(target[i]-q[i]))
    wp.atomic_add(hessian,0,k*wp.identity(3,float))


@wp.kernel
def translation_inertial_terms(q: wp.array[wp.vec3], target: wp.array[wp.vec3],
                               mass: wp.array[float], dt: float, terms: wp.array[wp.vec4]):
    i = wp.tid()
    k = mass[i] / (dt * dt)
    f = k * (target[i] - q[i])
    terms[i] = wp.vec4(f[0], f[1], f[2], k)


@wp.kernel
def unpack_translation_inertia(total: wp.array[wp.vec4], force: wp.array[wp.vec3],
                               hessian: wp.array[wp.mat33]):
    value = total[0]
    force[0] = wp.vec3(value[0], value[1], value[2])
    hessian[0] = value[3] * wp.identity(3, float)


@wp.kernel
def translation_contacts(dt:float,q:wp.array[wp.vec3],previous:wp.array[wp.vec3],
    radius:wp.array[float],count:wp.array[int],corners:wp.array[wp.vec3i],bary:wp.array[wp.vec3],
    ke:wp.array[float],kd:wp.array[float],mu:wp.array[float],epsilon:float,
    shape_body:wp.array[int],body_q:wp.array[wp.transform],body_previous:wp.array[wp.transform],
    body_qd:wp.array[wp.spatial_vector],body_com:wp.array[wp.vec3],shape:wp.array[int],
    body_pos:wp.array[wp.vec3],body_vel:wp.array[wp.vec3],normal:wp.array[wp.vec3],
    margin:wp.array[float],force:wp.array[wp.vec3],hessian:wp.array[wp.mat33]):
    i=wp.tid()
    if i>=count[0]:
        return
    # The unified evaluator also accepts particle records (p,-1,-1), with
    # barycentric (1,0,0). For the global block all corners translate together,
    # so d(contact point)/d(translation) is I, not diagonal barycentric squares.
    f,h,point=_eval_soft_ef_contact(i,corners[i],bary[i],q,previous,radius,
        ke[i],kd[i],mu[i],epsilon,shape_body,body_q,body_previous,body_qd,body_com,
        shape,body_pos,body_vel,normal,margin,dt)
    wp.atomic_add(force,0,f)
    wp.atomic_add(hessian,0,h)


@wp.kernel
def solve_translation(force:wp.array[wp.vec3],hessian:wp.array[wp.mat33],delta:wp.array[wp.vec3]):
    delta[0]=wp.inverse(hessian[0])*force[0]


@wp.kernel
def apply_translation(q:wp.array[wp.vec3],collision_reference:wp.array[wp.vec3],delta:wp.array[wp.vec3]):
    i=wp.tid()
    q[i]+=delta[0]
    # All self-contact primitives receive the same translation, so their relative
    # geometry and existing displacement from this reference remain unchanged.
    collision_reference[i]+=delta[0]


class TranslationBlockVBD(newton.solvers.SolverVBD):
    """Free particle collection; soft/soft contacts stay within this solver."""
    def __init__(self,model,**kwargs):
        if model.particle_count==0 or np.any(model.particle_mass.numpy()<=0):
            raise ValueError('Translation block requires free surfaces without pinned particles')
        super().__init__(model,**kwargs)
        self.translation_force=wp.zeros(1,dtype=wp.vec3,device=model.device)
        self.translation_hessian=wp.zeros(1,dtype=wp.mat33,device=model.device)
        self.translation_delta=wp.zeros(1,dtype=wp.vec3,device=model.device)
        self.translation_terms = wp.zeros(model.particle_count, dtype=wp.vec4, device=model.device)
        from .shell_reduction import Vec4Reduction
        self.translation_reduce = Vec4Reduction(model.particle_count, model.device)
        self.translation_sum = self.translation_reduce.output

    def _solve_particle_iteration(self,state_in,state_out,contacts,dt,iter_num):
        # Start fine iterations with coherent whole-object motion. Moving fine
        # vertices one by one from the previous frame can introduce strain even
        # during uniform free flight in a stiff, poorly conditioned membrane.
        if iter_num==0:
            self._solve_translation_block(state_in,state_out,contacts,dt)
        super()._solve_particle_iteration(state_in,state_out,contacts,dt,iter_num)
        self._solve_translation_block(state_in,state_out,contacts,dt)

    def _solve_translation_block(self,state_in,state_out,contacts,dt):
        m=self.model
        # Hierarchical device reduction replaces contended atomics from every
        # vertex into one address. Same 3x3 inertial system, no DOFs removed.
        wp.launch(translation_inertial_terms, m.particle_count,
                  inputs=[state_in.particle_q, self.inertia, m.particle_mass, dt, self.translation_terms],
                  device=self.device)
        self.translation_reduce(self.translation_terms)
        wp.launch(unpack_translation_inertia, 1,
                  inputs=[self.translation_sum, self.translation_force, self.translation_hessian], device=self.device)
        if contacts is not None and m.shape_count:
            body_q=state_out.body_q if self.integrate_with_external_rigid_solver else state_in.body_q
            body_prev=state_in.body_q if self.integrate_with_external_rigid_solver else getattr(self,'body_q_prev',None)
            wp.launch(translation_contacts,contacts.soft_contact_max,inputs=[
                dt,state_in.particle_q,self.particle_q_prev,m.particle_radius,contacts.soft_contact_count,
                contacts.soft_contact_indices,contacts.soft_contact_barycentric,self.body_particle_contact_penalty_k,
                self.body_particle_contact_material_kd,self.body_particle_contact_material_mu,self.friction_epsilon,
                m.shape_body,body_q,body_prev,state_in.body_qd,m.body_com,contacts.soft_contact_shape,
                contacts.soft_contact_body_pos,contacts.soft_contact_body_vel,contacts.soft_contact_normal,m.shape_margin,
                self.translation_force,self.translation_hessian],device=self.device)
        wp.launch(solve_translation,1,inputs=[self.translation_force,self.translation_hessian,self.translation_delta],
                  device=self.device)
        wp.launch(apply_translation,m.particle_count,inputs=[state_in.particle_q,self.pos_prev_collision_detection,
                  self.translation_delta],device=self.device)
        # VBD derives velocities from state_out in its finalization phase. The
        # base iteration copied its pre-coarse result there; replace that copy
        # or the final translation is lost from the outgoing state/velocity.
        wp.copy(state_out.particle_q,state_in.particle_q)


class MomentumCoupledTranslationVBD(TranslationBlockVBD):
    """Use the generic filtered proxy contract, not VBD's extra rigid contacts.

Source-owned rigid/rigid contacts must be filtered out in the destination before
inferring contact-only feedback from proxy momentum. Overriding harvest alone
would double-count those interactions. This variant is also experimental.
"""
    def coupling_prepare_proxy_contacts(self,state,contacts,*,contacts_freshly_detected=False):
        filtered=CouplingInterface.coupling_prepare_proxy_contacts(self,state,contacts,
            contacts_freshly_detected=contacts_freshly_detected)
        self.set_rigid_history_update(bool(contacts_freshly_detected))
        return filtered

    def coupling_harvest_proxy_wrenches(self,body_local_to_proxy_global,out_body_f,**kwargs):
        out_body_f.zero_()
        CouplingInterface.coupling_harvest_proxy_wrenches(self,body_local_to_proxy_global,out_body_f,**kwargs)


class ComovingTranslationVBD(TranslationBlockVBD):
    """Remove one shared translation from all self-collision bounds.

The pinned initializer truncates each absolute vertex displacement using its
local self-contact distance. That can distort a freely translating thin shell.
Detect self-contacts in its predicted translating frame, then restore physical
history for velocities and rigid contact. No internal relative motion is skipped.
Relative inter-object motion remains subject to the original collision bounds.
Pinned attachments are invalid.
"""
    def coupling_prepare_proxy_contacts(self, state, contacts, *, contacts_freshly_detected=False):
        # Robot joints and rigid/rigid contacts belong to MuJoCo. Its proxy
        # links have no articulation constraints here: solving those contacts
        # again can displace individual fingers and overflow destination lists.
        # Retain native VBD full-surface force harvest, including soft feedback.
        if self.source_owned_rigid_contacts and contacts is not None:
            # This destination owns particles only. Do not use the generic
            # -2 tombstones: pinned VBD material initialization indexes shapes
            # before testing those tombstones. An empty rigid list is valid.
            contacts.rigid_contact_count.zero_()
        return super().coupling_prepare_proxy_contacts(
            state, contacts, contacts_freshly_detected=contacts_freshly_detected)

    def __init__(self,model,contact_capacity_ranges=None,source_owned_rigid_contacts=False,**kwargs):
        self.contact_capacity_ranges = contact_capacity_ranges
        self.source_owned_rigid_contacts = source_owned_rigid_contacts
        if source_owned_rigid_contacts:
            flags = model.body_flags.numpy()
            dynamic = model.body_inv_mass.numpy() > 0
            if np.any(dynamic & ((flags & int(newton.BodyFlags.PROXY)) == 0)):
                raise ValueError('Rigid-contact suppression requires source-owned dynamic bodies only')
        sparse_filters = (kwargs.get('particle_enable_self_contact', False)
            and kwargs.get('particle_topological_contact_filter_threshold', 2) == 2
            and kwargs.get('particle_external_vertex_contact_filtering_map') is None
            and kwargs.get('particle_external_edge_contact_filtering_map') is None)
        if sparse_filters:
            kwargs['particle_topological_contact_filter_threshold'] = 1
        super().__init__(model,**kwargs)
        if sparse_filters:
            from .shell_topology import two_ring_filters
            filters = two_ring_filters(model.particle_count, model.tri_indices.numpy(), model.edge_indices.numpy())
            detector = self.trimesh_collision_detector
            for prefix, (values, offsets) in zip(('vertex_triangle', 'edge'), filters):
                setattr(detector, prefix + '_filtering_list', wp.array(values, dtype=int, device=model.device))
                setattr(detector, prefix + '_filtering_list_offsets', wp.array(offsets, dtype=int, device=model.device))
        if source_owned_rigid_contacts and model.joint_count == 0:
            # With source-owned rigid contacts and no destination joints, each
            # proxy body sees only inertia and contacts against fixed particles
            # during the rigid sweep. There are no body/body dependencies, so
            # inherited articulation colors can share one parallel group.
            # Assign a new list on this ModelView, never edit the source groups.
            model.body_color_groups = [wp.array(np.arange(model.body_count, dtype=np.int32),
                dtype=int, device=model.device)]
        self.self_contact_overflow = wp.zeros(1, dtype=int, device=model.device)
        self.contact_consumer_buffers = []
        if self.particle_enable_self_contact:
            if contact_capacity_ranges:
                # Allocate per-surface CSR capacities before any graph capture.
                # Dense bottle details need more neighbors than coarse carton
                # panels. Uniform worst-case capacity wastes hundreds of MB.
                detector = self.trimesh_collision_detector
                endpoints = model.edge_indices.numpy()[:,2]
                for prefix, indices, base in (
                    ('vertex_colliding_triangles', np.arange(model.particle_count),
                     detector.vertex_collision_buffer_pre_alloc),
                    ('edge_colliding_edges', endpoints, detector.edge_collision_buffer_pre_alloc)):
                    capacity = np.full(len(indices), base, dtype=np.int32)
                    for start, stop, vertex_capacity, edge_capacity in contact_capacity_ranges:
                        capacity[(indices >= start) & (indices < stop)] = (
                            vertex_capacity if prefix.startswith('vertex') else edge_capacity)
                    offsets = np.r_[0, np.cumsum(capacity, dtype=np.int64)]
                    if offsets[-1] > np.iinfo(np.int32).max // 2:
                        raise ValueError('Self-contact capacity exceeds the pinned int32 index ABI')
                    setattr(detector, prefix + '_buffer_sizes', wp.array(capacity, dtype=int, device=model.device))
                    setattr(detector, prefix + '_offsets', wp.array(offsets.astype(np.int32), dtype=int, device=model.device))
                    setattr(detector, prefix, wp.full(int(2*offsets[-1]), -1, dtype=int, device=model.device))
                detector.collision_info = detector.get_collision_data()
            # Detection retains fixed capacities. Consumers visit only the
            # filled prefix, not millions of sentinel (-1) entries per color.
            # get_collision_data returns a fresh struct; never mutate its
            # allocation capacities or offsets. Buffers are capture-stable.
            info = self.trimesh_collision_detector.get_collision_data()
            for prefix in ('vertex_colliding_triangles', 'edge_colliding_edges'):
                capacity = getattr(info, prefix + '_buffer_sizes')
                count = getattr(info, prefix + '_count')
                active = wp.zeros_like(capacity)
                self.contact_consumer_buffers.append((count, capacity, active))
                setattr(info, prefix + '_buffer_sizes', active)
            self.trimesh_collision_info = wp.array([info], dtype=TriMeshCollisionInfo, device=model.device)
        self.predicted_translation=wp.zeros(1,dtype=wp.vec3,device=model.device)
        self.shell_mass=float(model.particle_mass.numpy().sum())

    def _collision_detection_penetration_free(self, current_state):
        super()._collision_detection_penetration_free(current_state)
        for count, capacity, active in self.contact_consumer_buffers:
            wp.launch(contact_consumer_lengths, count.size,
                      inputs=[count, capacity, active, self.self_contact_overflow], device=self.device)

    def rebuild_bvh(self, state):
        """Refresh reset bounds without replacing captured traversal topology.

        The coupled reset hook invokes this even for an empty reset mask.
        A refit is sufficient for correctness after a pose edit and keeps the
        captured hierarchy/refit launch layout unchanged. An optional quality
        rebuild would need explicit capture invalidation and revalidation.
        """
        if self.particle_enable_self_contact:
            self.trimesh_collision_detector.refit(state.particle_q)

    def _initialize_particles(self,state_in,state_out,dt):
        m=self.model
        self.predicted_translation.zero_()
        wp.launch(predict_mass_translation,m.particle_count,inputs=[state_in.particle_qd,m.particle_mass,
            state_in.particle_f,m.gravity,m.particle_world,dt,self.shell_mass,self.predicted_translation],device=self.device)
        wp.launch(move_to_predicted_reference,m.particle_count,inputs=[state_in.particle_q,state_in.particle_qd,
            self.predicted_translation,dt],device=self.device)
        super()._initialize_particles(state_in,state_out,dt)
        wp.launch(restore_physical_history,m.particle_count,inputs=[self.particle_q_prev,state_in.particle_qd,
            self.predicted_translation,dt],device=self.device)
