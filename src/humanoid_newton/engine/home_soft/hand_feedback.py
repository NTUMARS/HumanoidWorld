"""INSPIRE finger stall against a one-way soft body (VBD particles moved by the rigid bodies' poses).

With one-way coupling the soft body does not push back on the robot, so a closing finger would close as on air
through it and squeeze it out of the hand. After each soft step the contact forces VBD
applied between the particles and the hand links (penalty and friction, Newton's own coupling harvest) are summed per
hand body as a wrench; along each finger's coupled flexion coordinate that wrench gives the soft body's torque on the
finger, applied (control.joint_f) as an inelastic contact: at most the torque that stops the finger within the step and
never pushing it open. That is how the RH56DFX behaves: a finger closes while its motor out-pulls the material, stalls
where the material resists as much as the motor gives, and its lead screw self-locks against being pushed back. The
wrench itself is not applied to the bodies (the soft body's weight and drag on the palm are left out: 0.24-0.25 kg).

Used for one-way soft volumes (SoftVolumeSolver coupling 'one_way', e.g. task b4's cushion).

``ClampFeedback`` is the stall for thin cloth: of the cloth's contact forces on a hand only the
part the other links of that hand press back through the cloth reaches the fingers (class docstring).
"""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

ROBOT_PREFIX = '/g1/'


def _is_robot(label: str) -> bool:
    """Robot labels start with 'g1/' (MJCF import) or contain '/g1/' (USD paths)."""
    return label.startswith('g1/') or ROBOT_PREFIX in label + '/'


class HandFeedback:
    ACTUATED = ('thumb_yaw', 'thumb_pitch', 'index', 'middle', 'ring', 'pinky')

    def __init__(self, model, soft):
        import mujoco
        from humanoid_newton.runtime.project_catalog import asset_file
        self.model, self.soft = model, soft
        labels = list(model.body_label)
        n = model.body_count
        self.hand = np.array([i for i, label in enumerate(labels) if _is_robot(label) and '_hand_' in label])
        index = np.full(n, -1, np.int64)
        index[self.hand] = self.hand  # body -> its slot in the wrench array (hand bodies), -1: no feedback
        self.slot = wp.array(index.astype(np.int32), dtype=int, device=model.device)
        self.wrench = wp.zeros(n, dtype=wp.spatial_vector, device=model.device)
        # finger chains: per actuated joint, its coupled joints (MJCF joint equalities q_k = ratio * q_actuated)
        mj = mujoco.MjModel.from_xml_path(str(asset_file('robot:g1', 'inspire_controller_mjcf')))
        ratio = {}
        for e in range(mj.neq):
            if mj.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and mj.eq_obj2id[e] >= 0:
                ratio[mj.joint(mj.eq_obj1id[e]).name] = (mj.joint(mj.eq_obj2id[e]).name, float(mj.eq_data[e][1]))
        joint_label = list(model.joint_label)
        find = lambda name: [j for j, label in enumerate(joint_label) if _is_robot(label) and label.endswith('/'+name)]
        qd_start, armature = model.joint_qd_start.numpy(), model.joint_armature.numpy()
        child, parent = model.joint_child.numpy(), model.joint_parent.numpy()
        up = {int(c): int(p) for c, p in zip(child, parent)}

        def below(body):  # the body and every hand body under it
            out = []
            for b in self.hand:
                k = int(b)
                while k >= 0 and k != body:
                    k = up.get(k, -1)
                if k == body:
                    out.append(int(b))
            return out

        x_c, axis = model.joint_X_c.numpy(), model.joint_axis.numpy()
        self.chains = []  # (actuated joint name, [(dof, ratio, armature, child body, X_c, axis, bodies below)])
        for side in ('left', 'right'):
            for stem in self.ACTUATED:
                name = f'{side}_hand_{stem}_joint'
                members = [(name, 1.)]+[(k, r) for k, (a, r) in ratio.items() if a == name]
                chain = []
                for joint_name, r in members:
                    found = find(joint_name)
                    if len(found) != 1:
                        raise RuntimeError(f'hand feedback: joint {joint_name} found {len(found)} times; labels like '
                                           f'{[l for l in joint_label if "right_hand" in l][:3]}')
                    (j,) = found
                    dof = int(qd_start[j])
                    chain.append((dof, r, float(armature[dof]), int(child[j]), x_c[j].astype(float),
                                  axis[dof].astype(float), below(int(child[j]))))
                self.chains.append((name, chain))
        self.hand_dofs = np.array(sorted(dof for _, chain in self.chains for dof, *_ in chain))
        self.last = {}  # actuated joint -> (soft torque, applied torque) of the latest finger_torques (diagnostics)
        self.peak = (0., -1)  # largest soft-body force on one hand body (N) and that body
        self._written = False

    def harvest(self, state_in, state_out, contacts, dt):
        """Soft contact wrench per hand body from the soft step just taken (state_in -> state_out)."""
        from newton._src.solvers.vbd.vbd_coupling_kernels import (
            _harvest_vbd_body_particle_contact_forces_on_proxy_bodies_kernel as harvest)
        soft, model = self.soft, self.model
        self.wrench.zero_()
        wp.launch(harvest, dim=contacts.soft_contact_max, device=model.device, inputs=[
            float(dt), self.slot, state_out.particle_q, soft.particle_q_prev, model.particle_radius,
            state_out.body_q, state_in.body_q, state_out.body_qd, model.body_com, float(soft.friction_epsilon),
            soft.body_particle_contact_penalty_k, soft.body_particle_contact_material_kd,
            soft.body_particle_contact_material_mu, contacts.soft_contact_count, contacts.soft_contact_indices,
            contacts.soft_contact_barycentric, contacts.soft_contact_shape, contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel, contacts.soft_contact_normal, model.shape_margin, model.shape_body,
            self.wrench])

    def finger_torques(self, state, torques, dt):
        """joint_f per hand dof: the soft body's torque on each finger's coupled flexion coordinate as the inelastic,
        self-locking contact of the module docstring, shared over the coordinate's dofs so the joint coupling carries
        none of it. `torques`: the motor torque per actuated joint name. Returns (dofs, values)."""
        w = self.wrench.numpy().astype(float)
        out = np.zeros(len(self.hand_dofs))
        self.last = {}
        force = np.linalg.norm(w[self.hand, :3], axis=1)
        self.peak = (float(force.max()), int(self.hand[force.argmax()])) if len(force) else (0., -1)
        if not np.any(w[self.hand]):
            return self.hand_dofs, out
        body_q, qd = state.body_q.numpy().astype(float), state.joint_qd.numpy().astype(float)
        com = self.model.body_com.numpy().astype(float)
        rot = {int(b): Rotation.from_quat(body_q[b, 3:7]) for b in self.hand}
        centre = {b: r.apply(com[b])+body_q[b, :3] for b, r in rot.items()}
        position = {dof: k for k, dof in enumerate(self.hand_dofs)}
        for name, chain in self.chains:
            raw = []
            for dof, r, arm, body, x_c, axis, bodies in chain:
                frame = rot[body]*Rotation.from_quat(x_c[3:7])
                p, a = rot[body].apply(x_c[:3])+body_q[body, :3], frame.apply(axis)
                raw.append(sum(float(a@(w[b, 3:]+np.cross(centre[b]-p, w[b, :3]))) for b in bodies))
            ratios = np.array([r for _, r, *_ in chain])
            arms = np.array([arm for _, _, arm, *_ in chain])
            inertia = float(ratios**2@arms)
            soft_torque = float(ratios@raw)
            v_free = qd[chain[0][0]]+dt*torques.get(name, 0.)/inertia  # the finger's speed after the step, no contact
            applied = 0.
            if soft_torque*v_free < 0:  # the material resists the motion: at most stop it, never reverse it
                applied = np.sign(soft_torque)*min(abs(soft_torque), abs(v_free)*inertia/dt)
            self.last[name] = (soft_torque, applied)
            share = applied*ratios*arms/inertia
            for (dof, *_), value in zip(chain, share):
                out[position[dof]] = value
        return self.hand_dofs, out

    def apply(self, state, control, torques, dt):
        """finger_torques into control.joint_f (hand dofs only), before the step that follows."""
        dofs, values = self.finger_torques(state, torques, dt)
        if not values.any() and not self._written:
            return
        f = control.joint_f.numpy()
        f[dofs] = values
        control.joint_f.assign(f)
        self._written = bool(values.any())


@wp.func
def _record(i: int, shape: wp.array[int], indices: wp.array[wp.vec3i], bary: wp.array[wp.vec3],
            body_pos: wp.array[wp.vec3], normal: wp.array[wp.vec3], particle_q: wp.array[wp.vec3],
            particle_radius: wp.array[float], body_q: wp.array[wp.transform], shape_body: wp.array[int],
            shape_margin: wp.array[float]):
    """One soft contact record's penetration (Newton's: radius + margin - distance along the normal, m; negative:
    the gap left) and its point on the body (world)."""
    c, w = indices[i], bary[i]
    x = w[0]*particle_q[c[0]]
    radius = particle_radius[c[0]]
    if c[1] >= 0:
        x += w[1]*particle_q[c[1]]
        radius = wp.max(radius, particle_radius[c[1]])
    if c[2] >= 0:
        x += w[2]*particle_q[c[2]]
        radius = wp.max(radius, particle_radius[c[2]])
    s = shape[i]
    bx = wp.transform_point(body_q[shape_body[s]], body_pos[i])
    return radius + shape_margin[s] - wp.dot(normal[i], x - bx), bx


@wp.kernel(enable_backward=False)
def _press(count: wp.array[int], shape: wp.array[int], indices: wp.array[wp.vec3i], bary: wp.array[wp.vec3],
           body_pos: wp.array[wp.vec3], normal: wp.array[wp.vec3], penalty_k: wp.array[float],
           particle_q: wp.array[wp.vec3], particle_radius: wp.array[float], body_q: wp.array[wp.transform],
           shape_body: wp.array[int], shape_margin: wp.array[float], slot: wp.array[int], piece: wp.array[int],
           pieces: int, ahead: float, force: wp.array2d[wp.vec3]):
    """The normal force each hand link presses the cloth with (Newton's penalty law, k x penetration along the
    normal), summed into ``force[row, link]``. Rows: per cloth piece as it is (row = piece) and as it would be with
    every hand surface ``ahead`` closer (pieces + piece); per particle, a record's force shared by its barycentric
    weights, as it is (2 pieces + particle) and ``ahead`` closer (2 pieces + particle count + particle)."""
    i = wp.tid()
    if i >= count[0]:
        return
    link = slot[shape_body[shape[i]]]
    if link < 0:
        return
    depth, _bx = _record(i, shape, indices, bary, body_pos, normal, particle_q, particle_radius, body_q, shape_body,
                         shape_margin)
    if depth + ahead <= 0.:
        return
    c, w = indices[i], bary[i]
    g = piece[c[0]]
    particles = particle_q.shape[0]
    f_soon = normal[i]*(penalty_k[i]*(depth + ahead))
    wp.atomic_add(force, pieces + g, link, f_soon)
    for k in range(3):
        if c[k] >= 0:
            wp.atomic_add(force, 2*pieces + particles + c[k], link, w[k]*f_soon)
    if depth > 0.:
        f_now = normal[i]*(penalty_k[i]*depth)
        wp.atomic_add(force, g, link, f_now)
        for k in range(3):
            if c[k] >= 0:
                wp.atomic_add(force, 2*pieces + c[k], link, w[k]*f_now)


@wp.func
def _backed(force: wp.array2d[wp.vec3], row: int, link: int, n: wp.vec3, per_hand: int) -> float:
    """Share (0..1) of a press along ``n`` by ``link`` that the other links of the same hand press back through the
    cloth (``force[row]``: each link's summed force on it): their summed force against ``n`` over the summed force of
    all the hand's links along it."""
    base = (link//per_hand)*per_hand
    against = float(0.)
    along = float(0.)
    for h in range(per_hand):
        d = wp.dot(n, force[row, base + h])
        if d > 0.:
            along += d
        elif base + h != link:
            against -= d
    if along <= 0.:
        return 0.
    return wp.min(against/along, 1.)


@wp.kernel(enable_backward=False)
def _chain_sums(count: wp.array[int], shape: wp.array[int], indices: wp.array[wp.vec3i], bary: wp.array[wp.vec3],
                body_pos: wp.array[wp.vec3], normal: wp.array[wp.vec3], penalty_k: wp.array[float],
                particle_q: wp.array[wp.vec3], particle_radius: wp.array[float], body_q: wp.array[wp.transform],
                shape_body: wp.array[int], shape_margin: wp.array[float], slot: wp.array[int], piece: wp.array[int],
                pieces: int, ahead: float, force: wp.array2d[wp.vec3], per_hand: int, friction_mu: wp.array[float],
                member_chain: wp.array[int], member_ratio: wp.array[float], member_body: wp.array[int],
                member_x_c: wp.array[wp.transform], member_axis: wp.array[wp.vec3], below: wp.array2d[int],
                sums: wp.array2d[float], squeeze: wp.array2d[float]):
    """Per finger chain (an actuated joint with the joints coupled to it), from the records' normal forces and the
    share of each the hand's other links press back (the larger of the share through the whole cloth piece and the
    share through the record's own particles). Per radian of the chain's coordinate the record's point on its link
    moves by v: ``lever`` = n . v is the penetration it gains, ``slide`` = |v - n lever| its slide along the cloth.
    A record pressed back through its own particles (a sheet held between two links) also resists the slide with
    Coulomb friction (``friction_mu`` x its normal force: the finger slides on the sheet, or the sheet on the other
    link).
    sums[chain, 0] the squeezed cloth's torque against closing [N m]: normal forces and that friction;
    sums[chain, 1] the contact springs' stiffness of that torque [N m/rad] over every backed record that presses or
                   lies within ``ahead`` of pressing: its upper bound (the cloth between gives way);
    sums[chain, 2] the same over the records that press and are pressed back through their own particles (a sheet
                   between two links: nothing gives way);
    sums[chain, 3] the same over such records within ``ahead`` of pressing;
    sums[chain, 4] the largest 1 / (closing angle left before one of those presses) [1/rad], 0: none.
    squeeze[piece, hand]: the summed pressed-back normal force [N] (both faces)."""
    i = wp.tid()
    if i >= count[0]:
        return
    b = shape_body[shape[i]]
    link = slot[b]
    if link < 0:
        return
    depth, bx = _record(i, shape, indices, bary, body_pos, normal, particle_q, particle_radius, body_q, shape_body,
                        shape_margin)
    if depth + ahead <= 0.:
        return
    c, w = indices[i], bary[i]
    n = normal[i]
    g = piece[c[0]]
    particles = particle_q.shape[0]
    pressing = depth > 0.
    now = float(0.)
    sheet = float(0.)  # the share pressed back through the record's own particles, now or once ``ahead`` closer
    held = float(0.)   # ... now
    if pressing:
        for k in range(3):
            if c[k] >= 0:
                sheet += w[k]*_backed(force, 2*pieces + c[k], link, n, per_hand)
        held = sheet
        now = wp.max(sheet, _backed(force, g, link, n, per_hand))
        wp.atomic_add(squeeze, g, link//per_hand, now*penalty_k[i]*depth)
    soon = float(0.)
    for k in range(3):
        if c[k] >= 0:
            soon += w[k]*_backed(force, 2*pieces + particles + c[k], link, n, per_hand)
    sheet = wp.max(sheet, soon)
    then = wp.max(wp.max(now, sheet), _backed(force, pieces + g, link, n, per_hand))
    if then <= 0.:
        return
    for chain in range(sums.shape[0]):
        v = wp.vec3(0.)
        moves = int(0)
        for m in range(member_chain.shape[0]):
            if member_chain[m] == chain and below[m, b] != 0:
                X = body_q[member_body[m]]
                x_c = member_x_c[m]
                pivot = wp.transform_point(X, wp.transform_get_translation(x_c))
                axis = wp.quat_rotate(wp.transform_get_rotation(X)*wp.transform_get_rotation(x_c), member_axis[m])
                v += member_ratio[m]*wp.cross(axis, bx - pivot)
                moves = 1
        if moves == 0:
            continue
        lever = wp.dot(n, v)
        grip = friction_mu[i]*wp.length(v - n*lever)  # the lever of a held sheet's friction
        gain = wp.max(lever, 0.)  # the friction grows with the normal force only where closing presses the record on
        if pressing:
            wp.atomic_add(sums, chain, 0, penalty_k[i]*depth*(now*lever + held*grip))
            wp.atomic_add(sums, chain, 1, penalty_k[i]*(then*lever*lever + sheet*gain*grip))
            wp.atomic_add(sums, chain, 2, penalty_k[i]*sheet*(lever*lever + gain*grip))
        elif lever > 0.:
            wp.atomic_add(sums, chain, 1, penalty_k[i]*(then*lever*lever + sheet*lever*grip))
            if sheet > 0.:
                wp.atomic_add(sums, chain, 3, penalty_k[i]*sheet*lever*(lever + grip))
                wp.atomic_max(sums, chain, 4, lever/wp.max(-depth, 1.e-7))


@wp.kernel(enable_backward=False)
def _chain_speed(dof: wp.array[int], joint_qd: wp.array[float], sums: wp.array2d[float]):
    c = wp.tid()
    sums[c, 5] = joint_qd[dof[c]]


class ClampFeedback(HandFeedback):
    """The finger stall against thin one-way cloth (hanging garments, engine/home_soft/garment.py).

    Why not HandFeedback's whole contact wrench: a coarse cloth mesh with the fabric's real in-plane stiffness cannot
    fold below its edge length, so where a finger pushes into the hanging gathered cloth the mesh stands like a solid
    and VBD's contact force reaches 90-250 N on one link (on the open thumb, before the
    hand closed; the garment weighs 2.8 N and its top rides a kinematic hook rail). Stalled on that force the fingers
    stop half open on a garment a real hand closes through.

    Cloth stops a closing finger where the hand squeezes it: where the finger's press is pressed back, through the
    cloth, by the other links of the same hand, the cloth between them as a sheet or as a gathered wad. So of each
    contact record's normal force only the share the hand's other links press back acts on the fingers. With every
    hand link's summed normal force on a piece of cloth, a record pressing along n has the share: the other links'
    summed force against n over all links' summed force along n; taken over the whole cloth piece (a wad) and over the
    record's own particles (a sheet between two links), the larger counts. A push on the garment that its hook takes
    is not pressed back and stays one-way, as everything else.

    The stall is inelastic and looks ahead. The RH56DFX's screw drive is not pushed back (the simulated joints lock at
    the most closed position reached, engine/sonic.py inspire_self_lock), so a finger keeps whatever it has compressed:
    braked only once the squeezed cloth's torque had passed the motor's, the fingers held a cloth point between thumb
    and finger with 300-700 N (one 5 ms tick of closing is about 1 mm, at 26 kN/m per record).
    So each finger chain's closing step per tick is limited to the one that takes the squeezed cloth's torque ``relax``
    of the way to the motor's torque: (motor torque - cloth torque) / stiffness. The stiffness is the larger of two:
    the contact springs of the records pressed back through their own particles, a sheet between two links, those
    within ``ahead_m`` of pressing included (up to the first of these to press, only the pressing ones); and the
    stiffness the chain has just met, the cloth torque's rise over its own last step (a gathered wad gives way, so
    its contact springs only bound it: limited by them, the fingers took 1.5 s to half close on a garment that
    resisted with a hundredth of their torque). The cloth's torque so rises to the motor's
    from below: the closed hand squeezes the cloth with what its motors give, and VBD's friction on those contacts
    carries the garment.

    The torque compared with the motor's is the larger of the cloth's torque now and its recent mean (``memory``: the
    share of each tick in that mean). The contact forces of a clamp flicker from tick to tick, and a finger that
    cannot go back but steps on whenever the torque dips below its motor's ends where even the dips reach it: above
    the motor's torque by the flicker's size (the index at 1.4-2.2 times).

    The squeezed cloth resists a finger in two ways. Its normal forces act at the lever of the penetration the finger
    gains per radian. And a sheet held between two links resists the finger's slide along it with Coulomb friction
    (the contact's own coefficient x the normal force: the finger slides on the sheet or the sheet on the other link).
    Where a finger meets the cloth on the thumb at a grazing angle the first lever is a centimetre or two and the
    slide is its whole length: without the friction the index and the middle finger wedged the cloth onto the thumb
    with 75-87 N each at 1.0-1.5 N m of their 1.25 (thumb 15.6 N m against its motor's
    2.7, 372 N in all), while VBD's friction on those same records was 6 and 10 N m on the two fingers.

    A finger held by the others is not this stall's business: a screw-driven finger that has stopped is an anvil,
    and the cloth the other fingers press against it may load it beyond its own motor (the thumb against four
    fingers).

    ``squeeze`` (cloth pieces x 2 hands, N) is that pressed-back normal force, for the host-side hold check.
    """

    def __init__(self, model, soft, piece, ahead_m=.002, relax=.5, memory=.2):
        """``piece``: per particle the cloth piece (garment) it belongs to."""
        super().__init__(model, soft)
        device = model.device
        labels = list(model.body_label)
        self.ahead_m, self.relax, self.memory = float(ahead_m), float(relax), float(memory)
        sides = [[int(b) for b in self.hand if f'/{side}_hand_' in '/' + labels[b].split('/')[-1]]
                 for side in ('left', 'right')]
        self.per_hand = max(len(side) for side in sides)
        slot = np.full(model.body_count, -1, np.int32)
        for k, side in enumerate(sides):
            slot[side] = k*self.per_hand + np.arange(len(side))
        piece = np.asarray(piece, np.int32)
        self.pieces = int(piece.max()) + 1
        self.link_slot = wp.array(slot, dtype=int, device=device)
        self.piece = wp.array(piece, dtype=int, device=device)
        # each link's summed normal force: per piece now / soon, per particle now / soon (_press)
        self.force = wp.zeros((2*self.pieces + 2*model.particle_count, 2*self.per_hand), dtype=wp.vec3, device=device)
        self.squeeze = wp.zeros((self.pieces, 2), dtype=float, device=device)
        members = [(c, m) for c, (_name, chain) in enumerate(self.chains) for m in chain]
        below = np.zeros((len(members), model.body_count), np.int32)
        for k, (_c, (_dof, _ratio, _arm, _body, _x_c, _axis, bodies)) in enumerate(members):
            below[k, bodies] = 1
        self.members = [
            wp.array(np.array([c for c, _ in members], np.int32), dtype=int, device=device),
            wp.array(np.array([m[1] for _, m in members], np.float32), dtype=float, device=device),
            wp.array(np.array([m[3] for _, m in members], np.int32), dtype=int, device=device),
            wp.array(np.array([m[4] for _, m in members], np.float32), dtype=wp.transform, device=device),
            wp.array(np.array([m[5] for _, m in members], np.float32), dtype=wp.vec3, device=device),
            wp.array(below, dtype=int, device=device)]
        self.chain_dof = wp.array(np.array([chain[0][0] for _name, chain in self.chains], np.int32), dtype=int,
                                  device=device)
        self.sums = wp.zeros((len(self.chains), 6), dtype=float, device=device)  # _chain_sums' five, the chain's speed
        self.stiffness = {}  # actuated joint -> the stiffness the latest finger_torques limited the step with (diagnostics)
        self.read = np.zeros((len(self.chains), 6))
        self._met = {}  # actuated joint -> (the cloth torque at the last call, the stiffness the chain has met)
        self._mean = {}  # actuated joint -> the recent mean of the cloth torque

    def harvest(self, state_in, state_out, contacts, dt):
        soft, model = self.soft, self.model
        for table in (self.force, self.sums, self.squeeze):
            table.zero_()
        records = [contacts.soft_contact_count, contacts.soft_contact_shape, contacts.soft_contact_indices,
                   contacts.soft_contact_barycentric, contacts.soft_contact_body_pos, contacts.soft_contact_normal,
                   soft.body_particle_contact_penalty_k, state_out.particle_q, model.particle_radius, state_out.body_q,
                   model.shape_body, model.shape_margin, self.link_slot, self.piece, self.pieces, self.ahead_m,
                   self.force]
        wp.launch(_press, dim=contacts.soft_contact_max, device=model.device, inputs=records)
        wp.launch(_chain_sums, dim=contacts.soft_contact_max, device=model.device,
                  inputs=[*records, self.per_hand, soft.body_particle_contact_material_mu, *self.members, self.sums,
                          self.squeeze])
        wp.launch(_chain_speed, dim=len(self.chains), device=model.device,
                  inputs=[self.chain_dof, state_out.joint_qd, self.sums])

    def finger_torques(self, state, torques, dt):
        """joint_f per hand dof: each finger chain braked to the closing speed the squeezed cloth allows (class
        docstring), never reversed, shared over the chain's dofs so the joint coupling carries none of it.
        `torques`: the motor torque per actuated joint name. Returns (dofs, values)."""
        sums = self.sums.numpy().astype(float)
        self.read = sums  # the chains' sums this call used (diagnostics)
        out = np.zeros(len(self.hand_dofs))
        self.last, self.stiffness, self.peak = {}, {}, (0., -1)
        if not sums[:, :2].any():
            self._met, self._mean = {}, {}
            return self.hand_dofs, out
        position = {dof: k for k, dof in enumerate(self.hand_dofs)}
        for (name, chain), (cloth, bound, sheet, sheet_near, closeness, speed) in zip(self.chains, sums):
            applied = stiffness = 0.
            before, met = self._met.get(name, (0., 0.))
            mean = self._mean.get(name, cloth)
            mean += self.memory*(cloth - mean)
            if bound > 0. or cloth > 0.:  # (a sheet sliding at no lever resists without a spring)
                if speed*dt > 1.e-5:  # the stiffness just met: the cloth torque's rise over the chain's own last step
                    met = max(min((cloth - before)/(speed*dt), bound), .7*met, 0.)
                met = min(met, bound)
                ratios = np.array([r for _, r, *_ in chain])
                arms = np.array([arm for _, _, arm, *_ in chain])
                inertia = float(ratios**2@arms)
                motor = float(torques.get(name, 0.))
                v_free = speed + dt*motor/inertia  # the finger's speed after the step, no cloth
                room = self.relax*(max(motor, 0.) - max(cloth, mean))  # the torque this step may add
                step = 0.
                if room > 0.:
                    stiffness = max(sheet + sheet_near, met)
                    step = room/stiffness if stiffness > 0. else np.inf
                    if closeness > 0.:  # up to the first new sheet record to press only what presses now resists
                        now = max(sheet, met)
                        step = max(step, min(1./closeness, room/now) if now > 0. else 1./closeness)
                allowed = step/dt
                if v_free > allowed:  # closing faster than the squeezed cloth allows: braked to it, never reversed
                    applied = -(v_free - allowed)*inertia/dt
                    share = applied*ratios*arms/inertia
                    for (dof, *_), value in zip(chain, share):
                        out[position[dof]] = value
            else:
                met = mean = 0.
            self._met[name] = (cloth, met)
            self._mean[name] = mean
            self.last[name] = (-cloth, applied)
            self.stiffness[name] = stiffness
        return self.hand_dofs, out

    def squeezed(self):
        """Per cloth piece the normal force [N] (both faces) each hand squeezes it with at the latest cloth step:
        an array (pieces, 2): left, right."""
        return self.squeeze.numpy().astype(float)
