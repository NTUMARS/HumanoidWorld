"""Deforming splat display of recorded soft volumes for the offline episode renderer (task b4's cushion).

Input: ``soft_volume_states.npz`` beside an episode's ``states.jsonl`` (written by the task, ``tasks/b4.py``): the
recorded volumes' instance names and asset ids, and per recorded frame the frame index, the particle centroid and
float16 particle offsets from it (particles in the order the registered asset's ``deformable_volume`` lists them).

The asset's splats (the ``ParticleField3DGaussianSplat`` in its ``visual_usd``, asset frame) are bound to its
tetrahedra (``deformable_visual``: ``splat_tet_ids``). They are split into chunks: cells of ``CHUNK_M`` of their rest
positions. Each chunk moves rigidly: per frame, the least-squares rotation and translation (Kabsch) of the particles
of its bound tetrahedra from their rest pose (the layout's instance pose) to the recorded positions, authored as
``xformOp:transform`` time samples on the episode's time codes. Writing per-frame splat positions made OVRTX drop the
field; animated chunk transforms
render. The asset's own static display at the instance pose is hidden. A chunk whose opaque splats would enter a
robot collision hull is moved out of it (ChunkDent: the fabric pressed by a finger), from the recorded body poses.
"""
from __future__ import annotations

import numpy as np

STATES_FILE = 'soft_volume_states.npz'
# 2 cm cells: a pressing finger dents the cushion within a few cm, which a 4 cm rigid chunk cannot follow (fit residual
# 14 mm, opaque splats up to 3.0 mm inside the INSPIRE pinky); 2 cm: 9.5 mm, 0.8 mm before ChunkDent, 0 after. 1.5 cm
# (3060 fields) ran OVRTX out of memory on a shared GPU; every splat keeps its chunk
CHUNK_M = .02
ROOT = '/World/SoftVolumes'


def read_states(path) -> dict:
    """{name: dict(asset_id, frame_index (F,), points (F, N, 3))} from a soft_volume_states.npz."""
    with np.load(path, allow_pickle=False) as data:
        names, assets = [str(n) for n in data['names']], [str(a) for a in data['asset_ids']]
        if len(names) != 1:
            raise ValueError(f'{path}: one recorded volume expected, got {names}')
        points = data['centre'][:, None, :] + data['offsets'].astype(np.float64)
        return {names[0]: dict(asset_id=assets[0], frame_index=data['frame_index'].astype(int), points=points)}


def _kabsch(rest, frames):
    """(F, 4, 4) column-vector rigid transforms taking ``rest`` (n, 3) best onto each of ``frames`` (F, n, 3)."""
    a0, b0 = rest.mean(0), frames.mean(1)
    h = np.einsum('ni,fnj->fij', rest - a0, frames - b0[:, None, :])
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.swapaxes(vt, 1, 2) @ np.swapaxes(u, 1, 2)))
    fix = np.tile(np.eye(3), (len(frames), 1, 1))
    fix[:, 2, 2] = d
    r = np.swapaxes(vt, 1, 2) @ fix @ np.swapaxes(u, 1, 2)
    m = np.tile(np.eye(4), (len(frames), 1, 1))
    m[:, :3, :3], m[:, :3, 3] = r, b0 - np.einsum('fij,j->fi', r, a0)
    return m


SH_C0 = .28209479177387814  # degree-0 spherical harmonic: colour = 0.5 + SH_C0 * coefficient (3DGS convention)


def _asset_splats(asset_id):
    """The asset's splat field; the colour scaled by the manifest's ``display.colour_gain`` (1 without one), clipped to
    [0, 1]: a calibration of the scan's baked colours to the real object's look in its room."""
    from pxr import Usd
    from humanoid_newton.runtime.project_catalog import asset_file, asset_metadata
    stage = Usd.Stage.Open(str(asset_file(asset_id, 'visual_usd')))
    field = next(p for p in stage.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat')
    get = lambda name: np.asarray(field.GetAttribute(name).Get())
    quat = np.array([[q.GetReal(), *q.GetImaginary()] for q in field.GetAttribute('orientations').Get()])  # wxyz
    sh = get('radiance:sphericalHarmonicsCoefficients').astype(np.float64)
    display = asset_metadata(asset_id).get('display') or {}
    # display.colour_gain: one number, or one per channel [r, g, b]
    gain = np.asarray(display.get('colour_gain', 1.), dtype=float)
    # display.saturation scales each splat's chroma about its own luminance, display.contrast its luminance about the
    # field's median, before the gain (1: unchanged): the scan's baked colours carry the capture's light (yellow cast,
    # dark rack shadows, blown highlights) that the room's lights cannot replace on baked splats
    saturation, contrast = float(display.get('saturation', 1.)), float(display.get('contrast', 1.))
    # display.shade_floor: no splat darker than this share of the field's median luminance (0: none). The scan's dark
    # floaters and rack shadows at the tufts show as dirt specks once the cushion is not overexposed
    floor = float(display.get('shade_floor', 0.))
    # display.chroma_spread: each splat's chroma pulled towards the field's median chroma (1: unchanged, 0: one colour).
    # The scan's stains and the capture's uneven light read as cream and pink blotches once the robot views keep the
    # cushion's cream (the real cushion is one even cream in both views); luminance keeps its relief
    spread = float(display.get('chroma_spread', 1.))
    # display.tint [r, g, b]: every splat's colour is its luminance times (1 + tint), one even colour whose chroma
    # follows the luminance (saturation and chroma_spread unused). display.shoulder: the luminance (after the gain)
    # above which it rolls off softly towards 1 instead of clipping; a channel that would pass 1 moves towards the
    # splat's luminance (hue kept). At gain 1.75 the hard clip left 57 % of a cushion's opaque splats pure white and
    # only the darker ones cream, so the head view showed one flat white with yellowish shading, where the real cushion
    # is an even pinkish cream with soft relief
    tint, shoulder = display.get('tint'), display.get('shoulder')
    # display.despeckle {share, neighbours}: no opaque splat darker than ``share`` of the median luminance of its
    # nearest opaque neighbours: the scan's isolated dark floaters go, broad shading (tufts, folds) stays. A global
    # shade_floor high enough for the floaters also flattened the cushion's whole lower third
    despeckle = display.get('despeckle')
    if tint is not None:
        if gain.ndim:
            raise ValueError(f'{asset_id}: display.tint needs one colour_gain number, not one per channel')
        rgb = .5 + SH_C0*sh
        weights = np.array([.299, .587, .114])
        y = rgb @ weights
        if despeckle:
            from scipy.spatial import cKDTree
            positions, opaque = get('positions').astype(float), get('opacities') > .5
            index = np.flatnonzero(opaque)
            _, near = cKDTree(positions[index]).query(positions, k=int(despeckle.get('neighbours', 24)) + 1)
            local = np.median(y[index][near[:, 1:]], 1)
            y = np.maximum(y, float(despeckle['share'])*local)
        y_new = gain*np.maximum(np.median(y) + contrast*(y - np.median(y)), floor*np.median(y))
        if shoulder:
            knee = float(shoulder)
            y_new = np.where(y_new > knee, knee + (1. - knee)*(1. - np.exp(-(y_new - knee)/(1. - knee))), y_new)
        tint = np.asarray(tint, float)
        tint = tint - tint @ weights  # no luminance of its own
        rgb = y_new[:, None]*(1. + tint)
        top = rgb.max(1)
        t = np.clip((1. - y_new)/np.maximum(top - y_new, 1e-6), 0., 1.)
        rgb = np.where((top > 1.)[:, None], y_new[:, None] + t[:, None]*(rgb - y_new[:, None]), rgb)
        sh = (np.clip(rgb, 0., 1.) - .5)/SH_C0
    elif np.any(gain != 1.) or saturation != 1. or contrast != 1. or floor or spread != 1.:
        rgb = .5 + SH_C0*sh
        y = rgb @ np.array([.299, .587, .114])
        y_new = np.maximum(np.median(y) + contrast*(y - np.median(y)), floor*np.median(y))
        chroma = rgb - y[:, None]
        if spread != 1.:
            middle = np.median(chroma, 0)
            chroma = middle + spread*(chroma - middle)
        rgb = y_new[:, None] + saturation*chroma
        sh = (np.clip(gain*rgb, 0., 1.) - .5)/SH_C0
    return dict(positions=get('positions').astype(float), orientations=quat, scales=get('scales'),
                opacities=get('opacities'), sh=sh)


class ChunkFit:
    """The chunks' rigid fits of one frame in one batched SVD (the same transforms as _kabsch per chunk): ``chunks`` is
    a list of (bound particle indices, their rest positions)."""

    def __init__(self, chunks):
        self.index = np.concatenate([bound for bound, _ in chunks])
        self.segment = np.repeat(np.arange(len(chunks)), [len(bound) for bound, _ in chunks])
        self.count = np.bincount(self.segment).astype(float)
        rest = np.concatenate([r for _, r in chunks])
        self.rest_mean = np.stack([r.mean(0) for _, r in chunks])
        self.rest_centred = rest - self.rest_mean[self.segment]

    def rows(self, points):
        """(chunks, 4, 4) row-vector (USD) transforms taking each chunk's rest pose onto the particles ``points``."""
        x = np.asarray(points, float)[self.index]
        mean = np.stack([np.bincount(self.segment, x[:, i]) for i in range(3)], 1)/self.count[:, None]
        h = np.zeros((len(self.count), 3, 3))
        np.add.at(h, self.segment, self.rest_centred[:, :, None]*(x - mean[self.segment])[:, None, :])
        u, _, vt = np.linalg.svd(h)
        v, ut = np.swapaxes(vt, 1, 2), np.swapaxes(u, 1, 2)
        fix = np.tile(np.eye(3), (len(h), 1, 1))
        fix[:, 2, 2] = np.sign(np.linalg.det(v @ ut))
        r = v @ fix @ ut
        out = np.tile(np.eye(4), (len(h), 1, 1))
        out[:, :3, :3] = np.swapaxes(r, 1, 2)
        out[:, 3, :3] = mean - np.einsum('cij,cj->ci', r, self.rest_mean)
        return out


DENT_OPACITY = .3        # splats at least this opaque are kept out of the robot
DENT_CLEARANCE_M = .001  # and this far outside its collision hulls
# A dented chunk keeps to the side it was pushed to (ChunkDent.offsets): a face's move costs push * (1 + DENT_HOLD *
# (1 - cos)) against the chunk's previous push direction. Frame by frame the cheapest face alone flipped between near
# ties, and chunks around the thumb tip (under the seam, 1-4 cm deep in the scan's fibres) jumped up to 43 mm from
# one side of it to the other: a white patch that covered the thumb tip in one frame and not the next.
DENT_HOLD = 3.
# Held to its side, a chunk the thumb goes deeper into needs ever longer moves (60-85 mm in a lift). A dent is
# the fabric giving under a finger; a deeper intrusion is a finger inside the scan's fibres, which stay where they are
# (the finger's mesh hides the splats inside it). The move is applied in full up to DENT_FADE_M[0], then less, to none
# at DENT_FADE_M[1], so it changes continuously and no chunk is thrown far off.
DENT_FADE_M = (.015, .03)
# A finger touching the volume (a particle within DENT_PULL_CONTACT_M of its hull: radius 12 mm + the hands' 5 mm
# contact margin + 3 mm) lifts the fabric near it onto it (1 mm clearance), at most DENT_PULL_RATE_M per frame each
# way. The contact skin stands up to about 13 mm off the scan's seam (seam rows 8 mm thicker per side plus the margin),
# so the fingers holding a cushion by its seam showed a gap to the fabric under them (a real seam wraps the fingers
# that pinch it).
# The lift is one smooth field (ChunkDent._pull_targets). The sources are the chunks nearest each finger: their nearest
# opaque splat within DENT_PULL_BAND_M of the finger's nearest chunk and inside DENT_PULL_M, faded over the last
# DENT_PULL_EDGE_M. Each wants its own gap closed. Every chunk moves by the sources' blend (weight 1/(d^2 +
# DENT_PULL_SHARP_M^2): a source closes its own gap) times an envelope falling smoothly from 1 at a source to 0 at
# DENT_PULL_RADIUS_M, and stops where its first opaque splat comes within DENT_PULL_GAP_M of a finger or the palm. Snapping
# every chunk within DENT_PULL_M onto the finger on its own pressed the fluff's 2 cm into a shell and tore
# neighbouring 2 cm chunks up to 34 mm apart: tufts that forked over the index finger and holes that showed it.
DENT_PULL_M = .02
DENT_PULL_CONTACT_M = .02
# A finger whose link touches the volume holds it: its other links pull too within DENT_PULL_FINGER_M of a particle,
# and every link of it lifts the fabric from up to DENT_PULL_HOLD_M away (DENT_PULL_M otherwise). Closed to the real
# hand's 0.50 grip, the fingertips curl under the seam and lift the proximal links 8-12 mm off the contact skin, and
# the pinched seam's fitted chunks sink: the index finger's proximal link stood 31 mm off the shown fabric and the head
# view showed the bed between it and the cushion. A real stuffed seam fills the pinching finger; the physics is
# unchanged.
DENT_PULL_FINGER_M = .032
DENT_PULL_HOLD_M = .04
DENT_PULL_RATE_M = .003
DENT_PULL_GAP_M = .001  # a pulled chunk's nearest splat this far outside the hand link's hull
DENT_PULL_BAND_M = .005
DENT_PULL_EDGE_M = .005
DENT_PULL_SHARP_M = .005
DENT_PULL_RADIUS_M = .08
DENT_RATE_M = .002  # the displayed offset (pull and push) changes at most this much a frame (ChunkDent.offsets)
# A volume casts its shadows only while it lies (its particles' height span below this): the contact shadow on the bed
# or sofa. Held, its casting half shadowed its own visible face in dark blotches (chest view cushion median luminance
# 86 with its shadows, 115 without; the real carried cushion is bright). Lying cushion
# 0.04-0.07 m, carried 0.36-0.44 m.
LYING_SPAN_M = .12


def _smooth(t):
    """Smoothstep of t clipped to [0, 1]."""
    t = np.clip(t, 0., 1.)
    return t*t*(3. - 2.*t)


def lying(points) -> bool:
    """Whether a soft volume lies (its particles' height span below LYING_SPAN_M): its cast shadows are on."""
    return float(np.ptp(np.asarray(points)[:, 2])) < LYING_SPAN_M


def robot_hulls(mjcf, visual=True):
    """[(MJCF body, hull planes (F, 4): n.x + d <= 0 inside, body-frame box low, high)] of the robot's mesh geoms:
    every one (``visual``: what the renders show, e.g. the sole-outline G1's foot mesh, which does not collide), or the
    colliding ones only."""
    import mujoco
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    hulls = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not (visual or model.geom_contype[g] | model.geom_conaffinity[g]):
            continue
        mesh = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        q = model.geom_quat[g]
        local = Rotation.from_quat([q[1], q[2], q[3], q[0]]).apply(v) + model.geom_pos[g]
        hulls.append((model.body(model.geom_bodyid[g]).name, ConvexHull(local).equations, local.min(0), local.max(0)))
    return hulls


class ChunkDent:
    """The display of a soft volume pressed by the robot: a chunk whose opaque splats enter a robot collision hull is
    moved out of it along the hull face it crosses least (a finger pressing the fabric down, as a real cushion's
    puffs and seam give under a finger). The physics' contact skin is the scan surface inset by the particle radius;
    the scan's puffs, seam flange and fibres stand up to 1.5-2.8 cm outside it (task b4's cushion), so
    a hand resting on the skin otherwise shows inside them. ``splats``: per chunk its opaque splats' rest positions;
    ``hulls``: robot_hulls() with each body's row in the recorded body_q."""

    def __init__(self, splats, hulls, rows, clearance=DENT_CLEARANCE_M, hold=DENT_HOLD):
        self.rest = np.concatenate(splats) if splats else np.zeros((0, 3))
        self.segment = np.repeat(np.arange(len(splats)), [len(s) for s in splats])
        self.hulls = [(rows[body], planes, low, high) for body, planes, low, high in hulls if body in rows]
        # the links that pull (DENT_PULL_M): the four fingers. Pulled onto the thumb under the seam, the fibres there
        # flipped between the pull and the push frame by frame; the thumb keeps the push only
        self.hand = [('_hand_' in body and 'thumb' not in body) for body, *_ in hulls if body in rows]
        # each link's finger (right_hand_index_proximal -> right_hand_index; the palm is its own): DENT_PULL_FINGER_M
        self.finger = [body.rsplit('_', 1)[0] if body.endswith(('_proximal', '_intermediate', '_distal')) else body
                       for body, *_ in hulls if body in rows]
        self.chunks, self.clearance, self.hold = len(splats), clearance, float(hold)
        self.last = np.zeros((self.chunks, 3))  # each chunk's latest push direction (world, unit; 0: never pushed)
        self.pulled = np.zeros((self.chunks, 3))  # each chunk's pull towards a touching hand link (world, m)
        self.shown = np.zeros((self.chunks, 3))  # each chunk's displayed offset (DENT_RATE_M)

    def _pull_targets(self, base, body_q, points):
        """(chunks, 3) the pull each chunk wants this frame: the fabric near the touching fingers lifted onto them as
        one smooth field (DENT_PULL_*)."""
        from scipy.spatial.transform import Rotation
        target = np.zeros((self.chunks, 3))
        points = np.asarray(points, float)
        count = np.bincount(self.segment, minlength=self.chunks)
        centre = np.stack([np.bincount(self.segment, base[:, i], minlength=self.chunks) for i in range(3)], 1) \
            / np.maximum(count, 1)[:, None]
        links, xs, vs, ss, candidates = [], [], [], [], []
        for (row, planes, low, high), hand, finger in zip(self.hulls, self.hand, self.finger):
            if not hand:
                continue
            pose = np.asarray(body_q[row], float)
            if np.linalg.norm(points.mean(0) - pose[:3]) > .6:
                continue
            rotation = Rotation.from_quat(pose[3:7])
            local = rotation.inv().apply(base - pose[:3])
            box = max(DENT_PULL_M, DENT_PULL_HOLD_M)
            near = np.flatnonzero(np.all((local > low - box) & (local < high + box), 1))
            if not len(near):
                continue
            signed = local[near] @ planes[:, :3].T + planes[:, 3]
            links.append((rotation, planes, near, signed))
            reach = max(DENT_PULL_CONTACT_M, DENT_PULL_FINGER_M)
            lp = rotation.inv().apply(points - pose[:3])
            near_p = np.all((lp > low - reach) & (lp < high + reach), 1)
            if near_p.any():
                candidates.append((rotation, planes, near, signed, finger,
                                   (lp[near_p] @ planes[:, :3].T + planes[:, 3]).max(1).min()))
        holding = {finger for *_, finger, contact in candidates if contact <= DENT_PULL_CONTACT_M}
        for rotation, planes, near, signed, finger, contact in candidates:
            if contact > (DENT_PULL_FINGER_M if finger in holding else DENT_PULL_CONTACT_M):
                continue  # not touching, and not a link of a finger that holds the volume
            span = DENT_PULL_HOLD_M if finger in holding else DENT_PULL_M
            outside = signed.max(1)  # about the distance outside the hull
            seg = self.segment[near]
            gap = np.full(self.chunks, np.inf)
            np.minimum.at(gap, seg, outside)
            chunks = np.flatnonzero(np.isfinite(gap))
            weight = _smooth((gap[chunks].min() + DENT_PULL_BAND_M - gap[chunks])/DENT_PULL_BAND_M) \
                * _smooth((span - gap[chunks])/DENT_PULL_EDGE_M)
            normals = rotation.apply(planes[:, :3])
            for chunk, w in zip(chunks, weight):
                if w <= 0. or gap[chunk] <= DENT_PULL_GAP_M:
                    continue
                sel = np.flatnonzero(seg == chunk)
                i = sel[int(outside[sel].argmin())]
                xs.append(centre[chunk]); ss.append(w)
                vs.append(-(gap[chunk] - DENT_PULL_GAP_M)*normals[int(signed[i].argmax())])
        if not xs:
            return target
        x, v, s = np.array(xs), np.array(vs), np.array(ss)
        d = np.linalg.norm(centre[:, None] - x[None], axis=2)
        k = s/(d*d + DENT_PULL_SHARP_M**2)
        target = (k @ v)/k.sum(1)[:, None]*(s*(1. - _smooth(d/DENT_PULL_RADIUS_M))).max(1)[:, None]
        # each chunk stops where its first opaque splat comes within DENT_PULL_GAP_M of a finger or the palm, along its
        # own move: a splat's face distances change linearly with the move's share t, and it is inside while all of
        # them are below the clearance (t between the latest entry and the earliest exit). The thumb only pushes
        # (offsets): stopped at the thumb across the pinched seam, chunks there stayed while their neighbours moved
        # (54 neighbour pairs more than 6 mm apart per frame against 17)
        share = np.ones(self.chunks)
        for rotation, planes, near, signed in links:
            rate = rotation.inv().apply(target[self.segment[near]]) @ planes[:, :3].T
            lower, upper = np.full(rate.shape, -np.inf), np.full(rate.shape, np.inf)
            neg, pos = rate < -1e-12, rate > 1e-12
            lower[neg] = (DENT_PULL_GAP_M - signed[neg])/rate[neg]
            upper[pos] = (DENT_PULL_GAP_M - signed[pos])/rate[pos]
            lower[~neg & ~pos & (signed >= DENT_PULL_GAP_M)] = np.inf
            enter, leave = lower.max(1), upper.min(1)
            np.minimum.at(share, self.segment[near], np.where(enter < leave, np.maximum(enter, 0.), np.inf))
        return target*np.clip(share, 0., 1.)[:, None]

    def offsets(self, transforms, body_q, passes=8, points=None):
        """(chunks, 3) world offsets for one frame: ``transforms`` ChunkFit.rows, ``body_q`` (bodies, 7) xyz xyzw,
        ``points`` the volume's particles (the hand's pull, DENT_PULL_M; None: no pull). Passes repeat while a move put a
        chunk into another hull (between two fingers: 8 cleared what 2 left, 1 mm). Call it for the frames in order: a
        chunk keeps to the side of its previous push (DENT_HOLD) and a pull changes at most DENT_PULL_RATE_M a frame."""
        from scipy.spatial.transform import Rotation
        offset = np.zeros((self.chunks, 3))
        if not len(self.rest):
            return offset
        m = transforms[self.segment]
        base = np.einsum('ni,nij->nj', self.rest, m[:, :3, :3]) + m[:, 3, :3]
        if points is not None:
            step = self._pull_targets(base, body_q, points) - self.pulled
            size = np.linalg.norm(step, axis=1, keepdims=True)
            self.pulled += step*np.minimum(1., DENT_PULL_RATE_M/np.maximum(size, 1e-12))
            offset = self.pulled.copy()
        pulled = offset.copy()
        lo, hi = base.min(0) - .05, base.max(0) + .05
        for _ in range(passes):
            world, moved = base + offset[self.segment], False
            for row, planes, low, high in self.hulls:
                pose = np.asarray(body_q[row], float)
                if np.any(pose[:3] - .3 > hi) or np.any(pose[:3] + .3 < lo):
                    continue
                rotation = Rotation.from_quat(pose[3:7])
                local = rotation.inv().apply(world - pose[:3])
                near = np.flatnonzero(np.all((local > low - self.clearance) & (local < high + self.clearance), 1))
                if not len(near):
                    continue
                signed = local[near] @ planes[:, :3].T + planes[:, 3]
                inside = signed.max(1) < self.clearance
                normals = rotation.apply(planes[:, :3])
                for chunk in np.unique(self.segment[near[inside]]):
                    s = signed[inside & (self.segment[near] == chunk)]
                    push = (self.clearance - s).max(0)  # per face: the move along its normal that clears every splat
                    cost = push*(1. + self.hold*(1. - normals @ self.last[chunk])) if self.last[chunk].any() else push
                    face = int(cost.argmin())
                    offset[chunk] += push[face]*normals[face]
                    moved = True
            if not moved:
                break
        push = offset - pulled
        size = np.linalg.norm(push, axis=1)
        pushed = size > 0.
        self.last[pushed] = push[pushed]/size[pushed, None]
        start, end = DENT_FADE_M
        wanted = pulled + push*np.clip((end - size)/(end - start), 0., 1.)[:, None]
        # the shown offset moves at most DENT_RATE_M a frame toward the wanted one (pull and push together): a chunk the
        # fingers' pull put next to a neighbouring finger's hull was pushed out of it by 10-16 mm, a different way each
        # frame, and the fibres at the index fingertip flickered. A chunk that lags
        # inside a finger for a frame or two is behind that finger's own surface.
        step = wanted - self.shown
        size = np.linalg.norm(step, axis=1, keepdims=True)
        self.shown = self.shown + step*np.minimum(1., DENT_RATE_M/np.maximum(size, 1e-12))
        return self.shown.copy()


def author_soft_volumes(stage, definition: dict, states: dict, sequence, rows: int, robot=None) -> dict:
    """Author each recorded volume's chunked splats on ``stage`` (time code c shows recorded frame sequence[c]) and
    hide its static display. ``rows``: the episode's states.jsonl rows (one recorded volume frame each). ``robot``:
    dict(mjcf, labels, body_q (rows, bodies, 7)) to keep the splats out of the robot (ChunkDent); None: no dent."""
    from pxr import Gf, Sdf, UsdGeom, Vt
    from scipy.spatial.transform import Rotation
    from humanoid_newton.runtime.project_catalog import asset_file, asset_metadata
    authored = {}
    for name, state in states.items():
        if len(state['frame_index']) != rows or not np.array_equal(state['frame_index'], np.arange(rows)):
            raise ValueError(f'{name}: {len(state["frame_index"])} recorded volume frames for {rows} states rows')
        item = next((i for i in definition.get('instances', []) if i['name'] == name), None)
        if item is None or item.get('asset_id') != state['asset_id']:
            raise ValueError(f'{name}: no {state["asset_id"]} instance in the recorded scene')
        rotation = Rotation.from_euler('xyz', item['rotation_deg'], degrees=True)
        origin = np.asarray(item['position_m'], float)
        with np.load(asset_file(state['asset_id'], 'deformable_volume')) as data:
            rest = rotation.apply(np.asarray(data['vertices'], float)) + origin
            tets = np.asarray(data['tets'])
        with np.load(asset_file(state['asset_id'], 'deformable_visual')) as data:
            splat_tet = np.asarray(data['splat_tet_ids'])
        points = state['points']
        if points.shape[1] != len(rest):
            raise ValueError(f'{name}: {points.shape[1]} recorded particles, the asset has {len(rest)}')
        splats = _asset_splats(state['asset_id'])
        pos = rotation.apply(splats['positions']) + origin
        quat = (rotation*Rotation.from_quat(splats['orientations'][:, [1, 2, 3, 0]])).as_quat()  # xyzw
        cells = np.floor(pos/CHUNK_M).astype(int)
        _, chunk_of = np.unique(cells, axis=0, return_inverse=True)
        chunk_of = chunk_of.ravel()
        # display.cast_shadows: the volume's splats cast shadows (primvars:doNotCastShadows false; a particle field
        # casts none by default), on the scanned room's splats and on themselves. Without it the cushion lay on the
        # bed like a flat picture (a real pillow shows a shadow on the bed under its edges). The
        # profile's Gaussian self-shadow distance (splat_render) keeps its own surface from mottling.
        # cast_shadows {below_frac: f} (or {facing_up_max: z}: rest normal's z at most z): only part of the volume casts.
        # The bed's contact shadow comes from the lower half; a casting top surface shadowed its own neighbour chunks
        # while a finger pressed it (they tilt and overlap by a millimetre), dark specks that came and went under the
        # fingers.
        cast = (asset_metadata(state['asset_id']).get('display') or {}).get('cast_shadows')
        cast_shadows = bool(cast)
        cast_up_max = float(cast['facing_up_max']) if isinstance(cast, dict) and 'facing_up_max' in cast else None
        # cast_shadows {below_frac: f}: only the chunks whose rest centre lies in the lower f of the opaque splats'
        # height (2nd-98th percentile) cast; the normals' noise let 185 of the 402 chunks at 50-75 % height cast
        cast_below = float(cast['below_frac']) if isinstance(cast, dict) and 'below_frac' in cast else None
        scope = f'{ROOT}/{name}'
        UsdGeom.Xform.Define(stage, scope)
        groups = []
        for chunk in range(int(chunk_of.max()) + 1):
            members = np.flatnonzero(chunk_of == chunk)
            bound = np.unique(tets[splat_tet[members]].ravel())
            if len(bound) >= 4:
                groups.append((members, bound))
        fit = ChunkFit([(bound, rest[bound]) for _, bound in groups])
        opaque = np.asarray(splats['opacities']).ravel() >= DENT_OPACITY
        dent = None if robot is None else ChunkDent(
            [pos[members[opaque[members]]] for members, _ in groups], robot_hulls(robot['mjcf']),
            {label.rsplit('/', 1)[-1]: i for i, label in enumerate(robot['labels']) if '/g1/' in label})
        transforms, dented = {}, 0
        for frame in dict.fromkeys(sequence):
            m = fit.rows(points[frame])
            if dent is not None:
                offset = dent.offsets(m, robot['body_q'][frame], points=points[frame])
                dented = max(dented, int(np.any(offset != 0., 1).sum()))
                m[:, 3, :3] += offset
            transforms[frame] = m
        # display.relight {side, down}: shade each chunk by its world normal per frame (_relight_chunk); without it the
        # baked splats keep the scan's light whatever way the cushion faces (it looks flat)
        relight = (asset_metadata(state['asset_id']).get('display') or {}).get('relight')
        normals = _chunk_normals(state['asset_id'], rest, [members for members, _ in groups], pos,
                                 pos[np.asarray(splats['opacities']).ravel() >= DENT_OPACITY]) \
            if relight or cast_up_max is not None else None
        casting = 0
        lies = {frame: lying(points[frame]) for frame in dict.fromkeys(sequence)}
        if cast_below is not None:
            heights = np.percentile(pos[np.asarray(splats['opacities']).ravel() >= DENT_OPACITY, 2], [2., 98.])
            low_enough = [pos[members, 2].mean() <= heights[0] + cast_below*(heights[1] - heights[0])
                          for members, _ in groups]
        count = 0
        for members, bound in groups:
            xform = UsdGeom.Xform.Define(stage, f'{scope}/chunk_{count:04d}')
            op = xform.AddTransformOp()
            for code, frame in enumerate(sequence):
                op.Set(Gf.Matrix4d(transforms[frame][count].tolist()), float(code))
            field = stage.DefinePrim(f'{scope}/chunk_{count:04d}/splats', 'ParticleField3DGaussianSplat')
            p = pos[members]
            field.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p, np.float32)))
            field.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(
                Vt.QuatfArray([Gf.Quatf(float(w), float(x), float(y), float(z)) for x, y, z, w in quat[members]]))
            field.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(splats['scales'][members], np.float32)))
            field.CreateAttribute('opacities', Sdf.ValueTypeNames.FloatArray).Set(
                Vt.FloatArray.FromNumpy(np.ascontiguousarray(splats['opacities'][members], np.float32)))
            field.CreateAttribute('radiance:sphericalHarmonicsCoefficients', Sdf.ValueTypeNames.Float3Array).Set(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(splats['sh'][members], np.float32)))
            field.CreateAttribute('radiance:sphericalHarmonicsDegree', Sdf.ValueTypeNames.Int,
                                  variability=Sdf.VariabilityUniform).Set(0)
            field.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
                Vt.Vec3fArray([Gf.Vec3f(*p.min(0).tolist()), Gf.Vec3f(*p.max(0).tolist())]))
            if cast_shadows and (cast_up_max is None or normals[count][2] <= cast_up_max) and (
                    cast_below is None or low_enough[count]):
                hidden_shadow = field.CreateAttribute('primvars:doNotCastShadows', Sdf.ValueTypeNames.Bool)
                last = None
                for code, frame in enumerate(sequence):  # cast while lying (LYING_SPAN_M), per time code
                    value = not lies[frame]
                    if value != last:
                        hidden_shadow.Set(value, float(code))
                        last = value
                casting += 1
            if relight:
                _relight_chunk(stage, field, f'{scope}/chunk_{count:04d}/look', normals[count],
                               [transforms[frame][count] for frame in sequence], relight)
            count += 1
        hidden = []
        for prim in stage.Traverse():  # the static display the scene composition referenced at the instance pose
            path = str(prim.GetPath())
            if path.endswith(f'/objects/{name}') and prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible()
                hidden.append(path)
        authored[name] = dict(chunks=count, splats=int(len(pos)), frames=rows, hidden=hidden,
                              cast_shadows=cast_shadows, casting_chunks=casting, most_dented_chunks=dented if robot is not None else None)
    return authored


def _chunk_normals(asset_id, rest, members_of, splat_positions, opaque_positions=None, radius=.025):
    """Outward unit normal of each chunk at rest (world): with ``opaque_positions`` the local plane of the scan's
    opaque splats, else the area-weighted normals of the particle surface's faces nearest its splats (``rest``: the
    volume's rest particles, world; its surface faces from the asset)."""
    from scipy.spatial import cKDTree
    from humanoid_newton.runtime.project_catalog import asset_file
    with np.load(asset_file(asset_id, 'deformable_volume')) as data:
        faces = np.asarray(data['surface_faces'], int)
    tri = rest[faces]
    area_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centre = tri.mean(1)
    area_normal *= np.sign(((centre - rest.mean(0))*area_normal).sum(1))[:, None]  # outward (a convex-ish slab)
    _, nearest = cKDTree(centre).query(splat_positions)
    coarse = []
    for members in members_of:
        n = area_normal[nearest[members]].sum(0)
        coarse.append(n/max(np.linalg.norm(n), 1e-12))
    if opaque_positions is None:
        return np.asarray(coarse)
    # the scanned shape's own orientation: the plane of the opaque splats within ``radius`` of the chunk's centre
    # (the particle surface is a smooth slab, flat on top; the scan has the puffs, tuft lines and rounded edges:
    # top chunks tilt 22 deg median against 1), turned to the coarse normal's side
    tree = cKDTree(opaque_positions)
    out = []
    for members, n0 in zip(members_of, coarse):
        near = tree.query_ball_point(splat_positions[members].mean(0), radius)
        if len(near) < 8:
            out.append(n0)
            continue
        x = opaque_positions[near] - opaque_positions[near].mean(0)
        n = np.linalg.eigh(x.T @ x)[1][:, 0]
        out.append(n if n @ n0 >= 0. else -n)
    return np.asarray(out)


def relight_intensity(normal, matrix, config):
    """A chunk's emission_intensity for its rest ``normal`` under its row-vector transform ``matrix``: an overhead
    light's Lambert term, 1 facing up, ``config.side`` sideways, ``config.down`` facing down, times ``config.scale``
    (default 1: a brightness calibration that does not clip the splat colours as a colour gain does).
    The offline display authors it per time code (_relight_chunk), the live cameras write it per frame."""
    side, down, scale = float(config.get('side', .85)), float(config.get('down', .7)), float(config.get('scale', 1.))
    z = float(np.asarray(normal) @ np.asarray(matrix)[:3, 2])  # world z of the normal (row vectors: n @ R)
    value = side + (1. - side)*z if z >= 0. else side + (side - down)*z
    return round(scale*value, 3)


def _relight_chunk(stage, field, path, normal, matrices, config):
    """Bind ``field`` to its own ParticleFieldEmissive material whose emission_intensity follows the chunk's world
    normal per time code (``matrices``: the chunk's row-vector transforms in time-code order): an overhead light's
    Lambert term on baked splats, 1 facing up, ``config.side`` facing sideways, ``config.down`` facing down."""
    from pxr import Sdf, UsdShade
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/shader')
    shader.SetSourceAsset(Sdf.AssetPath('ParticleFieldEmissive.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('ParticleFieldEmissive', 'mdl')
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
    intensity = shader.CreateInput('emission_intensity', Sdf.ValueTypeNames.Float)
    last = None
    for code, m in enumerate(matrices):
        value = relight_intensity(normal, m, config)
        if value != last:
            intensity.Set(value, float(code))
            last = value
    UsdShade.MaterialBindingAPI.Apply(field).Bind(material)
