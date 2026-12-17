"""Live head and chest D455 frames of a running eai episode, rendered as eai_route_walk_render.py renders offline.

A camera-conditioned policy (eai_clothes_aura_eval.py) needs the robot's own views while the simulation runs. The
stage is the offline one (registered scene, G1 visuals with the D455 mounts, scene lighting, the garments' scan
splats as rigid fit cells (CHUNK_FIT, eai_route_walk_render.cell_fits) with the hand dent and top anchoring) with only
the two robot cameras' render products (640x480, 65 deg vertical field of view, as `eai_route_walk_render.py
--robot-cameras`) under the project splat profile
(`humanoid_newton.rendering.splat_render`: RealTimePathTracing 16 spp, no DLSS frame generation, the renderer step's
delta time). Frames arrive in order; each is one renderer step, the first repeated WARMUP_FRAMES times. Instead of
authored time samples the moving transforms (robot links, props, garment chunks, cameras) are written to bound
attributes every frame, as `humanoid_newton.rendering.visual_snapshot.VisualSnapshotRenderer` does for live teleop.

The hand dent is the offline 'cell' dent (LiveGarmentSplats). Causal differences from the offline display, which sees
the whole run: the garment binding runs on every moved frame (offline: every BINDING_STRIDE-th, linear in between); the
dent only fades out after a contact (offline it also fades in before one); garments other than DENT_GARMENTS are not
dented.

The garment prim matrices (binding, chunk and cell fits, dent) run on the GPU by default (garment_splats_gpu.py: the
same algorithms in float64 as Warp kernels, one CUDA graph per frame, the matrices handed to the transform binding in device
memory): 7-9 ms a frame where LiveGarmentSplats.matrices took 190-615 ms on the CPU; `gpu=False` (`--cpu`)
keeps the CPU path as the reference (garment_splats_gpu_check.py compares them).

`RobotCameraProcess` runs the renderer in a spawned child process, outside the simulation's process.

    # validation against an offline render (a recorded run's frames, side-by-side sheet and per-frame MAE):
    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python \\
        evaluation/runners/eai_robot_camera_live.py results/outputs/<run> --from-s 20 --to-s 23
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

MOUNTS = ('head', 'chest')     # the policy's ego_view and chest cameras, in this order
COARSE_FIELDS = ('cluster', 'faces', 'triangle', 'weights', 'offset', 'pins')
STEP_DELTA_S = .1              # splat_render's renderer step delta time
# garments split into hand-dent cells and the hands that press them: both garments and both hands (with one hand
# only, the other hand's fingers showed inside the garment, up to 14.5 mm)
DENT_GARMENTS = ('BlackLinen', 'GreenLinen')
# HB_DENT_GARMENTS (default unset = the above): comma list overriding it, empty = no dent (flicker tests)
if os.environ.get('HB_DENT_GARMENTS') is not None:
    DENT_GARMENTS = tuple(g for g in os.environ['HB_DENT_GARMENTS'].split(',') if g)
DENT_HANDS = ('right_hand', 'left_hand')
# garment chunk fit: rigid best fit, as the offline renderer; 'affine' (--affine-chunks) is the regularized affine
# section fit
CHUNK_FIT, CHUNK_FIT_REG, CHUNK_FIT_RANGE = 'rigid', 1e-4, (.3, 1.65)


def display_hook_shift(name, R, T):
    """HB_DISPLAY_HOOK_SHIFT (default unset = none): JSON {garment: metres}; the hanging garment's displayed
    top (the package's settled hang it is anchored to, LiveGarmentSplats) moved that far along its hook (+: towards
    the tip). B7 green: the scan's GreenLinen collar hangs 1-3 cm beyond the tip, the real one wraps it."""
    raw = os.environ.get('HB_DISPLAY_HOOK_SHIFT', '').strip()
    d = float(json.loads(raw).get(name, 0.)) if raw else 0.
    if not d:
        return None
    import eai_cloth_runtime as ecr
    es, _ = ecr._package()
    scene = es.EkrarScene()
    names = [g.name for g in scene.make_garments(None)]
    h = scene.hooks[names.index(name)]
    a, b = np.asarray(h['start'], float)@R.T+T, np.asarray(h['end'], float)@R.T+T
    print(f'display hook shift: {name} top {d*100:+.1f} cm along its hook', flush=True)
    return d*(b-a)/np.linalg.norm(b-a)


def smoothstep(s):
    return s*s*(3-2*s)


def row_matrices(poses):
    """World poses (N, 7: xyz, xyzw) as USD row-vector matrices (N, 4, 4)."""
    from scipy.spatial.transform import Rotation
    poses = np.asarray(poses, float)
    out = np.tile(np.eye(4), (len(poses), 1, 1))
    out[:, :3, :3] = Rotation.from_quat(poses[:, 3:7]).as_matrix().transpose(0, 2, 1)
    out[:, 3, :3] = poses[:, :3]
    return out


def camera_poses(torso_pose):
    """World poses (xyz, xyzw) of the registered head and chest colour imagers (USD camera axes) on torso_link."""
    from scipy.spatial.transform import Rotation
    from humanoid_newton.rendering.camera_mounts import optical_pose
    torso = Rotation.from_quat(torso_pose[3:7])
    out = []
    for mount in MOUNTS:
        position, rotation = optical_pose(mount)
        out.append(np.r_[np.asarray(torso_pose[:3], float)+torso.apply(position), (torso*rotation).as_quat()])
    return np.asarray(out)


class LiveGarmentSplats:
    """One garment's scan splats as rigid cells following the coarse cloth, frame by frame (add_cloth_splats in
    eai_route_walk_render.py, made causal). Authors the cell prims (static ParticleFields under animated Xforms).

    Every vertex chunk is split into its fit cells (dent_cells, two-ring triangles as offline), one prim
    `c{v:03d}_{i:02d}` per cell, and each cell takes its own fit pulled towards its chunk's (eai_route_walk_render
    cell_fits).

    Hand dent: the offline renderer's 'cell' mode (its default), made causal, for the garments in
    `dent['garments']`; the others are not dented. Per frame and cell the raw scale is the offline one
    (column_scale and footprint_scale towards the simulated cloth's plane under the cell, for chunks within 0.3 m of a
    palm whose opaque splats come within DENT_CELL_REACH_M of a hand); the offline fade over DENT_RAMP_FRAMES before and
    after a contact becomes press_t = min(raw_t, press_{t-1} + 1/(DENT_RAMP_FRAMES+1)): pressed at once at the contact,
    restored over the frames after it. The scale never goes below DENT_CELL_MIN_SCALE: a singular transform hides the
    cell in OVRTX (holes, flicker: the old 'chunk' dent)."""

    def __init__(self, out, garment, coarse, faces, x0, t0, stand_rt, settled, display, dent, hamper=None):
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation
        from pxr import Sdf, UsdGeom, Vt, Gf
        from eai_route_walk_render import (DENT_CELL_REACH_M, DENT_CELL_SPREAD_M, TOP_ANCHOR_M, SurfaceFit, cell_fit_inv,
                                           dent_cells, top_anchor_carriers)
        import eai_cloth_runtime as ecr
        self.g, self.coarse, self.x0, self.t0 = garment, coarse, np.asarray(x0, float), t0
        self.faces = np.asarray(faces)
        self.R, self.T = stand_rt
        f_pkg = settled@self.R.T+self.T  # top anchoring offset (add_cloth_splats `anchor_top`)
        shift_ = display_hook_shift(garment.name, self.R, self.T)  # HB_DISPLAY_HOOK_SHIFT (default none)
        if shift_ is not None:
            f_pkg = f_pkg+shift_
        depth = f_pkg[:, 2].max()-f_pkg[:, 2]
        band_ = TOP_ANCHOR_M  # HB_TOP_ANCHOR_M (default unset): JSON {garment: [full, none]} depths
        if os.environ.get('HB_TOP_ANCHOR_M'):
            band_ = tuple(json.loads(os.environ['HB_TOP_ANCHOR_M']).get(garment.name, band_))
        s_ = np.clip((depth-band_[0])/(band_[1]-band_[0]), 0, 1)
        self.anchor = (1-smoothstep(s_))[:, None]*(f_pkg-coarse.fine(self.x0))
        self.carriers = top_anchor_carriers(coarse.cluster, 1-smoothstep(s_), len(self.x0))  # top_anchor_weight
        self.fit = SurfaceFit(garment, 1-smoothstep(s_), self.R, self.T, hamper=hamper)  # the binding on the cloth
        p, cov = self.bound(self.x0, t0, np.inf)
        p = ecr.display_tube_clearance(p, cov, self.R, self.T, hamper)  # the scanned bundle's outer splats off the tubes
        w, V = np.linalg.eigh(cov)
        V[np.linalg.det(V) < 0, :, 2] *= -1
        quat, scale = Rotation.from_matrix(V).as_quat(), np.sqrt(np.maximum(w, 1e-12))
        owner = cKDTree(self.x0).query(p)[1]
        n_v = len(self.x0)
        self.cid, self.src = owner, p
        self.count = np.bincount(owner, minlength=n_v)
        self.c_src = self.mean(p)
        css = np.zeros((n_v, 3, 3))  # per chunk: its splats' second moment about their mean (the affine fit's normal matrix)
        np.add.at(css, owner, np.einsum('ni,nj->nij', p-self.c_src[owner], p-self.c_src[owner]))
        self.fit_inv = np.linalg.inv(css+CHUNK_FIT_REG*np.eye(3))
        self.chunk_fit = (CHUNK_FIT, CHUNK_FIT_REG, CHUNK_FIT_RANGE)  # read by the GPU path (garment_splats_gpu)
        self.chunks = np.unique(owner)
        self.members = {v: np.flatnonzero(owner == v) for v in self.chunks}
        self.reach = np.zeros(n_v)  # per chunk: radius of its splats about their mean (rigid motion keeps it)
        for v, rows in self.members.items():
            self.reach[v] = np.linalg.norm(p[rows]-self.c_src[v], axis=1).max()
        source = display.GetPrimAtPath(f'/World/EKRAR/{garment.name}/ScanFrame/Gaussians')
        self.weight = np.asarray(source.GetAttribute('opacities').Get(), float)
        self.tubes, self.sigma = ecr.display_tubes(self.R, self.T, hamper), np.sqrt(np.maximum(w.max(1), 1e-12))
        self.hamper = hamper  # the parts also kept on their cloth's side of its bag wall (ecr.display_part_bag)
        self.base_props = (self.tubes, hamper, len(ecr.display_tubes(self.R, self.T)[2]))  # layout poses (move_props)
        self.dent = dent if dent is not None and garment.name in dent['garments'] else None
        self.cells = {}  # chunk -> [(member rows, triangle, barycentric)]: every chunk split into its fit cells
        # footprint_scale counts hand points less than DENT_CELL_REACH_M off the cloth and presses a cell within
        # DENT_CELL_SPREAD_M of them across it: hand points further than this from every foot point cannot press it
        self.footprint_reach = float(np.hypot(DENT_CELL_SPREAD_M, DENT_CELL_REACH_M))
        fn = np.cross(self.x0[faces[:, 1]]-self.x0[faces[:, 0]], self.x0[faces[:, 2]]-self.x0[faces[:, 0]])
        n0 = np.zeros_like(self.x0)
        for c_ in range(3):
            np.add.at(n0, faces[:, c_], fn)
        self.n0 = n0/np.maximum(np.linalg.norm(n0, axis=1), 1e-12)[:, None]
        vertex_faces = [[] for _ in range(n_v)]
        for t_, face in enumerate(faces):
            for v_ in face:
                vertex_faces[v_].append(t_)
        for v in self.chunks:
            ring = {u for t_ in vertex_faces[v] for u in faces[t_]}
            near_faces = sorted({t_ for u in ring for t_ in vertex_faces[u]})
            self.cells[v] = dent_cells(p[self.members[v]], self.x0[v], self.n0[v], self.x0, faces, near_faces)
        if self.dent is not None:
            self.press = {v: np.ones(len(c)) for v, c in self.cells.items()}
        n = len(p)
        attributes = {}
        for attribute in source.GetAttributes():
            name = attribute.GetName()
            if name in ('positions', 'orientations', 'scales', 'extent') or name.startswith(('source:', 'cloth:', 'appearance:')):
                continue
            value = attribute.Get()
            per_splat = hasattr(value, '__len__') and not isinstance(value, str) and len(value) == n
            attributes[name] = (attribute.GetTypeName(), np.asarray(value) if per_splat else value, per_splat)
        UsdGeom.Xform.Define(out, f'/World/ClothSplats/{garment.name}')
        self.paths, self.parts = [], []  # per prim: path, (chunk, cell index)
        self.part_of = np.zeros(n, int)  # per splat its prim (fit cell)
        for v in self.chunks:
            parts = [(self.members[v][rows], i_, f'_{i_:02d}') for i_, (rows, _, _) in enumerate(self.cells[v])]
            for sel, i_, suffix in parts:
                self.part_of[sel] = len(self.parts)
                path = f'/World/ClothSplats/{garment.name}/c{v:03d}{suffix}'
                UsdGeom.Xform.Define(out, path).AddTransformOp().Set(Gf.Matrix4d(1.))
                field = out.DefinePrim(f'{path}/Gaussians', source.GetTypeName())
                for name, (kind, value, per_splat) in attributes.items():
                    field.CreateAttribute(name, kind).Set(type(source.GetAttribute(name).Get()).FromNumpy(value[sel])
                                                          if per_splat else value)
                field.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(
                    Vt.Vec3fArray.FromNumpy(p[sel].astype(np.float32)))
                field.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(
                    Vt.QuatfArray.FromNumpy(quat[sel].astype(np.float32)))
                field.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(
                    Vt.Vec3fArray.FromNumpy(scale[sel].astype(np.float32)))
                reach = 3*scale[sel].max()
                field.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray(
                    [Gf.Vec3f(*map(float, p[sel].min(0)-reach)), Gf.Vec3f(*map(float, p[sel].max(0)+reach))]))
                self.paths.append(path)
                self.parts.append((v, i_))
        # fit cells (cell_fits): per prim its first-frame mean, size, chunk and the affine fit's normal matrix
        self.part_count = np.bincount(self.part_of, minlength=len(self.parts))
        self.part_c_src = np.stack([np.bincount(self.part_of, p[:, i], minlength=len(self.parts)) for i in range(3)],
                                   1)/np.maximum(self.part_count, 1)[:, None]
        self.part_chunk = np.asarray([v for v, _ in self.parts], int)
        self.part_fit_inv = cell_fit_inv(p, self.part_of, self.part_c_src, self.part_count)
        self.part_index = {}  # chunk -> its cells' prim indices
        for k, (v, i_) in enumerate(self.parts):
            self.part_index.setdefault(v, []).append(k)
        # per prim, its opaque splats: the ones that decide its shift off the stand's tubes (ecr.display_part_shift)
        rows = [(k, self.members[v][self.cells[v][i_][0]]) for k, (v, i_) in enumerate(self.parts)]
        rows = [(k, sel[self.weight[sel] >= ecr.DISPLAY_TUBE_MIN_OPACITY]) for k, sel in rows]
        self.tube_rows = np.concatenate([sel for _, sel in rows]).astype(int)
        self.tube_part = np.concatenate([np.full(len(sel), k) for k, sel in rows]).astype(int)

    def mean(self, points):
        n_v = len(self.x0)
        return np.stack([np.bincount(self.cid, points[:, i], minlength=n_v) for i in range(3)], 1)/np.maximum(self.count, 1)[:, None]

    def bound(self, x, t, free_at):
        """Splat positions and covariances (world) the package binding gives for coarse positions x at time t, moved
        onto the simulated cloth (SurfaceFit)."""
        from eai_route_walk_render import top_anchor_weight
        if self.g.fold_binding is not None:  # stand frame, stand at rest; on the hook until the garment is free
            self.g.fold_binding.contact_provider = lambda on=bool(t < free_at): (np.array([0., 0., 0., 0., 0., 0., 1.]), on)
        fine = self.coarse.fine(x)
        anchor_ = self.anchor
        if os.environ.get('HB_TOP_ANCHOR_RIGID'):  # default off: the offset field turns with the top
            from eai_route_walk_render import top_anchor_rigid, top_anchor_weight_moved
            rm_, _, res_ = top_anchor_rigid(x, self.x0, self.carriers)
            w = top_anchor_weight_moved(t, free_at, res_)
            anchor_ = self.anchor@rm_.T
        else:
            w = top_anchor_weight(t, free_at, x, self.x0, self.carriers)
        p_, cov_ = self.g.deform(((fine+w*anchor_-self.T)@self.R).astype(np.float32))
        return self.fit.apply(p_@self.R.T+self.T, fine, w), self.R@cov_@self.R.T

    def hook_lock(self, x, t, free_at):
        """HB_HOOK_LOCK (default unset = x returned unchanged): JSON {garment: [full, none]} in metres.
        Display only: while the garment hangs, its coarse vertices within `full` of its hook at the start (the branch
        prolonged 3 cm past the tip) are shown at their start position moved by the hook top's motion, fading out to
        `none`. The top's motion is the mean motion of the fully locked vertices with its slide along
        the branch never back past the hung rest (HookSupport's rail rule). The lock fades out over 0.3 s once the
        garment is off the hook, and while the locked region crumples 1.5-3 cm (mean) off that rigid motion (the
        lift). Why (B7 green): the coarse cloth's few vertices over the hook tip pull back 0.2-1.3 cm when the hand
        grasps the garment below, the rail tops do not, and the displayed collar following them uncovered the tip."""
        if not hasattr(self, '_hook_lock'):
            self._hook_lock = None
            raw_ = os.environ.get('HB_HOOK_LOCK', '').strip()
            band_ = json.loads(raw_).get(self.g.name) if raw_ else None
            if band_:
                import eai_cloth_runtime as ecr
                es_, _ = ecr._package()
                scene_ = es_.EkrarScene()
                names_ = [g_.name for g_ in scene_.make_garments(None)]
                h_ = scene_.hooks[names_.index(self.g.name)]
                a_ = np.asarray(h_['start'], float)@self.R.T+self.T
                b_ = np.asarray(h_['end'], float)@self.R.T+self.T
                len_ = float(np.linalg.norm(b_-a_))
                u_ = (b_-a_)/len_
                s_ = np.clip((self.x0-a_)@u_, 0., len_+.03)
                d_ = np.linalg.norm(self.x0-(a_+s_[:, None]*u_), axis=1)
                w_ = 1.-smoothstep(np.clip((d_-float(band_[0]))/(float(band_[1])-float(band_[0])), 0., 1.))
                rail_ = w_ > .99  # the coarse cloth keeps 1.5 cm off the branch: the fully locked ones
                if (w_ > 0).any() and rail_.any():
                    self._hook_lock = (w_, rail_, u_)
                    print(f'hook lock: {self.g.name} {int((w_ > .99).sum())} coarse vertices fully, '
                          f'{int((w_ > 0).sum())} in all, motion from {int(rail_.sum())}', flush=True)
        if self._hook_lock is None:
            return x
        x = np.asarray(x, float)
        if np.array_equal(x, self.x0):
            return x
        w_, rail_, u_ = self._hook_lock
        m_ = (x[rail_]-self.x0[rail_]).mean(0)
        along_ = float(m_@u_)
        m_ = m_+(max(along_, 0.)-along_)*u_
        target_ = self.x0+m_
        res_ = float(np.average(np.linalg.norm(x-target_, axis=1), weights=w_))
        hold_ = float(np.clip(1.-(t-free_at)/.3, 0., 1.)) if t > free_at else 1.
        k_ = smoothstep(hold_)*(1.-smoothstep(float(np.clip((res_-.015)/.015, 0., 1.))))
        if os.environ.get("HB_HOOK_LOCK_DEBUG"):
            print(f"hook lock t={t:.2f} k={k_:.2f} res={res_*100:.1f} cm along={along_*100:+.1f} cm m={np.round(m_*100, 1)}", flush=True)
        if k_ <= 0.:
            return x
        return x+(k_*w_)[:, None]*(target_-x)

    def hook_cap_weights(self):
        """HB_HOOK_CAP (default unset = None): JSON {garment: [full, none]} in metres. Display only: per
        fit cell (prim) its weight, 1 for the cells whose rest centre lies within `full` of the garment's hook (the
        branch prolonged 3 cm past the tip), fading to 0 at `none`. While the garment hangs these cells are shown at
        their rest pose moved by the hook top's motion (hook_cap), not by their own fit to the cloth: the real collar
        stays wrapped round the hook tip until the lift (B7 green: the fit cells follow 4-7 cm coarse triangles whose
        far corners the grasp pulls, and the displayed collar left the tip while the cloth still covered it)."""
        if not hasattr(self, '_hook_cap'):
            self._hook_cap = None
            raw_ = os.environ.get('HB_HOOK_CAP', '').strip()
            band_ = json.loads(raw_).get(self.g.name) if raw_ else None
            if band_:
                import eai_cloth_runtime as ecr
                es_, _ = ecr._package()
                scene_ = es_.EkrarScene()
                names_ = [g_.name for g_ in scene_.make_garments(None)]
                h_ = scene_.hooks[names_.index(self.g.name)]
                a_ = np.asarray(h_['start'], float)@self.R.T+self.T
                b_ = np.asarray(h_['end'], float)@self.R.T+self.T
                len_ = float(np.linalg.norm(b_-a_))
                u_ = (b_-a_)/len_

                def dist_(p_):
                    s_ = np.clip((p_-a_)@u_, 0., len_+.03)
                    return np.linalg.norm(p_-(a_+s_[:, None]*u_), axis=1)
                pw_ = 1.-smoothstep(np.clip((dist_(np.asarray(self.part_c_src, float))-float(band_[0]))
                                            / (float(band_[1])-float(band_[0])), 0., 1.))
                car_ = dist_(self.x0) < .035  # the coarse cloth keeps 1.5 cm off the branch: its top round the hook
                if (pw_ > 0).any() and car_.any():
                    self._hook_cap = (pw_, car_, u_)
                    print(f'hook cap: {self.g.name} {int((pw_ > .99).sum())} cells fully, {int((pw_ > 0).sum())} in all, '
                          f'top motion from {int(car_.sum())} coarse vertices', flush=True)
        return None if self._hook_cap is None else self._hook_cap[0]

    def hook_cap(self, x, t, free_at):
        """HB_HOOK_CAP's weight and offset at this frame: (a, m) or None when off. m is the hook top's motion (mean
        motion of the coarse vertices round the hook at the start, its slide along the branch never back past the
        hung rest, HookSupport's rail rule); a fades out over 0.3 s once the garment is off the hook and while those
        vertices crumple 1.5-3 cm (mean) off that rigid motion (the lift)."""
        if self.hook_cap_weights() is None:
            return None
        x = np.asarray(x, float)
        _, car_, u_ = self._hook_cap
        m_ = (x[car_]-self.x0[car_]).mean(0)
        along_ = float(m_@u_)
        m_ = m_+(max(along_, 0.)-along_)*u_
        res_ = float(np.linalg.norm(x[car_]-self.x0[car_]-m_, axis=1).mean())
        hold_ = float(np.clip(1.-(t-free_at)/.3, 0., 1.)) if t > free_at else 1.
        a_ = smoothstep(hold_)*(1.-smoothstep(float(np.clip((res_-.015)/.015, 0., 1.))))
        if os.environ.get('HB_HOOK_LOCK_DEBUG'):
            print(f'hook cap t={t:.2f} a={a_:.2f} res={res_*100:.1f} cm along={along_*100:+.1f} cm', flush=True)
        return a_, m_

    def matrices(self, x, t, free_at, hands, body=None):
        """Row-vector world matrices of this garment's prims (fit cells) for coarse positions x at time t; `hands`: per
        hand at this frame its hulls (HandHulls.world), hull vertices (HandHulls.world_vertices) and palm (mean hull
        centre)."""
        from eai_route_walk_render import (DENT_CELL_CLEARANCE_M, DENT_CELL_REACH_M, DENT_RAMP_FRAMES, cell_fits,
                                           cell_plane, column_scale, footprint_scale, hand_hit)
        from scipy.spatial import cKDTree
        import eai_cloth_runtime as ecr
        x = self.hook_lock(x, t, free_at)  # HB_HOOK_LOCK (default off)
        n_v, n_p = len(self.x0), len(self.parts)
        if np.array_equal(x, self.x0):  # not moved (frozen, not yet woken): first-frame placement
            rot, shift = np.broadcast_to(np.eye(3), (n_v, 3, 3)), np.zeros((n_v, 3))
            prot, pshift = np.broadcast_to(np.eye(3), (n_p, 3, 3)), np.zeros((n_p, 3))
        else:
            dst = self.bound(x, t, free_at)[0]
            c_dst = self.mean(dst)
            cross = np.zeros((n_v, 3, 3))
            np.add.at(cross, self.cid, np.einsum('ni,nj->nij', self.src-self.c_src[self.cid], dst-c_dst[self.cid]))
            U, _, Wt = np.linalg.svd(cross)
            Wt[np.linalg.det(np.transpose(Wt, (0, 2, 1))@np.transpose(U, (0, 2, 1))) < 0, 2] *= -1
            rot = np.transpose(Wt, (0, 2, 1))@np.transpose(U, (0, 2, 1))
            mode_, reg_, range_ = self.chunk_fit
            if mode_ == 'affine':  # the regularized affine section fit (CHUNK_FIT); `rot` is then the chunk's linear map
                A = (np.transpose(cross, (0, 2, 1))+reg_*rot)@self.fit_inv
                u_, s_, vh_ = np.linalg.svd(A)
                rot = (u_*np.clip(s_, *range_)[:, None, :])@vh_
            rot[self.count < 3] = np.eye(3)
            shift = c_dst-np.einsum('vij,vj->vi', rot, self.c_src)
            prot, pshift = cell_fits(self.src, dst, self.part_of, self.part_c_src, self.part_count, rot, self.part_chunk,
                                     self.part_fit_inv, mode_)  # each cell's own fit, pulled towards its chunk's
        cap_ = self.hook_cap(x, t, free_at)  # HB_HOOK_CAP (default off): the cells round the hook at rest + top motion
        if cap_ is not None:
            a_ = cap_[0]*self._hook_cap[0]
            prot = np.asarray(prot)*(1.-a_)[:, None, None]+np.eye(3)*a_[:, None, None]
            pshift = np.asarray(pshift)*(1.-a_)[:, None]+a_[:, None]*cap_[1]
        if self.dent is not None:
            min_scale, clearance = self.dent['min_scale'], max(self.dent['clearance'], DENT_CELL_CLEARANCE_M)
            raw = {v: np.ones(len(c)) for v, c in self.cells.items()}
            trees = {}
            centres = np.einsum('vij,vj->vi', rot, self.c_src)+shift
            # per hand, the chunks within 0.3 m of its palm whose splats' bounding sphere comes within DENT_CELL_REACH_M
            # of one of its hulls' spheres (hand_hit's own sphere test, on all the chunk's splats: a chunk left out here
            # cannot be hit); only those hands' hulls and points are tested (testing every hull of both hands
            # doubled the frame's dent time)
            near = np.array([(np.linalg.norm(centres-palm, axis=1) < .3) & (np.min(np.linalg.norm(
                centres[:, None]-np.array([c for _, c, _ in hulls])[None], axis=2)-np.array([r for _, _, r in hulls])[None],
                axis=1) < self.reach+DENT_CELL_REACH_M) for hulls, _, palm in hands])
            for v in np.flatnonzero(near.any(0)):
                sel = self.members.get(v)
                if sel is None:
                    continue
                which = tuple(np.flatnonzero(near[:, v]))
                hulls = [hull for h in which for hull in hands[h][0]]
                sel = sel[self.weight[sel] >= self.dent['min_opacity']]
                if not len(sel) or not hand_hit(np.einsum('nij,nj->ni', prot[self.part_of[sel]], self.src[sel])
                                                + pshift[self.part_of[sel]], hulls, DENT_CELL_REACH_M):
                    continue
                hand_points = hands[which[0]][1] if len(which) == 1 else np.concatenate([hands[h][1] for h in which])
                for i_, (rows, tri, bary) in enumerate(self.cells[v]):
                    idx = self.members[v][rows]
                    idx = idx[self.weight[idx] >= self.dent['min_opacity']]
                    if not len(idx):
                        continue
                    k = self.part_index[v][i_]
                    foot, normal = cell_plane(x, self.faces[tri], bary, prot[k]@self.n0[v])
                    w_ = self.src[idx]@prot[k].T+pshift[k]
                    offs = (w_-foot)@normal
                    column = column_scale(w_, offs, normal, hulls, clearance, min_scale)
                    # footprint_scale (the frame's slowest part) only where it can lower the result: not once the column
                    # is at the least scale, nor when every hand point is further than self.footprint_reach from the
                    # cell's foot points (then at least DENT_CELL_SPREAD_M across the cloth, where it returns 1)
                    if which not in trees:
                        trees[which] = cKDTree(hand_points)
                    far = trees[which].query(w_-offs[:, None]*normal, distance_upper_bound=self.footprint_reach)[0].min() \
                        >= self.footprint_reach
                    raw[v][i_] = column if column <= min_scale or far else \
                        min(column, footprint_scale(w_, offs, normal, hand_points, min_scale))
            for v, r in raw.items():  # causal fade: pressed at once, restored over DENT_RAMP_FRAMES after a contact
                self.press[v] = np.maximum(np.minimum(r, self.press[v]+1./(DENT_RAMP_FRAMES+1)), min_scale)
        out = np.empty((len(self.paths), 4, 4))
        for k, (v, i_) in enumerate(self.parts):
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = prot[k], pshift[k]
            s = 1. if self.dent is None else float(self.press[v][i_])
            if s < 1:  # scale (1-s) out of the simulated cloth's plane under the cell, after the cell's pose
                rows, tri, bary = self.cells[v][i_]
                foot, nn = cell_plane(x, self.faces[tri], bary, prot[k]@self.n0[v])
                A = np.eye(3)-(1.-s)*np.outer(nn, nn)
                m[:3, :3], m[:3, 3] = A@prot[k], A@pshift[k]+(1.-s)*float(nn@foot)*nn
            out[k] = m.T
        # the bundle's splats kept off the stand's tubes, part by part (rows: world = src @ out[:3, :3] + out[3, :3])
        self.tube_shift(out)
        # then off the bag wall (frozen: src is placed), and again off the tubes, then the wall: the wall's push put
        # parts hanging over the rim back into its frames, and onto a stand leg the hamper was pushed against
        frozen = np.array_equal(x, self.x0)
        for cycle in range(ecr.DISPLAY_PROP_CYCLES if self.hamper is not None else 0):
            if cycle:
                self.tube_shift(out)
            if not frozen:
                placed = np.einsum('ni,nij->nj', self.src[self.tube_rows], out[self.tube_part, :3, :3])+out[self.tube_part, 3, :3]
                out[:, 3, :3] += ecr.display_part_bag(placed, self.tube_part, len(out),
                                                      np.asarray(x, float)[self.part_chunk], self.hamper)
        # then out of the robot's hulls, last: run before the wall's cycles, these moved parts back into the palm
        hulls = body if body is not None else [hull for h in hands for hull in h[0]] if hands else []  # every link
        for _ in range(ecr.DISPLAY_HAND_ROUNDS if hulls else 0):  # out of the hands' hulls (ecr.display_part_hands)
            placed = np.einsum('ni,nij->nj', self.src[self.tube_rows], out[self.tube_part, :3, :3])+out[self.tube_part, 3, :3]
            out[:, 3, :3] += ecr.display_part_hands(placed, self.tube_part, len(out), hulls)
        # then the parts still in a hull or a tube shrunk onto their cloth foot (ecr.display_part_shrink)
        placed = np.einsum('ni,nij->nj', self.src[self.tube_rows], out[self.tube_part, :3, :3])+out[self.tube_part, 3, :3]
        for k, (scale, foot) in ecr.display_part_shrink(placed, self.tube_part, self.part_feet(x), hulls,
                                                        self.tubes).items():
            out[k, :3, :3] *= scale
            out[k, 3, :3] = foot+scale*(out[k, 3, :3]-foot)
        # then the pushes once more: a part shrunk to the least scale still in a hull (a speck up to 6 mm across, or
        # wedged between the palm and a finger) is small enough to leave (not where it would put a splat into a tube)
        for _ in range(ecr.DISPLAY_HAND_ROUNDS if hulls else 0):
            placed = np.einsum('ni,nij->nj', self.src[self.tube_rows], out[self.tube_part, :3, :3])+out[self.tube_part, 3, :3]
            shift = ecr.display_part_hands(placed, self.tube_part, len(out), hulls)
            moved = np.flatnonzero(np.einsum('ni,ni->n', shift, shift) > 0)
            into = ecr.inside_tubes(placed+shift[self.tube_part], self.tubes)
            shift[np.intersect1d(moved, self.tube_part[into])] = 0.
            out[:, 3, :3] += shift
        return out

    def tube_shift(self, out):
        """The parts kept off the stand's tubes, the hooks and the hamper's frames (ecr.display_part_shift), in place."""
        import eai_cloth_runtime as ecr
        for _ in range(ecr.DISPLAY_SHIFT_ROUNDS):
            placed = np.einsum('ni,nij->nj', self.src[self.tube_rows], out[self.tube_part, :3, :3])+out[self.tube_part, 3, :3]
            out[:, 3, :3] += ecr.display_part_shift(placed, self.sigma[self.tube_rows], self.tube_part, len(out),
                                                    self.tubes)

    def move_props(self, stand_move, hamper_move):
        """The display's tubes and bag after the props' rigid motion since the first frame (ecr.prop_move maps): the
        corrections follow the visible stand and hamper (ecr.display_props_at)."""
        import eai_cloth_runtime as ecr
        tubes, hamper, n_stand = self.base_props
        self.tubes, self.hamper = ecr.display_props_at(tubes, n_stand, hamper, stand_move, hamper_move)
        self.fit.move_props(stand_move, hamper_move)

    def part_feet(self, x):
        """Per prim (fit cell) its foot on the simulated cloth `x`: its cell's binding point (the dent's cell plane), or
        its chunk's vertex."""
        x = np.asarray(x, float)
        feet = x[self.part_chunk].copy()
        for k, (v, i_) in enumerate(self.parts):
            _, tri, bary = self.cells[v][i_]
            if tri is not None:
                feet[k] = np.asarray(bary, float)@x[self.faces[tri]]
        return feet

    def pressed_cells(self):
        return 0 if self.dent is None else int(sum((p < 1).sum() for p in self.press.values()))


def robot_visual_layer(robot):
    """The robot's visual meshes (attach_mjcf_visuals under /World/G1) as a binary layer, written once per robot model
    and visual code under cache/: inline in each run's text stage they were 160 of its 172 MB, rewritten and parsed
    again at every renderer start. Returns the layer's path."""
    import hashlib
    import inspect
    from pxr import Usd, UsdGeom
    from humanoid_newton.rendering import mjcf_visuals
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    key = hashlib.sha1(inspect.getsource(mjcf_visuals).encode())
    key.update(robot.names)
    for name in sorted(dir(robot)):
        if name.startswith(('mesh_', 'geom_', 'mat_', 'tex_', 'body_')):
            value = getattr(robot, name)
            if isinstance(value, np.ndarray):
                key.update(name.encode()+np.ascontiguousarray(value).tobytes())
    out = REPO_ROOT/'cache/eai_live_cameras'/f'robot_visuals_{key.hexdigest()[:16]}.usdc'
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem+f'.{os.getpid()}.tmp.usdc')
        stage = Usd.Stage.CreateNew(str(tmp))
        UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
        mjcf_visuals.attach_mjcf_visuals(stage, '/World/G1', robot)
        stage.GetRootLayer().Save()
        del stage
        os.replace(tmp, out)
    return str(out)


class LiveRobotCameras:
    """The renderer and its bound transforms. `init`: metadata.json content (body_labels, scene, robot_mjcf), the
    first frame (body_q, cloth positions, time), the coarse garment arrays (cloth_states.npz layout) and options."""

    def __init__(self, directory, meta, first, coarse_arrays, ranges, *, hand_dent=.003, hand_dent_min_opacity=.05,
                 dent_garments=DENT_GARMENTS, gpu=True, views=None, cloth_display='splats', steps_per_frame=1):
        import mujoco
        import newton
        import ovrtx
        from pxr import Gf, Sdf, Usd, UsdGeom
        from humanoid_newton.engine.scene_builder import AssetSceneBuilder
        from humanoid_newton.rendering.splat_render import MODE, SAMPLES_PER_STEP, apply_splat_render_profile
        from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, build_project_scene
        from humanoid_newton.runtime.project_scene import author_scene_lighting
        import eai_cloth_runtime as ecr
        import garment_coarse
        from eai_route_walk_render import CLOTH_COLOURS, HandHulls
        from eai_start_pose_views import APERTURE, FOCAL, RESOLUTION
        from gs_lab_collision_floor import Manager
        from gs_lab_fridge import read_config
        from render_gs_first_frame import add_product
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps_per_frame = steps_per_frame  # renderer steps per frame after the first (sparse frames: a few)
        labels = meta['body_labels']
        index = {label: i for i, label in enumerate(labels)}
        body_q = np.asarray(first['body_q'], float)
        config = read_config(meta['scene']['id'])
        if meta.get('task_layout'):
            from humanoid_newton.runtime.project_catalog import load_household_task
            from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
            config = apply_task_scene_layout(config, load_household_task(meta['task_layout']))
        elif meta['scene'].get('instances'):  # a run composed in memory (eai_real_replay.py --cloth): its recorded
            # instances, with the current config's lighting
            config = dict(config, instances=meta['scene']['instances'])
        path = self.directory/'live_cameras.usdc'  # binary: the text stage took 172 MB per run
        layer_path = self.directory/'live_cloth_splats.usdc'
        for p_ in (path, layer_path):
            p_.unlink(missing_ok=True)
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
        scene = AssetSceneBuilder(Manager(), stage)
        scene.builder.begin_world(); build_project_scene(scene, config); scene.builder.end_world()
        scene_labels = scene.builder.body_label
        model = scene.builder.finalize(device='cpu')
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        static = dict(zip(scene_labels, state.body_q.numpy()))
        world = lambda label: row_matrices([body_q[index[label]] if label in index else static[label]])[0]
        moving = []
        for label in scene_labels:  # authored at the first frame; moving bodies are bound below
            parent = label.rsplit('/', 1)[0]
            while parent and parent not in static:
                parent = parent.rsplit('/', 1)[0]
            local = world(label)@(np.linalg.inv(world(parent)) if parent else np.eye(4))
            op = UsdGeom.Xformable(stage.GetPrimAtPath(label))
            op.ClearXformOpOrder()
            op.AddTransformOp(opSuffix='native_pose').Set(Gf.Matrix4d(local.tolist()))
            if label in index:
                moving.append(label)
        robot = mujoco.MjModel.from_xml_path(str(REPO_ROOT/meta['robot_mjcf']))
        stage.GetRootLayer().subLayerPaths.append(robot_visual_layer(robot))
        by_name = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(labels) if '/g1/' in label}
        self.robot_paths, self.robot_rows = [], []
        for body in range(1, robot.nbody):
            name = robot.body(body).name
            UsdGeom.Xformable(stage.GetPrimAtPath(f'/World/G1/{name}')).AddTransformOp().Set(
                Gf.Matrix4d(row_matrices([body_q[by_name[name]]])[0].tolist()))
            self.robot_paths.append(f'/World/G1/{name}')
            self.robot_rows.append(by_name[name])
        self.torso_row = by_name['torso_link']
        self.prop_paths, self.prop_rows = moving, [index[label] for label in moving]
        self.labels, self.first_q = labels, body_q  # the display's props follow their bodies from here (move_props)
        # garments: the stand's rigid garment splats hidden; per garment the live chunks (static fields, moving Xforms)
        for prim in list(stage.Traverse()):
            if prim.GetName() in CLOTH_COLOURS and '/objects/ekrar_hanging_clothes/' in str(prim.GetPath()):
                UsdGeom.Imageable(prim).MakeInvisible()
        ekrar_scene, _ = ecr._package()
        garments = ekrar_scene.EkrarScene().make_garments(None)
        (stand,) = [i for i in config['instances'] if i['name'] == ecr.STAND]
        from scipy.spatial.transform import Rotation
        stand_rt = ecr.stand_frame(stand)
        display = Usd.Stage.Open(str(asset_file('object:project:eai_ekrar_hanging_clothes_001', 'newton_usd')))
        import garment_display_colour; garment_display_colour.apply(display)  # default off (HB_GARMENT_COLOUR)
        layer = Sdf.Layer.CreateNew(str(layer_path))
        layer.timeCodesPerSecond = layer.framesPerSecond = stage.GetRootLayer().timeCodesPerSecond
        out = Usd.Stage.Open(layer)
        for p_ in ('/World', '/World/ClothSplats'):
            UsdGeom.Xform.Define(out, p_)
        from eai_route_walk_render import DENT_CELL_MIN_SCALE
        dent = None if hand_dent <= 0 or cloth_display == 'linen' else dict(clearance=hand_dent, min_opacity=hand_dent_min_opacity,
                                                min_scale=DENT_CELL_MIN_SCALE, garments=tuple(dent_garments))
        self.hands = None if dent is None else [HandHulls(REPO_ROOT/meta['robot_mjcf'], by_name, prefix) for prefix in DENT_HANDS]
        from eai_route_walk_render import DISPLAY_BODY_HULL_VERTICES
        self.body = HandHulls(REPO_ROOT/meta['robot_mjcf'], by_name, '', max_vertices=DISPLAY_BODY_HULL_VERTICES)  # every link
        settled = np.load(ecr.SETTLED)['positions'].astype(float)
        self.ranges = [tuple(map(int, r)) for r in ranges]
        self.garments, settled_from = [], 0
        x_first = np.asarray(first['cloth'], float)
        self.linen = []  # cloth_display 'linen': (mesh path, LinenDisplay) per garment; points and normals written per frame
        if cloth_display == 'linen':
            from cloth_linen_display import LinenDisplay, define_mesh, linen_material
            from pxr import Vt
            for k, (g, (a, b)) in enumerate(zip(garments, self.ranges)):
                linen = LinenDisplay(np.asarray(coarse_arrays[f'faces{k}']), x_first[a:b])
                mesh = define_mesh(stage, f'/World/Cloth/{g.name}', linen,
                                   linen_material(stage, f'/World/Cloth/Looks/{g.name}', g.name))
                x = linen.points(x_first[a:b])
                mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(x.astype(np.float32)))
                mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(linen.normals(x).astype(np.float32)))
                self.linen.append((str(mesh.GetPath()), linen))
        for k, (g, (a, b)) in enumerate(zip(garments, self.ranges)):
            if self.linen:
                break
            coarse = garment_coarse.CoarseGarment(*(np.asarray(coarse_arrays[f'{name}{k}']) for name in COARSE_FIELDS))
            self.garments.append(LiveGarmentSplats(out, g, coarse, np.asarray(coarse_arrays[f'faces{k}']), x_first[a:b],
                                                   float(first['time_s']), stand_rt,
                                                   settled[settled_from:settled_from+len(g.v)], display, dent,
                                                   ecr.display_hamper(config)))
            settled_from += len(g.v)
        # the garment prim matrices on the GPU (garment_splats_gpu: the same algorithms in float64, one CUDA graph per
        # frame); gpu=False keeps LiveGarmentSplats.matrices on the CPU (reference, 190-470 ms a frame)
        self.gpu_splats = self._chunk_view = None
        if gpu and self.garments:  # linen display: no garment splats
            import warp as wp
            from garment_splats_gpu import GpuGarmentSplats
            self.gpu_splats = GpuGarmentSplats(self.garments, self.hands, body=self.body)
            out = self.gpu_splats.out
            self._chunk_view = wp.array(ptr=out.ptr, dtype=wp.float64, shape=(out.shape[0], 4, 4), device=out.device,
                                        copy=False)
        layer.Save()
        stage.GetRootLayer().subLayerPaths.append(str(layer_path.resolve()))
        author_scene_lighting(stage, config)
        self.camera_paths, self.products = [], []
        for mount, pose in zip(MOUNTS, camera_poses(body_q[self.torso_row])):
            camera = UsdGeom.Camera.Define(stage, f'/World/RobotCameras/{mount}_camera')
            camera.AddTransformOp().Set(Gf.Matrix4d(row_matrices([pose])[0].tolist()))
            camera.CreateFocalLengthAttr(FOCAL)
            camera.CreateHorizontalApertureAttr(APERTURE[0]); camera.CreateVerticalApertureAttr(APERTURE[1])
            camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 1000))
            self.camera_paths.append(str(camera.GetPath()))
            self.products.append(str(add_product(stage, f'/Render/Product_{mount}', camera, RESOLUTION, SAMPLES_PER_STEP,
                                                 MODE)))
        # optional fixed world cameras for reviewing a run (name -> eye, target; 640x480, the offline views' 16 mm lens)
        from render_gs_first_frame import add_camera
        self.names = list(MOUNTS)
        for name, (eye, target) in (views or {}).items():
            camera = add_camera(stage, f'/World/ReviewCameras/{name}', eye, target, 16., vertical_aperture=27.)
            self.products.append(str(add_product(stage, f'/Render/Product_view_{name}', camera, RESOLUTION,
                                                 SAMPLES_PER_STEP, MODE)))
            self.names.append(name)
        apply_splat_render_profile(stage, self.products)
        from humanoid_newton.rendering.scene_appearance import apply_scene_appearance
        apply_scene_appearance(stage, meta.get('scene_appearance'), self.directory)
        stage.GetRootLayer().Save()
        self.chunk_paths = [p_ for g in self.garments for p_ in g.paths]
        self.renderer, self.bindings = None, []
        self.frames = 0
        try:
            self.renderer = ovrtx.Renderer(ovrtx.RendererConfig(
                log_file_path=str(self.directory/'live_cameras_ovrtx.log'), read_gpu_transforms=False,
                keep_system_alive=True, suppress_deprecation_warnings=True,
                texture_streaming_mode=ovrtx.TextureStreamingMode.SYNCHRONOUS))
            self.renderer.open_usd(str(path))
            self.groups = [self.robot_paths, self.prop_paths, self.chunk_paths, self.camera_paths]
            for paths in self.groups:
                if not paths:
                    self.bindings.append(None)
                    continue
                self.renderer.write_attribute(paths, 'omni:resetXformStack', np.ones(len(paths), dtype=np.bool_))
                binding = self.renderer.bind_attribute(paths, 'omni:xform', semantic=ovrtx.Semantic.XFORM_MAT4x4,
                                                       prim_mode=ovrtx.PrimMode.EXISTING_ONLY)
                if binding is None:
                    raise RuntimeError('OVRTX transform binding failed')
                self.bindings.append(binding)
        except BaseException:
            self.close()
            raise

    def _write(self, frame):
        import eai_cloth_runtime as ecr
        body_q = np.asarray(frame['body_q'], float)
        x = np.asarray(frame['cloth'], float)
        props = ecr.prop_moves(self.labels, body_q, self.first_q)
        if self.gpu_splats is not None:
            self.gpu_splats.frame(body_q, [x[a:b] for a, b in self.ranges], float(frame['time_s']),
                                  [float(v) for v in frame['free_at']], props)
            chunks = self._chunk_view
        else:
            hands = None
            if self.hands is not None:
                hands = []
                for h in self.hands:
                    hulls = h.world(lambda body: body_q[body])
                    hands.append((hulls, h.world_vertices(lambda body: body_q[body]), np.mean([c for _, c, _ in hulls], 0)))
            body = self.body.world(lambda b: body_q[b])
            for g in self.garments:
                g.move_props(*props)
            chunks = [g.matrices(x[a:b], float(frame['time_s']), float(free_at), hands, body)
                      for g, (a, b), free_at in zip(self.garments, self.ranges, frame['free_at'])]
            chunks = self._chunk_matrices = np.concatenate(chunks) if chunks else None
        if self.linen:
            points = [linen.points(x[a:b]).astype(np.float32) for (_, linen), (a, b) in zip(self.linen, self.ranges)]
            paths = [path for path, _ in self.linen]
            self.renderer.write_array_attribute(paths, 'points', points)
            self.renderer.write_array_attribute(paths, 'normals', [linen.normals(p_).astype(np.float32)
                                                                   for (_, linen), p_ in zip(self.linen, points)])
        values = [row_matrices(body_q[self.robot_rows]), row_matrices(body_q[self.prop_rows]) if self.prop_rows else None,
                  chunks, row_matrices(camera_poses(body_q[self.torso_row]))]
        for binding, value in zip(self.bindings, values):
            if binding is None:
                continue
            if value is self._chunk_view:  # device memory, ready on the garment stream; read by this frame's step
                import ovrtx
                binding.write(value, data_access=ovrtx.DataAccess.ASYNC, cuda_stream=self.gpu_splats.stream.cuda_stream)
            else:
                binding.write(np.ascontiguousarray(value, dtype=np.float64))

    @property
    def chunk_matrices(self):
        """This frame's garment prim matrices (prims, 4, 4), row vectors, on the host."""
        if self.gpu_splats is not None:
            return self._chunk_view.numpy()
        return self._chunk_matrices

    def render(self, frame):
        """One frame -> {'head': HxWx3 uint8, 'chest': ...}; the first frame is stepped 1+WARMUP_FRAMES times, later
        ones steps_per_frame times."""
        from humanoid_newton.rendering.render_vars import render_var
        import ovrtx
        from humanoid_newton.rendering.splat_render import WARMUP_FRAMES
        steps = 1+WARMUP_FRAMES if self.frames == 0 else self.steps_per_frame
        for _ in range(steps):
            self._write(frame)
            results = self.renderer.step(set(self.products), STEP_DELTA_S)
        images = {}
        for mount, product in zip(self.names, self.products):
            for result in results[product].frames[:1]:
                mapped = render_var(result, 'LdrColor').map(device=ovrtx.Device.CPU)
                view = np.from_dlpack(mapped)
                pixels = view.copy()
                if pixels.dtype == np.uint32:  # packed RGBA8
                    pixels = pixels.view(np.uint8).reshape(*pixels.shape, 4)
                images[mount] = np.clip(pixels[..., :3], 0, 255).astype(np.uint8)
                del view
                mapped.unmap()
                del mapped
        del results
        self.frames += 1
        return images

    def close(self):
        for binding in self.bindings:
            if binding is not None:
                binding.unbind()
        self.bindings = []
        if self.renderer is not None:
            self.renderer.destroy()
            self.renderer = None


def _worker(directory, init, frames, results):
    try:
        cameras = LiveRobotCameras(directory, **init)
        results.put(('ready', None, None))
        while True:
            frame = frames.get()
            if frame is None:
                break
            started = time.perf_counter()
            images = cameras.render(frame)
            results.put(('frame', frame['index'], dict(images=images, seconds=time.perf_counter()-started)))
        cameras.close()
    except BaseException:
        results.put(('error', None, traceback.format_exc()))


class RobotCameraProcess:
    """The live renderer in a spawned child: submit frames in order (non-blocking), collect images by frame index."""

    def __init__(self, directory, init, timeout_s=600.):
        context = mp.get_context('spawn')
        self.frames, self.results = context.Queue(), context.Queue()
        self.process = context.Process(target=_worker, args=(str(directory), init, self.frames, self.results),
                                       daemon=True)
        self.process.start()
        self.done, self.pending, self.render_seconds = {}, set(), []
        kind, _, payload = self._get(timeout_s)
        if kind != 'ready':
            raise RuntimeError(f'live camera renderer failed to start:\n{payload}')

    def _get(self, timeout_s):
        deadline = time.monotonic()+timeout_s
        while True:
            try:
                return self.results.get(timeout=1.)
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError(f'live camera renderer exited ({self.process.exitcode})')
                if time.monotonic() > deadline:
                    raise TimeoutError('live camera renderer timed out')

    def submit(self, frame):
        self.pending.add(frame['index'])
        self.frames.put(frame)

    def wait(self, index, timeout_s=300.):
        """Images of frame `index` (it and every earlier submitted frame rendered first)."""
        while index not in self.done:
            kind, k, payload = self._get(timeout_s)
            if kind == 'error':
                raise RuntimeError(f'live camera renderer failed:\n{payload}')
            self.pending.discard(k)
            self.done[k] = payload['images']
            self.render_seconds.append(payload['seconds'])
        return self.done[index]

    def forget_before(self, index):
        for k in [k for k in self.done if k < index]:
            del self.done[k]

    def close(self):
        if self.process.is_alive():
            self.frames.put(None)
            self.process.join(timeout=60)
        if self.process.is_alive():
            self.process.terminate()


def replay_frames(run):
    """Every frame of a recorded run (eai_clothes_pick*.py layout) in the live renderer's format."""
    rows = [json.loads(line) for line in (run/'states.jsonl').open()]
    cloth = np.load(run/'cloth_states.npz')
    result = json.loads((run/'result.json').read_text())
    names = [str(n) for n in cloth['names']]
    free_at = [next((e['time_s'] for e in result.get('cloth_events', []) if e['garment'] == n and e['state'] == 'free'),
                    np.inf) for n in names]
    t = cloth['time_s']
    out = []
    for i, row in enumerate(rows):
        f = int(np.clip(np.searchsorted(t, row['sim_time']), 0, len(t)-1))
        out.append(dict(index=i, time_s=row['sim_time'], body_q=row['body_q'], cloth=cloth['positions'][f],
                        free_at=free_at))
    coarse = {f'{name}{k}': cloth[f'{name}{k}'] for k in range(len(names)) for name in COARSE_FIELDS}
    return out, coarse, cloth['ranges']


def main():
    p = argparse.ArgumentParser(description='Validate live robot-camera frames against a recorded run\'s offline render')
    p.add_argument('run', type=Path)
    p.add_argument('--from-s', type=float, required=True)
    p.add_argument('--to-s', type=float, required=True)
    p.add_argument('--output', type=Path, help='default: <run>/live_camera_check')
    p.add_argument('--view', nargs=7, action='append', default=[], metavar=('NAME', 'EX', 'EY', 'EZ', 'TX', 'TY', 'TZ'),
                   help='a fixed world camera beside the robot cameras (review renders)')
    p.add_argument('--review', action='store_true', help='only the video (robot cameras and --view cameras side by '
                   'side): no comparison with the offline render, no recorded garment layer')
    p.add_argument('--affine-chunks', action='store_true', help='garment chunks by the bai branch\'s affine section fit '
                   'instead of the rigid best fit (CHUNK_FIT)')
    p.add_argument('--cpu', action='store_true', help='garment matrices on the CPU (LiveGarmentSplats.matrices) instead '
                   'of the GPU (garment_splats_gpu)')
    p.add_argument('--offline-video', type=Path, help='offline robot_cameras.mp4 to compare with (default: the run\'s); '
                   'one frame per states.jsonl row, or per row of the window when rendered with --window')
    args = p.parse_args()
    from PIL import Image
    output = args.output or args.run/'live_camera_check'
    output.mkdir(parents=True, exist_ok=False)
    if args.affine_chunks:
        global CHUNK_FIT
        CHUNK_FIT = 'affine'
    meta = json.loads((args.run/'metadata.json').read_text())
    every, coarse, ranges = replay_frames(args.run)
    frames = [f for f in every if args.from_s <= f['time_s'] <= args.to_s]
    started = time.perf_counter()
    # garment chunks from the first rendered frame, as the offline render assigns them
    views = {name: (tuple(map(float, v[:3])), tuple(map(float, v[3:]))) for name, *v in args.view}
    cameras = LiveRobotCameras(output, meta, frames[0], coarse, ranges, gpu=not args.cpu, views=views)
    print(f'renderer ready in {time.perf_counter()-started:.1f} s; {len(frames)} frames; garment prims '
          + ', '.join(f'{g.g.name} {len(g.paths)} ({len(g.chunks)} chunks)' for g in cameras.garments), flush=True)
    offline = None
    video = args.offline_video or args.run/'robot_cameras.mp4'
    if video.exists() and not args.review:  # offline robot_cameras.mp4: one frame per states.jsonl row, head | chest
        import subprocess
        w, h = 1280, 480
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                             capture_output=True, check=True).stdout
        offline = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    windowed = offline is not None and len(offline) == len(frames)  # rendered with --window over these rows
    from gear_sonic.utils.video import H264Writer
    fps = round((len(frames)-1)/(frames[-1]['time_s']-frames[0]['time_s']), 3) if len(frames) > 1 else 30.  # 30 (frame ticks) or 28.571 (35 ms runs)
    fps = 30. if abs(fps-30.) < .1 else fps  # the frame ticks' 30/35 ms steps average 30.00x over a run
    writer = H264Writer(output/'live_robot_cameras.mp4', fps, 640*len(cameras.names), 480)
    report, tiles, seconds, recorded = [], [], [], []
    for k, frame in enumerate(frames):
        t0 = time.perf_counter()
        images = cameras.render(frame)
        seconds.append(time.perf_counter()-t0)
        if not args.review:
            recorded.append(cameras.chunk_matrices.copy())
        live = np.concatenate([images[m] for m in cameras.names], axis=1)
        writer.write(live)
        row = dict(index=frame['index'], time_s=frame['time_s'], render_s=round(seconds[-1], 3),
                   pressed_cells=sum(g.pressed_cells() for g in cameras.garments))
        ref_index = k if windowed else frame['index']
        if offline is not None and ref_index < len(offline):
            ref = offline[ref_index]
            row['mae_head'] = round(float(np.abs(live[:, :640].astype(float)-ref[:, :640]).mean()), 2)
            row['mae_chest'] = round(float(np.abs(live[:, 640:].astype(float)-ref[:, 640:]).mean()), 2)
            pair = np.concatenate([live, ref], axis=0)
        else:
            pair = live
        report.append(row)
        print(json.dumps(row), flush=True)
        # HB_REVIEW_NO_PNG (default off): review renders skip the comparison PNGs (~95 MB a run)
        if (k % 15 == 0 or k == len(frames)-1) and not (args.review and __import__('os').environ.get('HB_REVIEW_NO_PNG')):
            Image.fromarray(pair).save(output/f'live_vs_offline_{frame["time_s"]:.2f}s.png')
            tiles.append(Image.fromarray(pair).resize((pair.shape[1]//2, pair.shape[0]//2)))
    cameras.close()
    writer.release()
    if args.review:
        (output/'report.json').write_text(json.dumps(dict(run=str(args.run), frames=report, views=views,
                                                          mean_render_s=float(np.mean(seconds[1:] or seconds))), indent=1))
        print(output/'live_robot_cameras.mp4', flush=True)
        return
    # the live garment display as offline time samples (code WARMUP_FRAMES + window row), with the run's recording
    # files beside it, so analysis written for the offline layer (clothes_tools/occlusion.py) reads it unchanged
    import shutil
    from pxr import Gf, Usd, UsdGeom
    from humanoid_newton.rendering.splat_render import WARMUP_FRAMES
    layer = Usd.Stage.Open(str(output/'live_cloth_splats.usdc'))
    for j, path in enumerate(cameras.chunk_paths):
        op = UsdGeom.Xformable(layer.GetPrimAtPath(path)).GetOrderedXformOps()[0]
        for i, matrices in enumerate(recorded):
            op.Set(Gf.Matrix4d(matrices[j].tolist()), Usd.TimeCode(WARMUP_FRAMES+i))
    layer.GetRootLayer().Export(str(output/'cloth_splats.usdc'))
    for name in ('states.jsonl', 'cloth_states.npz', 'metadata.json', 'result.json'):
        shutil.copy(args.run/name, output/name)
    (output/'report.json').write_text(json.dumps(dict(run=str(args.run), frames=report,
                                                      mean_render_s=float(np.mean(seconds[1:] or seconds))), indent=1))
    sheet = Image.new('RGB', (tiles[0].width*2, tiles[0].height*((len(tiles)+1)//2)))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % 2)*tile.width, (k//2)*tile.height))
    sheet.save(output/'sheet.png')
    print(output/'sheet.png', flush=True)


if __name__ == '__main__':
    main()
