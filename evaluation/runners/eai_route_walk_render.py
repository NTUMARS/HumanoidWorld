"""OVRTX video and contact sheet of an `eai_route_walk.py` run: the registered scene (background, fixed objects,
props) and the G1 at their recorded body poses, two fixed world cameras, project splat profile
(`humanoid_newton.rendering.splat_render`).

    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python \
        evaluation/runners/eai_route_walk_render.py results/outputs/<walk dir>

Outputs in the walk directory: render.usda, video.mp4, contact_sheet.png (one tile per 2 s, with stage, pelvis xy,
waypoint index and tilt).
"""
import argparse
import bisect
import json
from pathlib import Path
import time

import mujoco
import newton
import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from humanoid_newton.engine.scene_builder import AssetSceneBuilder
from humanoid_newton.rendering.mjcf_visuals import attach_mjcf_visuals
from humanoid_newton.rendering.splat_render import (MODE, SAMPLES_PER_STEP, apply_splat_render_profile,
                                                    frame_sequence, render_frames, render_still)
from humanoid_newton.runtime.project_catalog import REPO_ROOT, build_project_scene
from humanoid_newton.runtime.project_scene import author_scene_lighting
from gs_lab_collision_floor import Manager
from gs_lab_fridge import read_config
from render_gs_first_frame import add_camera, add_product

VIEWS = {  # eye, target
    'behind': ((-3.4, -3.0, 1.8), (-0.6, -3.3, 0.6)),
    'side': ((-0.9, -1.55, 2.0), (-0.8, -3.6, 0.5)),
}
CLOTHES_VIEW = ((-.9, 1., 2.), (-.25, 0., .75))  # eye, target relative to the stand; added for runs with cloth states
CUSHION_VIEWS = {  # runs with cushion states (task b12): the bed's edge, the walk round the sofa's west end, the slot
    'bed': ((-1.7, -2.8, 1.5), (-.6, -3.85, .6)),
    'route': ((-5.3, -3.4, 2.4), (-2.6, -1.6, .5)),
    'sofa': ((-1.75, -2.35, 1.45), (-2.9, -1.15, .6)),  # the slot from the front right (straight from the front the robot
    # standing at the slot hid it)
    'slot_west': ((-3.9, -.85, 1.55), (-2.85, -1.4, .6)),  # the slot from the north-west, nearer than the robot standing
    # at it: from the front right and from the west-south-west its body and arms hid the cushion
}
BINDING_STRIDE = 2  # garment splats: package binding on every 2nd moved frame, linear in between (about 0.5 cm at 30 fps)
# Garment chunk fit: a chunk's transform per frame is the package binding's regularized affine section fit
# (newton_clothes.Garment.deform: (H^T + reg R)(C + reg I)^-1, singular values clamped to the package's range) of its
# first-frame splats to the bound ones, not the rigid best fit: lifting the garment off the hook stretched it and rigid
# chunks parted by up to 26-34 mm (p99 14-19 mm), the cracks showing the darker splats behind as thin dark streaks;
# the affine fit leaves 3.5-13 mm (p99 1.3-4.7 mm). Default 'rigid' (as eai_robot_camera_live.py). The fit is per fit
# cell, pulled towards the chunk's fit (cell_fits, CELL_FIT_PRIOR_M2).
CHUNK_FIT, CHUNK_FIT_REG, CHUNK_FIT_RANGE = 'rigid', 1e-4, (.3, 1.65)
DISPLAY_BODY_HULL_VERTICES = 256  # the display's every-link hulls (HandHulls max_vertices): containing, fewer planes
DENT_HANDS = ('right_hand', 'left_hand')  # both hands, as the live cameras


def affine_chunks(cross, rot, fit_inv, reg=CHUNK_FIT_REG, clamp=CHUNK_FIT_RANGE):
    """Regularized affine fit per chunk from its cross moment `cross` (sum of first-frame offset x bound offset), its
    rigid fit `rot` and fit_inv = inv(first-frame second moment + reg I)."""
    a = (np.transpose(cross, (0, 2, 1))+reg*rot)@fit_inv
    u, s, vh = np.linalg.svd(a)
    return (u*np.clip(s, *clamp)[:, None, :])@vh


# Fit cells: every vertex chunk's splats are split into the hand dent's cells (dent_cells: DENT_CELL_M
# columns across the chunk's tangent plane, each side its own) and every cell takes its own fit (CHUNK_FIT) of its
# first-frame splats to the bound ones, pulled towards its chunk's fit as if each of its splats had a CELL_FIT_PRIOR_M2
# second moment following the chunk (cell_fits). A chunk's splats spread 4.7 cm (median, up to 12 cm) round their coarse
# vertex; once the hand gathered the lifted garment's top, one rigid transform per chunk left its splats up to 4.3 cm off
# the package binding, neighbouring chunks parted (450-470 splat pairs 1.2 cm apart moved more than 2 cm apart against 0-4
# in the binding) and the collar looked shredded with the darker splats behind
# showing through; per cell 44-80 such pairs, cells at most 3.5 cm off. Without the pull, cells of few or collinear splats
# turned up to 180 degrees from their chunk (p99 143); with it p99 41 degrees.
CELL_FIT_PRIOR_M2 = 1e-5


def cell_fits(src, dst, cell_of, c_src, count, chunk_lin, chunk_of_cell, fit_inv=None, mode=None):
    """Per fit cell its linear map and translation taking its first-frame splats `src` to the bound ones `dst`:
    `cell_of` per splat its cell, `c_src` / `count` per cell its first-frame mean and size, `chunk_lin` the chunks' linear
    maps (their fit this frame) and `chunk_of_cell` each cell's chunk. Rigid: the Kabsch fit of the cross moment plus
    CELL_FIT_PRIOR_M2 * count * chunk map^T (determinant fix); 'affine' (CHUNK_FIT): the regularized affine fit built on
    it, (H^T + reg R + mu L) fit_inv with fit_inv = inv(second moment + (reg + mu) I), mu = CELL_FIT_PRIOR_M2 * count,
    singular values clamped to CHUNK_FIT_RANGE."""
    mode = mode or CHUNK_FIT
    m = len(count)
    c_dst = np.stack([np.bincount(cell_of, dst[:, i], minlength=m) for i in range(3)], 1)/np.maximum(count, 1)[:, None]
    cross = np.zeros((m, 3, 3))
    np.add.at(cross, cell_of, np.einsum('ni,nj->nij', src-c_src[cell_of], dst-c_dst[cell_of]))
    mu = CELL_FIT_PRIOR_M2*np.asarray(count, float)
    prior = np.asarray(chunk_lin)[chunk_of_cell]
    U, _, Wt = np.linalg.svd(cross+mu[:, None, None]*np.transpose(prior, (0, 2, 1)))
    Wt[np.linalg.det(np.transpose(Wt, (0, 2, 1))@np.transpose(U, (0, 2, 1))) < 0, 2] *= -1
    lin = np.transpose(Wt, (0, 2, 1))@np.transpose(U, (0, 2, 1))
    if mode == 'affine':
        a = (np.transpose(cross, (0, 2, 1))+CHUNK_FIT_REG*lin+mu[:, None, None]*prior)@fit_inv
        u, s, vh = np.linalg.svd(a)
        lin = (u*np.clip(s, *CHUNK_FIT_RANGE)[:, None, :])@vh
    return lin, c_dst-np.einsum('cij,cj->ci', lin, c_src)


def cell_fit_inv(src, cell_of, c_src, count):
    """Per fit cell inv(second moment of its first-frame splats + (CHUNK_FIT_REG + CELL_FIT_PRIOR_M2 * count) I), the
    affine cell fit's normal matrix (cell_fits)."""
    css = np.zeros((len(count), 3, 3))
    np.add.at(css, cell_of, np.einsum('ni,nj->nij', src-c_src[cell_of], src-c_src[cell_of]))
    return np.linalg.inv(css+(CHUNK_FIT_REG+CELL_FIT_PRIOR_M2*np.asarray(count, float))[:, None, None]*np.eye(3))



def matrix(pose):
    m = Gf.Matrix4d().SetRotate(Gf.Quatd(float(pose[6]), *map(float, pose[3:6])))
    return m.SetTranslateOnly(Gf.Vec3d(*map(float, pose[:3])))


CLOTH_COLOURS = {'BlackLinen': (.045, .05, .065), 'GreenLinen': (.52, .74, .52)}
MARK_COLOURS = [(1., .05, .05), (1., .85, 0.), (0., .9, 1.), (1., 0., 1.), (.2, 1., .2)]  # red, yellow, cyan, magenta, green


def add_markers(stage, marks):
    """Small emissive spheres at world points (candidate grasp points in stills)."""
    for k, (name, x, y, z) in enumerate(marks):
        colour = Gf.Vec3f(*MARK_COLOURS[k % len(MARK_COLOURS)])
        material = UsdShade.Material.Define(stage, f'/World/Markers/Looks/{name}')
        shader = UsdShade.Shader.Define(stage, f'/World/Markers/Looks/{name}/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(colour)
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(colour)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        sphere = UsdGeom.Sphere.Define(stage, f'/World/Markers/{name}')
        sphere.CreateRadiusAttr(.025)
        sphere.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), float(z)))
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)


def add_cloth_meshes(stage, cloth, times, sequence):
    """Hide the stand's rigid garment splats and show the simulated garment meshes at the recorded positions."""
    for prim in list(stage.Traverse()):
        if prim.GetName() in CLOTH_COLOURS and '/objects/ekrar_hanging_clothes/' in str(prim.GetPath()):
            UsdGeom.Imageable(prim).MakeInvisible()
    t, q = cloth['time_s'], cloth['positions']
    frame_of = [int(np.clip(np.searchsorted(t, times[f]), 0, len(t)-1)) for f in sequence]
    for k, (name, (a, b)) in enumerate(zip([str(n) for n in cloth['names']], cloth['ranges'])):
        material = UsdShade.Material.Define(stage, f'/World/Cloth/Looks/{name}')
        shader = UsdShade.Shader.Define(stage, f'/World/Cloth/Looks/{name}/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*CLOTH_COLOURS[name]))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.9)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        mesh = UsdGeom.Mesh.Define(stage, f'/World/Cloth/{name}')
        f = cloth[f'faces{k}']  # coarse physics mesh
        mesh.CreateFaceVertexCountsAttr([3]*len(f)); mesh.CreateFaceVertexIndicesAttr(f.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        points = mesh.CreatePointsAttr()
        for code, frame in enumerate(frame_of):
            points.Set(Vt.Vec3fArray.FromNumpy(q[frame, a:b]), Usd.TimeCode(code))
        low, high = q[:, a:b].reshape(-1, 3).min(0), q[:, a:b].reshape(-1, 3).max(0)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))]))


def add_cloth_linen(stage, cloth, times, sequence):
    """Hide the stand's rigid garment splats; show each simulated garment as its linen display mesh
    (cloth_linen_display.py: one Loop subdivision of the physics mesh, tinted linen scan texture)."""
    from cloth_linen_display import LinenDisplay, define_mesh, linen_material
    for prim in list(stage.Traverse()):
        if prim.GetName() in CLOTH_COLOURS and '/objects/ekrar_hanging_clothes/' in str(prim.GetPath()):
            UsdGeom.Imageable(prim).MakeInvisible()
    t, q = cloth['time_s'], cloth['positions']
    frame_of = [int(np.clip(np.searchsorted(t, times[f]), 0, len(t)-1)) for f in sequence]
    for k, (name, (a, b)) in enumerate(zip([str(n) for n in cloth['names']], cloth['ranges'])):
        display = LinenDisplay(cloth[f'faces{k}'], q[0, a:b])
        mesh = define_mesh(stage, f'/World/Cloth/{name}', display,
                           linen_material(stage, f'/World/Cloth/Looks/{name}', name))
        points, normals = mesh.CreatePointsAttr(), mesh.CreateNormalsAttr()
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for code, frame in enumerate(frame_of):
            x = display.points(q[frame, a:b])
            points.Set(Vt.Vec3fArray.FromNumpy(x.astype(np.float32)), Usd.TimeCode(code))
            normals.Set(Vt.Vec3fArray.FromNumpy(display.normals(x).astype(np.float32)), Usd.TimeCode(code))
            low, high = np.minimum(low, x.min(0)), np.maximum(high, x.max(0))
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))]))


TOP_ANCHOR_M = (.10, .22)  # hanging garment's top shown at the package's settled hang: fully over the top 0.10 m, none
                           # below 0.22 m (the grasp band, about 0.3 m below the top, keeps the simulated shape)
TOP_ANCHOR_FADE_S = .8      # once the garment is off the hook the anchoring fades out over this
# ... and it fades out while the simulated top moves from 3 to 6 cm away from the anchor's reference frame (weighted mean
# displacement of the coarse vertices carrying it, top_anchor_weight). The anchor is a fixed world offset field that
# corrects the resting hang; added to a top the hand has lifted it no longer matches the cloth under it and tore the
# display (the top can move 4-14 cm before the garment leaves the hook). Hanging, the robot's reach and grasp move that
# top at most 2.1-3.0 cm; a lift 4-7 cm within 0.3 s.
TOP_ANCHOR_MOTION_M = (.03, .06)
DENT_SCALES = (1., .75, .5, .25, 0.)  # normal scale of a garment chunk pressed by the hand: the largest that clears it
DENT_RAMP_FRAMES, DENT_RING_STEP = 6, .4  # fade in/out over 6 frames; each ring of neighbours at most 0.4 less pressed
DENT_SIDE_STEP = .05  # 'side' dent: scales searched from 1 down in these steps
# 'side' dent defaults: least scale and no neighbour spread
DENT_SIDE_MIN_SCALE, DENT_SIDE_RING_STEP = .2, 1.
# 'cell' dent: column size across the cloth of the cells a touched chunk is split into; least scale of a cell
DENT_CELL_M, DENT_CELL_MIN_SCALE = .025, .1
DENT_CELL_REACH_M, DENT_CELL_CLEARANCE_M = .03, .006  # cells of chunks within this of the hand; the hand grown by this
DENT_CELL_SPREAD_M = .025  # cells beside the hand's footprint pressed too, less to this radius


def top_anchor_carriers(cluster, fine_weight, n_coarse):
    """Per coarse vertex the mean top-anchoring weight of its fine vertices (garment_coarse `cluster`): the weights of
    the simulated top's displacement in top_anchor_weight."""
    return np.bincount(cluster, fine_weight, minlength=n_coarse)/np.maximum(np.bincount(cluster, minlength=n_coarse), 1)


def top_anchor_weight(t, free_at, x, x_ref, carriers):
    """Weight of the top anchoring (add_cloth_splats `anchor_top`) at time t for coarse positions x: smoothstep fade over
    TOP_ANCHOR_FADE_S once the garment left the hook (`free_at`), times the smoothstep fade-out over TOP_ANCHOR_MOTION_M
    of the simulated top's displacement since the anchor's reference frame `x_ref` (mean over the coarse vertices
    weighted by `carriers`, top_anchor_carriers)."""
    w = float(np.clip(1.-(t-free_at)/TOP_ANCHOR_FADE_S, 0., 1.)) if t > free_at else 1.
    moved = float(np.average(np.linalg.norm(np.asarray(x, float)-x_ref, axis=1), weights=carriers))
    s = float(np.clip((moved-TOP_ANCHOR_MOTION_M[0])/(TOP_ANCHOR_MOTION_M[1]-TOP_ANCHOR_MOTION_M[0]), 0., 1.))
    return w*w*(3-2*w)*(1.-s*s*(3-2*s))


def top_anchor_rigid(x, x_ref, carriers):
    """HB_TOP_ANCHOR_RIGID (default off): the simulated top's rigid motion since x_ref (rotation, translation:
    weighted Kabsch over the coarse vertices carrying the anchoring, top_anchor_carriers) and the carriers-weighted mean
    distance of the top from that rigid motion (its crumpling)."""
    w = np.asarray(carriers, float)
    m = w > 0
    x, x_ref = np.asarray(x, float), np.asarray(x_ref, float)
    if not m.any():
        return np.eye(3), np.zeros(3), 0.
    P, Q, ww = x_ref[m], x[m], w[m]/w[m].sum()
    if __import__('os').environ.get('HB_TOP_ANCHOR_RIGID') == 'translate':  # mean translation only, no turn
        t = ww@(Q-P)
        return np.eye(3), t, float(np.average(np.linalg.norm(x-x_ref-t, axis=1), weights=w))
    pc, qc = ww@P, ww@Q
    U, _, Vt = np.linalg.svd(((P-pc)*ww[:, None]).T@(Q-qc))
    D = np.diag([1., 1., np.sign(np.linalg.det(Vt.T@U.T))])
    Rm = Vt.T@D@U.T
    t = qc-Rm@pc
    res = float(np.average(np.linalg.norm(x-(x_ref@Rm.T+t), axis=1), weights=w))
    return Rm, t, res


def top_anchor_weight_moved(t, free_at, moved):
    """top_anchor_weight with the top's motion given (HB_TOP_ANCHOR_RIGID: its motion off the rigid one)."""
    w = float(np.clip(1.-(t-free_at)/TOP_ANCHOR_FADE_S, 0., 1.)) if t > free_at else 1.
    s = float(np.clip((moved-TOP_ANCHOR_MOTION_M[0])/(TOP_ANCHOR_MOTION_M[1]-TOP_ANCHOR_MOTION_M[0]), 0., 1.))
    return w*w*(3-2*w)*(1.-s*s*(3-2*s))


# The package binding (Garment.deform: section fits shared by each height band, then the fold binding) keeps the scan
# whole but does not follow the simulated cloth's local shape: in the hang and at the grasp its opaque splats lay a
# median 1.6-2.9 cm (p95 4.4-7.0 cm) off the coarse cloth, 21-48 % more than 3 cm, so the policy saw fabric between
# its fingers where there was none. The package's own triangle binding (bindingTriangles,
# bindingLocalCoordinates) lies on the cloth (median 0.4-0.5 cm) but tears neighbouring splats apart (600-2000 opaque
# pairs within 1.2 cm at rest split by over 2 cm). SurfaceFit moves the package binding by the difference between the
# two, gathered to the fine mesh's vertices and smoothed over its edges SURFACE_FIT_ITERATIONS times: 0.6-0.9 cm median
# (p95 2.0-2.4 cm, 0.6-1.9 % beyond 3 cm) with 0-6 torn pairs (the package binding alone: 0-15). 0 turns it off.
# Off by default: with it on the display follows the coarse cloth, which hangs 12 cm longer than the scan and is turned
# 6 deg off the front leg, so the garments no longer show the hang aligned with the real scene. 100: on, 0.6-0.9 cm on
# the cloth.
SURFACE_FIT_ITERATIONS = 0
DISPLAY_TUBE_COLUMN = False  # SurfaceFit.apply ends with eai_cloth_runtime.display_tube_column / display_bag_column
                             # (the columns start on the cloth, so only with SurfaceFit on); False: as pushed


class SurfaceFit:
    """The display binding moved onto the simulated cloth (SURFACE_FIT_ITERATIONS): `apply(p, fine, anchor_w)` for the
    package binding's splat positions `p` (world) and the fine mesh rebuilt from the coarse cloth `fine` (world, without
    the top anchoring), with the top anchoring's weight `anchor_w` (top_anchor_weight): where the top is shown at the
    package's hang, the correction is faded out by the same per-vertex weight (`top`)."""

    def __init__(self, g, top, R, T, iterations=SURFACE_FIT_ITERATIONS, hamper=None):
        from scipy.sparse import coo_matrix
        import eai_cloth_runtime as ecr
        self.frames = ecr._package()[1].frames
        self.g, self.R, self.T = g, np.asarray(R, float), np.asarray(T, float)
        nv, m = len(g.binding_v), len(g.positions0)
        self.corners = np.asarray(g.f[g.ids], np.int32)  # per splat: its binding triangle's corners
        bary = np.c_[1-g.local[:, 0]-g.local[:, 1], g.local[:, 0], g.local[:, 1]].astype(float)
        bary = np.clip(bary, 0, None)
        self.bary = bary/np.maximum(bary.sum(1, keepdims=True), 1e-9)
        rows, cols = self.corners.ravel(), np.repeat(np.arange(m), 3)
        gather = coo_matrix((self.bary.ravel(), (rows, cols)), shape=(nv, m)).tocsr()
        self.gather = coo_matrix(gather.multiply(1/np.maximum(np.asarray(gather.sum(1)), 1e-9))).tocsr()
        self.scatter = coo_matrix((self.bary.ravel(), (cols, rows)), shape=(m, nv)).tocsr()
        e = np.unique(np.sort(np.concatenate([g.f[:, [0, 1]], g.f[:, [1, 2]], g.f[:, [2, 0]]]), 1), axis=0)
        a = coo_matrix((np.ones(2*len(e)+nv), (np.r_[e[:, 0], e[:, 1], np.arange(nv)], np.r_[e[:, 1], e[:, 0], np.arange(nv)])),
                       shape=(nv, nv)).toarray()
        a /= a.sum(1, keepdims=True)  # one step: each vertex the mean of itself and its neighbours
        self.smooth = np.linalg.matrix_power(a, int(iterations))
        self.top = np.asarray(top, float)
        self.iterations = int(iterations)
        # the bound splats then pressed against the stand's tubes, the hamper's frames and its bag wall from the cloth
        # (ecr.display_tube_column, display_bag_column; `hamper`: ecr.display_hamper)
        self.tubes = ecr.display_tubes(self.R, self.T, hamper) if DISPLAY_TUBE_COLUMN else None
        self.bag = hamper if DISPLAY_TUBE_COLUMN else None
        self.bag_side = hamper  # then every splat kept on its cloth's side of the bag wall (ecr.display_bag_side)
        self.base = (ecr.display_tubes(self.R, self.T, hamper), hamper)  # at the layout poses (move_props)
        self.n_stand = len(ecr.display_tubes(self.R, self.T)[2])

    def move_props(self, stand_move, hamper_move):
        """The tubes and the bag after the props' rigid motion (ecr.prop_move maps, ecr.display_props_at)."""
        import eai_cloth_runtime as ecr
        tubes, bag = ecr.display_props_at(*self.base[:1], self.n_stand, self.base[1], stand_move, hamper_move)
        self.tubes = tubes if self.tubes is not None else None
        self.bag = bag if self.bag is not None else None
        self.bag_side = bag

    def local(self, fine):
        """The package's triangle binding of every splat on the fine mesh `fine` (world)."""
        v = (np.asarray(fine, float)-self.T)@self.R
        p = v[self.g.f[self.g.ids, 0]]+np.einsum('nij,nj->ni', self.frames(v, self.g.f)[self.g.ids], self.g.local)
        return p@self.R.T+self.T

    def correction(self, p, fine, anchor_w):
        """Per fine vertex the smoothed shift (world) that moves the binding `p` onto the cloth."""
        d = self.smooth@(self.gather@(self.local(fine)-p))
        return d*(1.-anchor_w*self.top)[:, None]

    def apply(self, p, fine, anchor_w):
        if self.iterations > 0:
            p = p+self.scatter@self.correction(p, fine, anchor_w)
        if self.tubes is None and self.bag_side is None:
            return p
        import eai_cloth_runtime as ecr
        # only where the display follows the simulated cloth: the top shown at the package's hang keeps the radial push
        follow = np.einsum('nk,nk->n', self.bary, self.top[self.corners])*anchor_w < .5
        foot = np.einsum('nk,nkj->nj', self.bary[follow], np.asarray(fine, float)[self.corners[follow]])
        p = np.array(p, float)
        if self.tubes is not None:
            p[follow] = ecr.display_tube_column(p[follow], foot, self.tubes)
        if self.bag is not None:
            p[follow] = ecr.display_bag_column(p[follow], foot, self.bag)
        if self.bag_side is not None:
            p[follow] = ecr.display_bag_side(p[follow], foot, self.bag_side)
        return p


class HandHulls:
    """One hand's collision meshes (`prefix`: right_hand or left_hand) as convex hulls (MuJoCo collides a mesh as its
    hull), for pressing garment splats out of the hand (`add_cloth_splats`). Planes n.x + b <= 0 inside, body frame; per
    hull a bounding sphere."""

    def __init__(self, mjcf, by_name, prefix='right_hand', max_vertices=None):
        """`max_vertices`: a hull with more vertices is rebuilt from that many of them (farthest-point samples) and
        each of its planes moved out until the full hull lies inside: a containing hull with far fewer planes (the
        display's push out of every robot link: 181k planes made a frame take 0.24-1 s)."""
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation
        m = mujoco.MjModel.from_xml_path(str(mjcf))
        self.hulls = []
        for g in range(m.ngeom):
            body = m.body(int(m.geom_bodyid[g])).name
            if not body.startswith(prefix) or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if int(m.geom_type[g]) != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].astype(float)
            w, x, y, z = m.geom_quat[g]
            v = Rotation.from_quat([x, y, z, w]).apply(v)+m.geom_pos[g]
            hull = ConvexHull(v)
            centre = v[hull.vertices].mean(0)
            eq, hv = hull.equations, v[hull.vertices]
            if max_vertices is not None and len(hv) > max_vertices:
                pick = [int(np.argmax(np.linalg.norm(hv-centre, axis=1)))]
                gap = np.linalg.norm(hv-hv[pick[0]], axis=1)
                while len(pick) < max_vertices:
                    pick.append(int(np.argmax(gap)))
                    gap = np.minimum(gap, np.linalg.norm(hv-hv[pick[-1]], axis=1))
                small = ConvexHull(hv[pick])
                eq = small.equations.copy()
                eq[:, 3] -= np.maximum((hv@eq[:, :3].T+eq[:, 3]).max(0), 0.)  # every full-hull vertex inside
                hv = hv[pick][small.vertices]
            self.hulls.append((by_name[body], eq, centre, float(np.linalg.norm(v[hull.vertices]-centre, axis=1).max())))
            self.vertices = getattr(self, 'vertices', [])+[(by_name[body], hv)]

    def world_vertices(self, pose_of):
        """All hull vertices in world, (n, 3); pose_of(body index) -> xyz, xyzw."""
        from scipy.spatial.transform import Rotation
        return np.concatenate([v@Rotation.from_quat(pose_of(body)[3:7]).as_matrix().T+pose_of(body)[:3]
                               for body, v in self.vertices])

    def world(self, pose_of):
        """Per hull: world planes (F, 4), centre, radius; pose_of(body index) -> xyz, xyzw."""
        from scipy.spatial.transform import Rotation
        out = []
        for body, eq, centre, radius in self.hulls:
            pose = pose_of(body)
            R = Rotation.from_quat(pose[3:7]).as_matrix()
            n = eq[:, :3]@R.T
            out.append((np.c_[n, eq[:, 3]-n@pose[:3]], R@centre+pose[:3], radius))
        return out


def pressed_scale(points, offsets, normal, hulls, clearance, min_scale=0.):
    """Largest DENT_SCALES entry s (at least `min_scale`) such that `points` moved to s of their `offsets` along
    `normal` are outside every hull by `clearance` (`min_scale` when none clears)."""
    centre, reach = points.mean(0), np.linalg.norm(points-points.mean(0), axis=1).max()
    near = [(pl, c, r) for pl, c, r in hulls if np.linalg.norm(c-centre) < r+reach+clearance]
    if not near:
        return 1.
    for s in sorted({max(s, min_scale) for s in DENT_SCALES}, reverse=True):
        y = points-(1.-s)*offsets[:, None]*normal
        if not any(((y@pl[:, :3].T+pl[:, 3]).max(1) < clearance).any() for pl, c, r in near):
            return s
    return min_scale


def side_scale(points, offsets, normal, hulls, clearance, min_scale):
    """Scale for the 'side' dent of one side of a chunk (its splats on one side of the vertex's tangent plane): the
    largest s from 1 down to `min_scale` (DENT_SIDE_STEP grid) at which every splat that pressing can free lies outside
    the hand's hulls by `clearance`; `min_scale` when none does. A splat whose foot on the tangent plane is inside the
    hand cannot be freed by pressing (the hand passes through the plane there, as round a closed fist) and does not
    count: flattening for it only thinned the garment round the hand."""
    centre, reach = points.mean(0), np.linalg.norm(points-points.mean(0), axis=1).max()
    near = [pl for pl, c, r in hulls if np.linalg.norm(c-centre) < r+reach+clearance]
    if not near:
        return 1.
    inside = lambda y: np.any([(y@pl[:, :3].T+pl[:, 3]).max(1) < clearance for pl in near], axis=0)
    free = ~inside(points-offsets[:, None]*normal)
    if not inside(points[free]).any():
        return 1.
    for s in np.arange(1.-DENT_SIDE_STEP, min_scale-1e-9, -DENT_SIDE_STEP):
        if not inside(points[free]-(1.-s)*offsets[free, None]*normal).any():
            return float(s)
    return float(min_scale)


def column_scale(points, offsets, normal, hulls, clearance, min_scale):
    """Scale for a 'cell' dent cell, about the plane of the simulated cloth under it (`offsets` along `normal`): every
    splat lying over the hand along its normal line (inside it, or beyond it and so covering it) goes below the hand's
    surface by `clearance`, i.e. the largest s with s*|offset| <= the hand's entry along the line; lines on which the hand
    reaches the cloth itself (it passes through the plane there) set nothing. A splat only floating over the thumb hid it
    while no splat was inside it, so pressing until none is inside left the thumb covered. At least `min_scale`."""
    centre, reach = points.mean(0), np.linalg.norm(points-points.mean(0), axis=1).max()
    up = np.where(offsets >= 0, 1., -1.)[:, None]*normal          # from the cloth towards each splat
    foot, height = points-offsets[:, None]*normal, np.abs(offsets)
    need = 1.
    for pl, c, r in hulls:
        if np.linalg.norm(c-centre) >= r+reach+clearance:
            continue
        a = up@pl[:, :3].T                                         # (splats, planes): n.x + b - clearance <= 0 inside
        b = foot@pl[:, :3].T+pl[:, 3]-clearance
        with np.errstate(divide='ignore', invalid='ignore'):
            t = -b/a
        enter = np.where(a < -1e-12, t, -np.inf).max(1)
        leave = np.where(a > 1e-12, t, np.inf).min(1)
        crossed = (enter < leave) & ~((np.abs(a) <= 1e-12) & (b > 0)).any(1) & (leave > 0)
        over = crossed & (enter > 0) & (height > enter)            # over the hand's entry on its line
        if over.any():
            need = min(need, float((enter[over]/height[over]).min()))
    return float(np.clip(need, min_scale, 1.))


def footprint_scale(points, offsets, normal, hand_points, min_scale):
    """Scale for a 'cell' dent cell from how close the hand presses beside it: the hand's points on the cell's side of
    the cloth and less than DENT_CELL_REACH_M over it, projected onto the cloth's plane; within DENT_CELL_SPREAD_M of the
    cell's own footprint the cell is pressed too, fully at the hand's footprint, smoothly less to that radius. As a
    thin garment's folds flatten round a pressing thumb: from an oblique camera the scan's 2-3 cm folds beside the thumb
    still hid it in its dent."""
    from scipy.spatial import cKDTree
    up = (1. if offsets.mean() >= 0 else -1.)*normal
    foot = points-offsets[:, None]*normal
    h = (hand_points-foot.mean(0))@up
    near = hand_points[(h > -.01) & (h < DENT_CELL_REACH_M)]
    if not len(near):
        return 1.
    proj = near-((near-foot.mean(0))@normal)[:, None]*normal
    gap = float(cKDTree(proj).query(foot)[0].min())
    x = np.clip(gap/DENT_CELL_SPREAD_M, 0., 1.)
    return float(min_scale+(1.-min_scale)*x*x*(3-2*x))


def hand_hit(points, hulls, clearance):
    """Is any of `points` inside a hull of the hand by `clearance`?"""
    centre, reach = points.mean(0), np.linalg.norm(points-points.mean(0), axis=1).max()
    return any(((points@pl[:, :3].T+pl[:, 3]).max(1) < clearance).any()
               for pl, c, r in hulls if np.linalg.norm(c-centre) < r+reach+clearance)


def closest_on_triangle(p, a, b, c):
    """Barycentric coordinates of the point of triangle abc closest to p (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b-a, c-a, p-a
    d1, d2 = ab@ap, ac@ap
    if d1 <= 0 and d2 <= 0:
        return np.array([1., 0., 0.])
    bp = p-b
    d3, d4 = ab@bp, ac@bp
    if d3 >= 0 and d4 <= d3:
        return np.array([0., 1., 0.])
    vc = d1*d4-d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1/(d1-d3)
        return np.array([1-v, v, 0.])
    cp = p-c
    d5, d6 = ab@cp, ac@cp
    if d6 >= 0 and d5 <= d6:
        return np.array([0., 0., 1.])
    vb = d5*d2-d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2/(d2-d6)
        return np.array([1-w, 0., w])
    va = d3*d6-d5*d4
    if va <= 0 and d4-d3 >= 0 and d5-d6 >= 0:
        w = (d4-d3)/((d4-d3)+(d5-d6))
        return np.array([0., 1-w, w])
    den = 1./(va+vb+vc)
    return np.array([1-(vb+vc)*den, vb*den, vc*den])


def dent_cells(points, vertex, normal, x0, faces, near_faces):
    """'cell' dent: one chunk's splats (first-frame `points` round coarse `vertex` with `normal`) in columns of DENT_CELL_M
    across the tangent plane, each side of the plane its own cell, each cell bound to the simulated cloth under its
    centre (nearest point of `near_faces`, triangles of `faces` over vertices `x0`). Returns [(member rows, triangle,
    barycentric)]."""
    e1 = np.cross(normal, [1., 0., 0.] if abs(normal[0]) < .9 else [0., 1., 0.])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    d = points-vertex
    keys = np.c_[np.floor(d@e1/DENT_CELL_M), np.floor(d@e2/DENT_CELL_M), d@normal <= 0].astype(int)
    cells = []
    for key in np.unique(keys, axis=0):
        rows = np.flatnonzero((keys == key).all(1))
        centre = points[rows].mean(0)
        foot = centre-((centre-vertex)@normal)*normal
        best = None
        for t in near_faces:
            bary = closest_on_triangle(foot, *x0[faces[t]])
            gap = float(np.linalg.norm(bary@x0[faces[t]]-foot))
            if best is None or gap < best[0]:
                best = (gap, t, bary)
        cells.append((rows, best[1], best[2]))
    return cells


def cell_plane(xf, face, bary, reference):
    """A 'cell' dent cell's pressing plane at a frame: its bound point on the simulated cloth (`xf` the coarse vertices)
    and the triangle's normal, turned to the side of `reference` (the cell's carried vertex normal)."""
    a, b, c = xf[face]
    normal = np.cross(b-a, c-a)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    return bary@xf[face], normal if normal@reference >= 0 else -normal


def add_cloth_splats(stage, cloth, times, sequence, config, layer_path, min_opacity=0., free_from=None, dent=None,
                     anchor_top=True):
    """The garments' scan splats following the simulated cloth as cells with animated transforms (CHUNK_FIT, cell_fits).

    Each splat belongs to its nearest coarse physics vertex (garment_coarse) and is placed once by the package
    binding (Garment.deform on the fine mesh rebuilt from the coarse one, first rendered frame). Every vertex chunk is
    split into its fit cells (dent_cells), one prim each. Per time code a cell moves by the fit (CHUNK_FIT: rigid, or the
    affine section fit) of its splats from the first rendered frame to where the package binding puts them at that
    frame, pulled towards its chunk's fit (cell_fits; one transform per chunk shreds the lifted collar); fold binding on the
    hook until `free_from[name]`, the time the garment left it. A chunk does not turn with its vertex's one-ring: the
    garment's splats lie 3 cm (median, p95 9 cm) off the coarse cloth, so crumpled in the hamper they would show outside
    the bag wall.
    The binding (about 0.1 s per frame and garment) runs on every BINDING_STRIDE-th moved frame, linear in between;
    frames where a garment has not moved reuse the first frame.
    Per-frame splat arrays do not work: OVRTX reloads a ParticleField whenever its arrays change and shows it again
    only after more than one renderer step, so under the project profile (one step per frame) a moving garment
    vanished; transforms update every step, as for moving props. Written as Xform chunks (static ParticleField
    children) in a binary sublayer with the stage's time scale. The stand's rigid splats are hidden.

    Two display corrections (simulation unchanged):
    - `dent` (HandHulls, or one per hand; clearance, mode, min_scale, ring_step): the splats lie centimetres off the thin
      physics cloth, so a thumb pressing the cloth showed inside the visible garment. A chunk a hand would show inside is
      scaled along its vertex's normal towards the tangent plane, as a fold flattens under a finger; faded over
      DENT_RAMP_FRAMES, neighbours at most `ring_step` less pressed. Mode 'cell' (default): every fit cell of a chunk
      near the hand (DENT_CELL_M columns across its tangent plane, each side its own) is bound to the simulated cloth
      under it and pressed at every frame, after its own pose, towards that cloth's plane until no splat lies over the
      hand along the cloth normal (column_scale), and round the hand's footprint (footprint_scale), no less than
      `min_scale`: the display follows the cloth into the dent the thumb presses. Mode 'side': the splats on either side of
      the plane are their own chunk, each pressed only as far as frees the splats pressing can free (side_scale), and no
      less than `min_scale`. Mode 'chunk' (legacy): the whole chunk to the largest DENT_SCALES entry clearing
      the hand; it flattened chunks the hand passes through, and a flat chunk (singular transform) is not drawn by OVRTX:
      holes showed the hand through the garment, coming and going as chunks faded.
    - `anchor_top`: the coarse cloth's rest on the hook differs from the package's settled hang by 2-10 cm at the top,
      and the package carries the scan's crown rigidly with the top 8 cm of the mesh, so the crown stood 3 cm off the
      branch. While a garment hangs, its top (TOP_ANCHOR_M) is shown at the package's hang plus the simulated motion since
      the first recorded frame; the offset fades over TOP_ANCHOR_FADE_S once the garment is off the hook, and out while
      the hand lifts the top (TOP_ANCHOR_MOTION_M, top_anchor_weight: left on through the lift it
      shreds the collar round the hand)."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    import eai_cloth_runtime as ecr
    import garment_coarse
    from humanoid_newton.runtime.project_catalog import asset_file
    ekrar_scene, _ = ecr._package()
    garments = ekrar_scene.EkrarScene().make_garments(None)
    (stand,) = [i for i in config['instances'] if i['name'] == ecr.STAND]
    R, T = ecr.stand_frame(stand)
    hamper = ecr.display_hamper(config)  # the display kept out of its frames and bag wall
    for prim in list(stage.Traverse()):
        if prim.GetName() in CLOTH_COLOURS and '/objects/ekrar_hanging_clothes/' in str(prim.GetPath()):
            UsdGeom.Imageable(prim).MakeInvisible()
    display = Usd.Stage.Open(str(asset_file('object:project:eai_ekrar_hanging_clothes_001', 'newton_usd')))
    import garment_display_colour; garment_display_colour.apply(display)  # default off (HB_GARMENT_COLOUR)
    if Path(layer_path).exists():
        Path(layer_path).unlink()
    layer = Sdf.Layer.CreateNew(str(layer_path))
    # Same time scale as the stage (1 code per second): a sublayer's default 24 would compress the animation 24x.
    layer.timeCodesPerSecond = layer.framesPerSecond = stage.GetRootLayer().timeCodesPerSecond
    out = Usd.Stage.Open(layer)
    for path in ('/World', '/World/ClothSplats'):  # typed groups (typeless ones stop animated transforms in OVRTX)
        UsdGeom.Xform.Define(out, path)
    t, q = cloth['time_s'], cloth['positions']
    frame_of = [int(np.clip(np.searchsorted(t, times[f]), 0, len(t)-1)) for f in sequence]
    used = np.unique(frame_of)
    chunks, settled_from = 0, 0
    for k, (g, (a, b)) in enumerate(zip(garments, cloth['ranges'])):
        coarse = garment_coarse.CoarseGarment(*(cloth[f'{name}{k}'] for name in
                                                ('cluster', 'faces', 'triangle', 'weights', 'offset', 'pins')))
        x = q[:, a:b].astype(float)
        x0 = x[frame_of[0]]
        moved_codes = np.array([not np.array_equal(x[f_], x0) for f_ in frame_of])  # frozen codes show the placement
        code_hulls = []  # per code both hands' hulls and palms (the parts are taken out of them: ecr.display_part_hands)
        if dent is not None:
            hands_ = dent['hand'] if isinstance(dent['hand'], (list, tuple)) else [dent['hand']]
            for code_ in range(len(frame_of)):
                pose_ = lambda body, c_=code_: dent['body_q'][sequence[c_], body]
                per_ = [h.world(pose_) for h in hands_]
                every_ = dent['body'].world(pose_) if dent.get('body') is not None else [hull for hh in per_ for hull in hh]
                code_hulls.append((every_, [np.asarray(pose_(b_)[:3], float) for b_ in sorted({b for b, *_ in dent['body'].hulls})]
                                   if dent.get('body') is not None else [np.mean([c for _, c, _ in hh], 0) for hh in per_]))
        free_at = (free_from or {}).get(g.name, np.inf)
        anchor = carriers = None  # top anchoring: offset to the package's settled hang from the first recorded frame
        top = np.zeros(len(g.v))
        if anchor_top:
            f_pkg = np.load(ecr.SETTLED)['positions'][settled_from:settled_from+len(g.v)].astype(float)@R.T+T
            depth = f_pkg[:, 2].max()-f_pkg[:, 2]
            s_ = np.clip((depth-TOP_ANCHOR_M[0])/(TOP_ANCHOR_M[1]-TOP_ANCHOR_M[0]), 0, 1)
            top = 1-s_*s_*(3-2*s_)
            anchor = top[:, None]*(f_pkg-coarse.fine(x[0]))
            carriers = top_anchor_carriers(coarse.cluster, top, len(x[0]))
        settled_from += len(g.v)
        fit = SurfaceFit(g, top, R, T, hamper=hamper)

        def bound(f, g=g, coarse=coarse, x=x, free_at=free_at, anchor=anchor, carriers=carriers, fit=fit):
            """Splat positions and covariances (world) the package binding gives at recorded frame f, moved onto the
            simulated cloth (SurfaceFit)."""
            if g.fold_binding is not None:  # stand frame, stand at rest, as in eai_clothes_hamper_proto.py
                g.fold_binding.contact_provider = lambda on=bool(t[f] < free_at): (np.array([0., 0., 0., 0., 0., 0., 1.]), on)
            fine = coarse.fine(x[f])
            w = top_anchor_weight(t[f], free_at, x[f], x[0], carriers) if anchor is not None else 0.
            shown = fine+w*anchor if anchor is not None else fine
            p_, cov_ = g.deform(((shown-T)@R).astype(np.float32))
            return fit.apply(p_@R.T+T, fine, w), R@cov_@R.T

        p, cov = bound(frame_of[0])
        p = ecr.display_tube_clearance(p, cov, R, T, hamper)  # the scanned bundle's outer splats off the stand's tubes
        tubes = ecr.display_tubes(R, T, hamper)
        opacity = np.asarray(display.GetPrimAtPath(f'/World/EKRAR/{g.name}/ScanFrame/Gaussians')
                             .GetAttribute('opacities').Get(), float)
        w, V = np.linalg.eigh(cov)
        sigma = np.sqrt(np.maximum(w.max(1), 1e-12))  # per splat, its largest extent (display_part_shift)
        V[np.linalg.det(V) < 0, :, 2] *= -1
        quat, scale = Rotation.from_matrix(V).as_quat(), np.sqrt(np.maximum(w, 1e-12))
        owner = cKDTree(x0).query(p)[1]
        if min_opacity > 0:  # render-side cleanup: the faintest splats show as wisps once the garment crumples
            faint = np.asarray(display.GetPrimAtPath(f'/World/EKRAR/{g.name}/ScanFrame/Gaussians')
                               .GetAttribute('opacities').Get(), float) < min_opacity
            owner[faint] = -1
            print(f'{g.name}: {int(faint.sum())} of {len(faint)} splats below opacity {min_opacity} dropped', flush=True)
        kept = owner >= 0
        cid, src = owner[kept], p[kept]
        count = np.bincount(cid, minlength=len(x0))
        mean = lambda pts: np.stack([np.bincount(cid, pts[:, i], minlength=len(x0)) for i in range(3)], 1)/np.maximum(count, 1)[:, None]
        c_src = mean(src)
        css = np.zeros((len(x0), 3, 3))  # per chunk: second moment of its first-frame splats (CHUNK_FIT)
        np.add.at(css, cid, np.einsum('ni,nj->nij', src-c_src[cid], src-c_src[cid]))
        fit_inv = np.linalg.inv(css+CHUNK_FIT_REG*np.eye(3))
        faces = cloth[f'faces{k}']
        fn = np.cross(x0[faces[:, 1]]-x0[faces[:, 0]], x0[faces[:, 2]]-x0[faces[:, 0]])
        n0 = np.zeros_like(x0)
        for c_ in range(3):
            np.add.at(n0, faces[:, c_], fn)
        n0 /= np.maximum(np.linalg.norm(n0, axis=1), 1e-12)[:, None]
        members = {v: np.flatnonzero(cid == v) for v in np.unique(cid)}
        vertex_faces = [[] for _ in range(len(x0))]
        for t_, face in enumerate(faces):
            for v_ in face:
                vertex_faces[v_].append(t_)
        cells = {}  # chunk -> [(member rows, triangle, barycentric)]: every chunk split into its fit cells (cell_fits)
        for v in members:
            ring = {u for t_ in vertex_faces[v] for u in faces[t_]}
            near_faces = sorted({t_ for u in ring for t_ in vertex_faces[u]})
            cells[v] = dent_cells(src[members[v]], x0[v], n0[v], x0, faces, near_faces)
        parts = [(v, i_) for v in sorted(cells) for i_ in range(len(cells[v]))]  # one prim per fit cell
        part_of, part_index = np.zeros(len(src), int), {}
        for kk, (v, i_) in enumerate(parts):
            part_of[members[v][cells[v][i_][0]]] = kk
            part_index.setdefault(v, []).append(kk)
        part_count = np.bincount(part_of, minlength=len(parts))
        part_c_src = np.stack([np.bincount(part_of, src[:, i], minlength=len(parts)) for i in range(3)],
                              1)/np.maximum(part_count, 1)[:, None]
        part_chunk = np.asarray([v for v, _ in parts], int)
        part_fit_inv = cell_fit_inv(src, part_of, part_c_src, part_count)
        pose, cpose = {}, {}  # recorded frame -> (linear maps, translations) of every vertex chunk / of every fit cell
        moved = [f for f in used if not np.array_equal(x[f], x0)]
        keys = sorted(set(moved[::BINDING_STRIDE]) | set(moved[-1:]))
        moved, key_positions = set(moved), {}
        for f in used:
            if f not in moved:  # not moved (frozen or not yet woken): first-frame placement
                pose[f] = (np.broadcast_to(np.eye(3), (len(x0), 3, 3)), np.zeros((len(x0), 3)))
                cpose[f] = (np.broadcast_to(np.eye(3), (len(parts), 3, 3)), np.zeros((len(parts), 3)))
                continue
            j = bisect.bisect_left(keys, f)
            k0, k1 = (keys[j], keys[j]) if keys[j] == f else (keys[j-1], keys[j])
            for key in [key for key in key_positions if key < k0]:
                del key_positions[key]
            for key in (k0, k1):
                if key not in key_positions:
                    key_positions[key] = bound(key)[0][kept]
            s_ = 0. if k1 == k0 else (t[f]-t[k0])/(t[k1]-t[k0])
            dst = (1-s_)*key_positions[k0]+s_*key_positions[k1]
            c_dst = mean(dst)
            cross = np.zeros((len(x0), 3, 3))
            np.add.at(cross, cid, np.einsum('ni,nj->nij', src-c_src[cid], dst-c_dst[cid]))
            U, _, Wt = np.linalg.svd(cross)  # Wt: not Vt (pxr module)
            Wt[np.linalg.det(np.transpose(Wt, (0, 2, 1))@np.transpose(U, (0, 2, 1))) < 0, 2] *= -1
            rot = np.transpose(Wt, (0, 2, 1))@np.transpose(U, (0, 2, 1))  # maps first-frame offsets to frame f
            if CHUNK_FIT == 'affine':
                rot = affine_chunks(cross, rot, fit_inv)
            rot[count < 3] = np.eye(3)  # a chunk of one or two splats only translates
            pose[f] = (rot, c_dst-np.einsum('vij,vj->vi', rot, c_src))
            cpose[f] = cell_fits(src, dst, part_of, part_c_src, part_count, rot, part_chunk, part_fit_inv)
        # per time code and chunk (and, for the 'side' dent, per side of the chunk): scale of the normal offsets
        side_mode = dent is not None and dent.get('mode') == 'side'
        cell_mode = dent is not None and dent.get('mode') == 'cell'
        cell_press = {}  # 'cell' dent: touched chunk -> scales (time codes, its cells)
        press = np.ones((len(sequence), len(x0))+((2,) if side_mode else ()))
        if dent is not None:
            offset = np.einsum('ij,ij->i', src-x0[cid], n0[cid])
            side_kept = (offset <= 0).astype(int)  # 0 along the vertex normal, 1 behind (a fit cell is on one side)
            weight = np.asarray(display.GetPrimAtPath(f'/World/EKRAR/{g.name}/ScanFrame/Gaussians')
                                .GetAttribute('opacities').Get(), float)[kept]
            min_scale = dent.get('min_scale', 0.)
            hands = dent['hand'] if isinstance(dent['hand'], (list, tuple)) else [dent['hand']]
            for code, f in enumerate(frame_of):
                rot, shift = pose[f]
                crot, cshift = cpose[f]
                pose_of = lambda body: dent['body_q'][sequence[code], body]
                per_hand = [h.world(pose_of) for h in hands]
                hulls = [hull for hh in per_hand for hull in hh]
                centres = np.einsum('vij,vj->vi', rot, c_src)+shift
                near = np.min([np.linalg.norm(centres-np.mean([c for _, c, _ in hh], 0), axis=1) for hh in per_hand], 0)
                hand_points = None
                for v in np.flatnonzero(near < .3):  # chunks within 0.3 m of either palm
                    sel = members.get(v)
                    if sel is None:
                        continue
                    sel = sel[weight[sel] >= dent['min_opacity']]
                    if not len(sel):
                        continue
                    if cell_mode:  # cells pressed towards the simulated cloth under them, at this frame
                        if hand_points is None:
                            hand_points = np.concatenate([h.world_vertices(pose_of) for h in hands])
                        if not hand_hit(np.einsum('nij,nj->ni', crot[part_of[sel]], src[sel])+cshift[part_of[sel]], hulls,
                                        DENT_CELL_REACH_M):  # near the hand at all
                            continue
                        if v not in cell_press:
                            cell_press[v] = np.ones((len(sequence), len(cells[v])))
                        for i_, (rows, tri, bary) in enumerate(cells[v]):
                            idx = members[v][rows]
                            idx = idx[weight[idx] >= dent['min_opacity']]
                            if not len(idx):
                                continue
                            kk = part_index[v][i_]
                            foot, normal = cell_plane(x[f], faces[tri], bary, crot[kk]@n0[v])
                            w_ = src[idx]@crot[kk].T+cshift[kk]
                            offs = (w_-foot)@normal
                            cell_press[v][code, i_] = min(column_scale(w_, offs, normal, hulls,
                                                                       max(dent['clearance'], DENT_CELL_CLEARANCE_M), min_scale),
                                                          footprint_scale(w_, offs, normal, hand_points, min_scale))
                        continue
                    if side_mode:
                        for side in (0, 1):
                            part = sel[side_kept[sel] == side]
                            if len(part):
                                press[code, v, side] = side_scale(src[part]@rot[v].T+shift[v], offset[part], rot[v]@n0[v],
                                                                  hulls, dent['clearance'], min_scale)
                    else:
                        press[code, v] = pressed_scale(src[sel]@rot[v].T+shift[v], offset[sel], rot[v]@n0[v], hulls,
                                                       dent['clearance'], min_scale)
            raw = press.copy()
            for d in range(1, DENT_RAMP_FRAMES+1):  # fade in before and out after the contact
                ramp = d/(DENT_RAMP_FRAMES+1)
                press[d:] = np.minimum(press[d:], raw[:-d]+ramp)
                press[:-d] = np.minimum(press[:-d], raw[d:]+ramp)
            edges = np.unique(np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]], axis=1), axis=0)
            ring_step = dent.get('ring_step', DENT_RING_STEP)
            for _ in range(2):  # neighbouring chunks (the same side) partly pressed: no step at the dent's rim
                by_chunk = np.moveaxis(press, 1, 0)
                soft = by_chunk.copy()
                np.minimum.at(soft, edges[:, 0], by_chunk[edges[:, 1]]+ring_step)
                np.minimum.at(soft, edges[:, 1], by_chunk[edges[:, 0]]+ring_step)
                press = np.moveaxis(np.minimum(soft, 1.), 0, 1)
            for v, cp in cell_press.items():  # 'cell' dent: the same fade per cell
                raw_c = cp.copy()
                for d in range(1, DENT_RAMP_FRAMES+1):
                    ramp = d/(DENT_RAMP_FRAMES+1)
                    cp[d:] = np.minimum(cp[d:], raw_c[:-d]+ramp)
                    cp[:-d] = np.minimum(cp[:-d], raw_c[d:]+ramp)
            if cell_mode:
                n_cells = sum(len(cells[v]) for v in cell_press)
                values = np.concatenate([cp.ravel() for cp in cell_press.values()]) if cell_press else np.ones(1)
                print(f'{g.name}: hand dent (cell, {DENT_CELL_M*100:g} cm columns, scale at least {min_scale:g}) on '
                      f'{len(cell_press)} chunks ({n_cells} cells), {int((values < 1).sum())} cell-frames pressed, '
                      f'median pressed scale {np.median(values[values < 1]) if (values < 1).any() else 1.:.2f}', flush=True)
            pressed = press < 1
            if side_mode:
                pressed = pressed.any(2)
            if not cell_mode:
                print(f'{g.name}: hand dent ({dent.get("mode", "chunk")}, scale at least {min_scale:g}, ring step '
                      f'{ring_step:g}) on {int(pressed.any(0).sum())} chunks over {int(pressed.any(1).sum())} frames, '
                      f'{int((raw <= min_scale).sum())} chunk{"-side" if side_mode else ""}-frames at the least scale, '
                      f'median pressed scale {np.median(press[press < 1]) if (press < 1).any() else 1.:.2f}', flush=True)
        source = display.GetPrimAtPath(f'/World/EKRAR/{g.name}/ScanFrame/Gaussians')
        n = len(p)
        attributes = {}
        for attribute in source.GetAttributes():
            name = attribute.GetName()
            if name in ('positions', 'orientations', 'scales', 'extent') or name.startswith(('source:', 'cloth:', 'appearance:')):
                continue
            value = attribute.Get()
            per_splat = hasattr(value, '__len__') and not isinstance(value, str) and len(value) == n
            attributes[name] = (attribute.GetTypeName(), np.asarray(value) if per_splat else value, per_splat)
        UsdGeom.Xform.Define(out, f'/World/ClothSplats/{g.name}')
        kept_rows = np.flatnonzero(kept)
        for kk, (v, i_) in enumerate(parts):  # one prim per fit cell, its own transform (cpose), dented as its mode says
            rows, tri, bary = cells[v][i_]
            sel = kept_rows[members[v][rows]]
            side = int(side_kept[members[v][rows][0]]) if side_mode else None
            xform = UsdGeom.Xform.Define(out, f'/World/ClothSplats/{g.name}/c{v:03d}_{i_:02d}')
            op = xform.AddTransformOp()
            mats = []  # per time code, this prim's column-vector matrix
            for code, f in enumerate(frame_of):
                crot, cshift = cpose[f]
                r_, t_ = crot[kk], cshift[kk]
                m = np.eye(4)
                m[:3, :3], m[:3, 3] = r_, t_
                if v in cell_press:  # scale (1-s) out of the simulated cloth's plane under the cell, after its pose
                    s = cell_press[v][code, i_]
                    if s < 1:
                        foot, nn = cell_plane(x[f], faces[tri], bary, r_@n0[v])
                        A = np.eye(3)-(1.-s)*np.outer(nn, nn)
                        m[:3, :3], m[:3, 3] = A@r_, A@t_+(1.-s)*float(nn@foot)*nn
                    mats.append(m)
                    continue
                s = press[code, v] if not side_mode else press[code, v, side]
                if s < 1:  # scale (1-s) out of the normal about the vertex's tangent plane, then the cell's pose
                    nn = n0[v]
                    m[:3, :3] = r_@(np.eye(3)-(1.-s)*np.outer(nn, nn))
                    m[:3, 3] = t_+(1.-s)*float(nn@x0[v])*(r_@nn)
                mats.append(m)
            mats = np.array(mats)
            rows_ = sel[opacity[sel] >= ecr.DISPLAY_TUBE_MIN_OPACITY]
            if len(rows_):  # the bundle's splats kept off the stand's tubes (as the live cameras), all codes at once
                centre_, reach_ = p[rows_].mean(0), np.linalg.norm(p[rows_]-p[rows_].mean(0), axis=1).max()
                placed_ = np.einsum('cij,j->ci', mats[:, :3, :3], centre_)+mats[:, :3, 3]
                gap_ = np.min([np.linalg.norm(placed_-(a_+np.clip((placed_-a_)@(b_-a_)/((b_-a_)@(b_-a_)), 0, 1)[:, None]
                                                       *(b_-a_)), axis=1)-r_ for a_, b_, r_ in zip(*tubes)], 0)
                codes_ = np.flatnonzero(gap_ < .021+1.8*reach_+.1)
                for _ in range(ecr.DISPLAY_SHIFT_ROUNDS) if len(codes_) else ():
                    pts_ = np.einsum('cij,nj->cni', mats[codes_, :3, :3], p[rows_])+mats[codes_, None, :3, 3]
                    mats[codes_, :3, 3] += ecr.display_part_shift(
                        pts_.reshape(-1, 3), np.tile(sigma[rows_], len(codes_)), np.repeat(np.arange(len(codes_)),
                                                                                            len(rows_)),
                        len(codes_), tubes)
            if len(rows_) and hamper is not None and moved_codes.any():  # then off the bag wall (as the live cameras)
                codes_ = np.flatnonzero(moved_codes)
                pts_ = np.einsum('cij,nj->cni', mats[codes_, :3, :3], p[rows_])+mats[codes_, None, :3, 3]
                mats[codes_, :3, 3] += ecr.display_part_bag(
                    pts_.reshape(-1, 3), np.repeat(np.arange(len(codes_)), len(rows_)), len(codes_),
                    x[np.asarray(frame_of)[codes_], v], hamper)
            if len(rows_) and code_hulls:  # then out of the hands (as the live cameras), codes within 0.3 m of a palm
                for code_ in range(len(mats)):
                    hulls_, palms_ = code_hulls[code_]
                    centre_ = mats[code_, :3, :3]@p[rows_].mean(0)+mats[code_, :3, 3]
                    if min(np.linalg.norm(centre_-pm) for pm in palms_) > .3:
                        continue
                    for _ in range(ecr.DISPLAY_HAND_ROUNDS):
                        pts_ = p[rows_]@mats[code_, :3, :3].T+mats[code_, :3, 3]
                        mats[code_, :3, 3] += ecr.display_part_hands(pts_, np.zeros(len(rows_), int), 1, hulls_)[0]
            for code, m in enumerate(mats):
                op.Set(Gf.Matrix4d(m.T.tolist()), Usd.TimeCode(code))  # USD: row vectors, translation last row
            field = out.DefinePrim(f'/World/ClothSplats/{g.name}/c{v:03d}_{i_:02d}/Gaussians', source.GetTypeName())
            for name, (kind, value, per_splat) in attributes.items():
                field.CreateAttribute(name, kind).Set(type(source.GetAttribute(name).Get()).FromNumpy(value[sel])
                                                      if per_splat else value)
            field.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(
                Vt.Vec3fArray.FromNumpy(p[sel].astype(np.float32)))
            field.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(  # (imaginary, real) = scipy xyzw
                Vt.QuatfArray.FromNumpy(quat[sel].astype(np.float32)))
            field.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(
                Vt.Vec3fArray.FromNumpy(scale[sel].astype(np.float32)))
            reach = 3*scale[sel].max()
            field.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray(
                [Gf.Vec3f(*map(float, p[sel].min(0)-reach)), Gf.Vec3f(*map(float, p[sel].max(0)+reach))]))
            chunks += 1
    print(f'cloth splats: {chunks} rigid cells, {len(used)} recorded frames', flush=True)
    layer.Save()
    stage.GetRootLayer().subLayerPaths.append(str(Path(layer_path).resolve()))


def add_cushion_splats(stage, cushion, times, sequence, layer_path, cell_m=.08):
    """The sofa cushion's completed scan splats (task b12) following its simulated tetrahedra as rigid chunks with
    animated transforms (per-frame splat arrays vanish in OVRTX, see add_cloth_splats). Chunks are CELL_M cells of the
    cushion frame (u, v; front and back half), each splat in the cell of its nearest rest vertex; per time code a chunk
    takes the Kabsch fit of the rest vertices within 6 cm of its cell to their simulated positions."""
    from scipy.spatial import cKDTree
    from humanoid_newton.runtime.project_catalog import asset_file
    source_stage = Usd.Stage.Open(str(asset_file('object:project:eai_sofa_cushion_001', 'splats_usd')))  # kept: prims expire with it
    source = source_stage.GetPrimAtPath('/GaussianScene/Splats')
    positions = np.asarray(source.GetAttribute('positions').Get(), float)
    rest, q = cushion['rest'].astype(float), cushion['positions']
    t = cushion['time_s']
    frame_of = [int(np.clip(np.searchsorted(t, times[f]), 0, len(t)-1)) for f in sequence]
    cell = lambda x: tuple(np.floor(x[..., :2]/cell_m).astype(int).T)+((x[..., 2] > 0).astype(int),)
    vertex_cell = list(zip(*cell(rest)))
    owner = cKDTree(rest).query(positions)[1]
    splat_cell = [vertex_cell[v] for v in owner]
    if Path(layer_path).exists():
        Path(layer_path).unlink()
    layer = Sdf.Layer.CreateNew(str(layer_path))
    layer.timeCodesPerSecond = layer.framesPerSecond = stage.GetRootLayer().timeCodesPerSecond
    out = Usd.Stage.Open(layer)
    for path in ('/World', '/World/CushionSplats'):  # typed groups (typeless ones stop animated transforms in OVRTX)
        UsdGeom.Xform.Define(out, path)
    attributes = {}
    for attribute in source.GetAttributes():
        value = attribute.Get()
        per_splat = hasattr(value, '__len__') and not isinstance(value, str) and len(value) == len(positions)
        attributes[attribute.GetName()] = (attribute.GetTypeName(), np.asarray(value) if per_splat else value, per_splat,
                                           type(value))
    cells = sorted(set(splat_cell))
    for k, c in enumerate(cells):
        centre = np.array([(c[0]+.5)*cell_m, (c[1]+.5)*cell_m])
        fit = np.flatnonzero(np.linalg.norm(rest[:, :2]-centre, axis=1) < cell_m/2+.06)
        a = rest[fit]-rest[fit].mean(0)
        xform = UsdGeom.Xform.Define(out, f'/World/CushionSplats/c{k:03d}')
        op = xform.AddTransformOp()
        for code, f in enumerate(frame_of):
            b = q[f, fit].astype(float)
            U, _, Wt = np.linalg.svd(a.T @ (b-b.mean(0)))
            d = np.sign(np.linalg.det(Wt.T @ U.T))
            r = Wt.T @ np.diag([1., 1., d]) @ U.T
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = r, b.mean(0)-r @ rest[fit].mean(0)
            op.Set(Gf.Matrix4d(m.T.tolist()), Usd.TimeCode(code))  # USD: row vectors, translation last row
        sel = np.flatnonzero([sc == c for sc in splat_cell])
        field = out.DefinePrim(f'/World/CushionSplats/c{k:03d}/Gaussians', source.GetTypeName())
        for name, (kind, value, per_splat, cls) in attributes.items():
            if name == 'extent':
                continue
            field.CreateAttribute(name, kind).Set(cls.FromNumpy(np.ascontiguousarray(value[sel])) if per_splat else value)
        reach = 3*float(np.asarray(source.GetAttribute('scales').Get())[sel].max())
        field.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray(
            [Gf.Vec3f(*map(float, positions[sel].min(0)-reach)), Gf.Vec3f(*map(float, positions[sel].max(0)+reach))]))
    print(f'cushion splats: {len(cells)} rigid chunks, {len(set(frame_of))} recorded frames', flush=True)
    layer.Save()
    stage.GetRootLayer().subLayerPaths.append(str(Path(layer_path).resolve()))


def add_cloth_splats_exact(stage, cloth, time_s, config, layer_path, free_from):
    """Still-only reference for add_cloth_splats: every garment's splats placed by the package binding itself
    (Garment.deform on the fine mesh rebuilt from the coarse one) at the recorded frame nearest `time_s`, as one static
    field per garment. `free_from` maps garment name -> time it left the hook (its fold binding then stops using the
    hook). Per-frame arrays would reload in a video; a single still is unaffected."""
    from scipy.spatial.transform import Rotation
    import eai_cloth_runtime as ecr
    import garment_coarse
    from humanoid_newton.runtime.project_catalog import asset_file
    ekrar_scene, _ = ecr._package()
    garments = ekrar_scene.EkrarScene().make_garments(None)
    (stand,) = [i for i in config['instances'] if i['name'] == ecr.STAND]
    R, T = ecr.stand_frame(stand)
    for prim in list(stage.Traverse()):
        if prim.GetName() in CLOTH_COLOURS and '/objects/ekrar_hanging_clothes/' in str(prim.GetPath()):
            UsdGeom.Imageable(prim).MakeInvisible()
    display = Usd.Stage.Open(str(asset_file('object:project:eai_ekrar_hanging_clothes_001', 'newton_usd')))
    import garment_display_colour; garment_display_colour.apply(display)  # default off (HB_GARMENT_COLOUR)
    if Path(layer_path).exists():
        Path(layer_path).unlink()
    layer = Sdf.Layer.CreateNew(str(layer_path))
    layer.timeCodesPerSecond = layer.framesPerSecond = stage.GetRootLayer().timeCodesPerSecond
    out = Usd.Stage.Open(layer)
    for path in ('/World', '/World/ClothSplats'):
        UsdGeom.Xform.Define(out, path)
    f = int(np.argmin(np.abs(cloth['time_s']-time_s)))
    for k, (g, (a, b)) in enumerate(zip(garments, cloth['ranges'])):
        on_hook = cloth['time_s'][f] < free_from.get(g.name, np.inf)
        if g.fold_binding is not None:
            g.fold_binding.contact_provider = lambda on=on_hook: (np.array([0., 0., 0., 0., 0., 0., 1.]), on)
        coarse = garment_coarse.CoarseGarment(*(cloth[f'{name}{k}'] for name in
                                                ('cluster', 'faces', 'triangle', 'weights', 'offset', 'pins')))
        p, cov = g.deform(((coarse.fine(cloth['positions'][f, a:b].astype(float))-T)@R).astype(np.float32))
        p, cov = p@R.T+T, R@cov@R.T
        w, V = np.linalg.eigh(cov)
        V[np.linalg.det(V) < 0, :, 2] *= -1
        quat, scale = Rotation.from_matrix(V).as_quat(), np.sqrt(np.maximum(w, 1e-12))
        source = display.GetPrimAtPath(f'/World/EKRAR/{g.name}/ScanFrame/Gaussians')
        field = out.DefinePrim(f'/World/ClothSplats/{g.name}', source.GetTypeName())
        for attribute in source.GetAttributes():
            name = attribute.GetName()
            if name in ('positions', 'orientations', 'scales', 'extent') or name.startswith(('source:', 'cloth:', 'appearance:')):
                continue
            field.CreateAttribute(name, attribute.GetTypeName()).Set(attribute.Get())
        field.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))
        field.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(Vt.QuatfArray.FromNumpy(quat.astype(np.float32)))
        field.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray.FromNumpy(scale.astype(np.float32)))
        reach = 3*scale.max()
        field.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray(
            [Gf.Vec3f(*map(float, p.min(0)-reach)), Gf.Vec3f(*map(float, p.max(0)+reach))]))
        print(f'{g.name}: {len(p)} splats by the package binding at {cloth["time_s"][f]:.2f} s (on hook: {on_hook})', flush=True)
    layer.Save()
    stage.GetRootLayer().subLayerPaths.append(str(Path(layer_path).resolve()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('walk', type=Path)
    p.add_argument('--resolution', type=int, nargs=2, default=[640, 400])
    p.add_argument('--focal', type=float, default=16.)
    p.add_argument('--cloth-display', choices=('mesh', 'splats', 'splats-exact', 'linen'), default='mesh',
                   help='how simulated garments (cloth_states.npz) are shown: the simulation mesh, the bound scan splats '
                        '(rigid chunks), or (stills, --at-s) the splats placed by the package binding itself')
    p.add_argument('--cloth-min-opacity', type=float, default=0., help='drop garment splats fainter than this (splats display)')
    p.add_argument('--hand-dent', type=float, default=.003, help='splats display: press garment chunks flat where the '
                   'right hand would show inside them, clearance m (0: off)')
    p.add_argument('--hand-dent-min-opacity', type=float, default=.05, help='splats fainter than this do not press')
    p.add_argument('--hand-dent-mode', choices=('cell', 'side', 'chunk'), default='cell', help='cell (default): a chunk '
                   'near the hand split into cells across the cloth, each pressed towards the simulated cloth under it until '
                   'nothing of it lies over the hand, and round the hand\'s footprint; side: each side of a chunk\'s '
                   'tangent plane pressed separately, only as far as frees the splats pressing can free (side_scale); '
                   'chunk (until 2026-10-23): the chunk as a whole to the largest DENT_SCALES entry that clears the hand')
    p.add_argument('--hand-dent-min-scale', type=float, help='least normal scale of a pressed chunk (default: '
                   f'{DENT_SIDE_MIN_SCALE} side, 0 chunk; at 0 a chunk flattens fully and OVRTX does not draw it)')
    p.add_argument('--hand-dent-ring-step', type=float, help='neighbouring chunks at most this much less pressed, two '
                   f'rings (default: {DENT_SIDE_RING_STEP} side, i.e. no spread; {DENT_RING_STEP} chunk)')
    p.add_argument('--no-top-anchor', action='store_true', help='splats display: show the hanging garments\' top as '
                   'simulated, not at the package\'s settled hang')
    p.add_argument('--robot-cameras', action='store_true',
                   help='also render the head and chest D455 views (robot_cameras.mp4), 640x480 like the real ones')
    p.add_argument('--prepare-only', action='store_true', help='write render.usda (and cloth layer), do not render')
    p.add_argument('--at-s', type=float, help='one still per view (still_<view>.png) of the snapshot nearest this time')
    p.add_argument('--mark', nargs=4, action='append', default=[], metavar=('NAME', 'X', 'Y', 'Z'),
                   help='emissive marker sphere at a world point (stills of candidate grasp points)')
    p.add_argument('--view', nargs=7, action='append', default=[], metavar=('NAME', 'EX', 'EY', 'EZ', 'TX', 'TY', 'TZ'),
                   help='extra fixed camera (eye, target in world metres)')
    p.add_argument('--window', nargs=2, type=float, metavar=('FROM_S', 'TO_S'), help='render only these snapshots')
    p.add_argument('--no-default-views', action='store_true', help='render only the --view cameras')
    args = p.parse_args()
    started = time.perf_counter()
    lap = lambda name: print(f'[{time.perf_counter()-started:6.1f} s] {name}', flush=True)
    meta = json.loads((args.walk / 'metadata.json').read_text())
    rows = [json.loads(line) for line in (args.walk / 'states.jsonl').open()]
    if args.at_s is not None:
        rows = [min(rows, key=lambda r: abs(r['sim_time']-args.at_s))]
    if args.window is not None:
        rows = [r for r in rows if args.window[0] <= r['sim_time'] <= args.window[1]]
    route = json.loads((args.walk / 'route_walk.json').read_text())
    labels = meta['body_labels']
    body_q = np.asarray([r['body_q'] for r in rows])  # frames x bodies x 7 (xyz, xyzw)
    times = np.asarray([r['sim_time'] for r in rows])
    sequence = frame_sequence(len(rows))

    config = read_config(meta['scene']['id'])
    # the task's own objects on the shared scene (scene_layouts), e.g. the b3 bottle; older garment runs carry no
    # task_layout but are all clothes-task (b9) runs
    if meta.get('task_layout') or (args.walk/'cloth_states.npz').exists():
        from humanoid_newton.runtime.project_catalog import load_household_task
        from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
        config = apply_task_scene_layout(config, load_household_task(meta.get('task_layout', 'b9')))
    for group in ('instances', 'fixed_objects'):  # objects the replay dropped (eai_real_replay.py --without)
        config[group] = [i for i in config.get(group, []) if i['name'] not in route.get('without', [])]
    for name, x, y, yaw in route.get('place', []):  # the replay's in-memory scene edits (eai_real_replay.py --place)
        (item,) = [i for i in config['instances'] if i['name'] == name]
        item['position_m'][:2] = [float(x), float(y)]
        item['rotation_deg'][2] = float(yaw)
    path = args.walk / 'render.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(len(sequence)-1); stage.SetTimeCodesPerSecond(1)
    scene = AssetSceneBuilder(Manager(), stage)
    scene.builder.begin_world(); build_project_scene(scene, config); scene.builder.end_world()
    scene_labels = scene.builder.body_label
    model = scene.builder.finalize(device='cpu')
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    index = {label: i for i, label in enumerate(labels)}
    static = dict(zip(scene_labels, state.body_q.numpy()))

    def world(label, frame):
        return matrix(body_q[frame, index[label]] if label in index else static[label])

    for label in scene_labels:
        # A body nested under another body prim (the pedal bin's lid and pedal) is authored relative to it.
        parent = label.rsplit('/', 1)[0]
        while parent and parent not in static:
            parent = parent.rsplit('/', 1)[0]
        op = UsdGeom.Xformable(stage.GetPrimAtPath(label))
        op.ClearXformOpOrder()
        op = op.AddTransformOp(opSuffix='native_pose')
        local = lambda frame: world(label, frame) * (world(parent, frame).GetInverse() if parent else Gf.Matrix4d(1.))
        if label in index or parent in index:  # props move with the recorded run
            for code, frame in enumerate(sequence):
                op.Set(local(frame), Usd.TimeCode(code))
        else:
            op.Set(local(0))
    robot = mujoco.MjModel.from_xml_path(str(REPO_ROOT / meta['robot_mjcf']))
    attach_mjcf_visuals(stage, '/World/G1', robot)
    by_name = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(labels) if '/g1/' in label}
    for body in range(1, robot.nbody):
        name = robot.body(body).name
        op = UsdGeom.Xformable(stage.GetPrimAtPath(f'/World/G1/{name}')).AddTransformOp()
        for code, frame in enumerate(sequence):
            op.Set(matrix(body_q[frame, by_name[name]]), Usd.TimeCode(code))
    lap('scene, robot and recorded body poses authored')
    cloth_path = args.walk / 'cloth_states.npz'
    cushion_path = args.walk / 'cushion_states.npz'
    views = {} if args.no_default_views else dict(CUSHION_VIEWS if cushion_path.exists() else VIEWS)
    if cushion_path.exists():
        add_cushion_splats(stage, np.load(cushion_path), times, sequence, args.walk / 'cushion_splats.usdc')
    views.update({name: (tuple(map(float, v[:3])), tuple(map(float, v[3:]))) for name, *v in args.view})
    if cloth_path.exists() and not args.no_default_views:
        (stand,) = [i for i in config['instances'] if i['name'] == 'ekrar_hanging_clothes']
        at = np.asarray(stand['position_m'], float)
        views['clothes'] = tuple(tuple(at+np.asarray(offset)) for offset in CLOTHES_VIEW)
    if cloth_path.exists():  # coupled cloth garments (eai_real_replay.py --cloth): mesh display of the simulation
        result = args.walk / 'result.json'
        events = json.loads(result.read_text()).get('cloth_events', []) if result.exists() else []
        free_from = {e['garment']: e['time_s'] for e in events if e['state'] == 'free' and e['time_s'] is not None}
        if args.cloth_display == 'splats-exact':
            if args.at_s is None:
                raise SystemExit('--cloth-display splats-exact is for stills (--at-s)')
            add_cloth_splats_exact(stage, np.load(cloth_path), args.at_s, config, args.walk / 'cloth_splats_exact.usdc',
                                   free_from)
        elif args.cloth_display == 'splats':
            dent = None if args.hand_dent <= 0 else dict(
                hand=[HandHulls(REPO_ROOT / meta['robot_mjcf'], by_name, prefix) for prefix in DENT_HANDS],
                body=HandHulls(REPO_ROOT / meta['robot_mjcf'], by_name, '', max_vertices=DISPLAY_BODY_HULL_VERTICES),  # every link
                body_q=body_q, clearance=args.hand_dent,
                min_opacity=args.hand_dent_min_opacity, mode=args.hand_dent_mode,
                min_scale=(args.hand_dent_min_scale if args.hand_dent_min_scale is not None
                           else DENT_SIDE_MIN_SCALE if args.hand_dent_mode == 'side'
                           else DENT_CELL_MIN_SCALE if args.hand_dent_mode == 'cell' else 0.),
                ring_step=(args.hand_dent_ring_step if args.hand_dent_ring_step is not None
                           else DENT_SIDE_RING_STEP if args.hand_dent_mode == 'side' else DENT_RING_STEP))
            add_cloth_splats(stage, np.load(cloth_path), times, sequence, config, args.walk / 'cloth_splats.usdc',
                             args.cloth_min_opacity, free_from, dent, anchor_top=not args.no_top_anchor)
        elif args.cloth_display == 'linen':
            add_cloth_linen(stage, np.load(cloth_path), times, sequence)
        else:
            add_cloth_meshes(stage, np.load(cloth_path), times, sequence)
    lap('cloth display authored')
    add_markers(stage, args.mark)
    author_scene_lighting(stage, config)
    products = []
    for i, (eye, target) in enumerate(views.values()):
        camera = add_camera(stage, f'/Render/Camera{i}', eye, target, args.focal)
        products.append(add_product(stage, f'/Render/Product{i}', camera, args.resolution, SAMPLES_PER_STEP, MODE))
    if args.robot_cameras:  # registered D455 mounts on torso_link; they move with the recorded torso pose
        from humanoid_newton.rendering.camera_mounts import optical_pose
        from eai_start_pose_views import APERTURE, FOCAL, RESOLUTION
        for mount in ('head', 'chest'):
            position, rotation = optical_pose(mount)
            camera = UsdGeom.Camera.Define(stage, f'/World/G1/torso_link/{mount}_camera')
            camera.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
            x, y, z, w = rotation.as_quat()
            camera.AddOrientOp().Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
            camera.CreateFocalLengthAttr(FOCAL)
            camera.CreateHorizontalApertureAttr(APERTURE[0]); camera.CreateVerticalApertureAttr(APERTURE[1])
            camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 1000))
            products.append(add_product(stage, f'/Render/Product_{mount}', camera, RESOLUTION, SAMPLES_PER_STEP, MODE))
    apply_splat_render_profile(stage, products)
    from humanoid_newton.rendering.scene_appearance import apply_scene_appearance
    apply_scene_appearance(stage, meta.get('scene_appearance'), Path(stage.GetRootLayer().realPath).parent)
    stage.GetRootLayer().Save()
    lap('render.usda saved')
    if args.prepare_only:
        return
    if args.at_s is not None:
        names = list(views) + (['head', 'chest'] if args.robot_cameras else [])
        for name, image in zip(names, render_still(path, products, args.walk / 'render.log')):
            out = args.walk / f'still_{name}_{rows[0]["sim_time"]:.2f}s.png'
            Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(out)
            print(out, flush=True)
        return

    from gear_sonic.utils.video import H264Writer
    for name in ('video.mp4', 'robot_cameras.mp4'):  # H264Writer runs ffmpeg with -n (never overwrite)
        (args.walk / name).unlink(missing_ok=True)
    trace = route['trace']
    grip, events = None, route.get('cloth', {}).get('events', [])
    if route.get('episode'):  # real-episode replay: right-hand command per 20 ms tick from the walk stage on
        import eai_real_replay
        episode = dict(np.load(REPO_ROOT / route['episode']))
        grip = eai_real_replay.hand_commands(episode, eai_real_replay.held_frames(episode))[:, 0]
        grip = grip[int(round(route.get('from_s', 0.)/.02)):]
        walk_start = next(r['sim_time'] for r in rows if r['stage'] == 'walk')
    pelvis = by_name['pelvis']
    fps = (len(times)-1)/(times[-1]-times[0])
    writer, tiles, next_tile, robot_writer = None, [], 0., None
    for i, images in enumerate(render_frames(path, products, len(rows), args.walk / 'render.log')):
        if args.robot_cameras:
            cameras = np.clip(np.concatenate(images[len(views):], axis=1), 0, 255).astype(np.uint8)
            if robot_writer is None:
                robot_writer = H264Writer(args.walk / 'robot_cameras.mp4', fps, cameras.shape[1], cameras.shape[0])
            robot_writer.write(cameras)
            images = images[:len(views)]
        frame = Image.fromarray(np.clip(np.concatenate(images, axis=1), 0, 255).astype(np.uint8))
        t = float(times[i]); xy = body_q[i, pelvis, :2]
        point = min(trace, key=lambda r: abs(r['t_s'] - (t - 3.))) if trace else None
        text = (f"t {t:5.1f} s  {rows[i]['stage']}  pelvis ({xy[0]:+.2f}, {xy[1]:+.2f})"
                + (f"  waypoint {point['waypoint']}/{len(route['waypoints'])-1}" if point and rows[i]['stage'] == 'walk' else ''))
        if grip is not None:  # INSPIRE command (1 open, 0.5 closed) and the garments' latest states
            tick = int(np.clip((t-walk_start)/.02, 0, len(grip)-1)) if t >= walk_start else 0
            states = {}
            for event in events:
                if event['time_s'] is not None and event['time_s'] <= t:
                    states[event['garment']] = event['state']
            text += f"  R hand cmd {grip[tick]:.2f}" + ''.join(f"  {g} {v}" for g, v in states.items())
        draw = ImageDraw.Draw(frame)
        draw.rectangle([0, 0, frame.width, 20], fill=(0, 0, 0)); draw.text((6, 4), text, fill=(255, 255, 255))
        if writer is None:
            writer = H264Writer(args.walk / 'video.mp4', fps, frame.width, frame.height)
        writer.write(np.asarray(frame))
        if t >= next_tile:
            tiles.append(frame.resize((frame.width//2, frame.height//2))); next_tile += 2.
    writer.release()
    if robot_writer is not None:
        robot_writer.release()
    cols = 4
    w, h = tiles[0].size
    sheet = Image.new('RGB', (w*cols, h*((len(tiles)+cols-1)//cols)))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % cols)*w, (k//cols)*h))
    sheet.save(args.walk / 'contact_sheet.png')
    lap('frames rendered')
    print(args.walk / 'video.mp4', args.walk / 'contact_sheet.png', len(tiles), 'tiles')


if __name__ == '__main__':
    main()
