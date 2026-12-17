"""table_clean_079.py (A8, 079, the microwave on the dining table's north end): clear the table's
north half of the bag, the phone and the bag's shadow; the vase of flowers at the south end stays. Splats hidden in
the render's world frame (visual.usda), a table-white patch under the cleared area fills the holes the bag leaves in
the top, and the scan's collision columns of the bag are cut down to the table top.

    .venv_sim/bin/python evaluation/runners/task_data/a8/tools/table_clean_079.py assets/scenes/project/hws_079_a8

Writes splat_cleanup.usdc (git-ignored, so fetch_079_scene.py runs this after the download) and table_patch.usda; the
collision.usda cut is already in Git (a second run cuts nothing). Deterministic: from the pinned 079 scan it gives
the evaluated splat_cleanup.usdc (22,141 splats hidden in chunks 1, 4, 7 and 8; compared).
"""
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial import ConvexHull


class Poly:
    def __init__(self, v):
        self.v = np.asarray(v, float)

    def contains_points(self, q):
        q = np.atleast_2d(np.asarray(q, float)); x, y = q[:, 0], q[:, 1]
        inside = np.zeros(len(q), bool)
        v = self.v; w = np.roll(v, -1, 0)
        for (x1, y1), (x2, y2) in zip(v, w):
            c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1)*(y - y1)/((y2 - y1) if y2 != y1 else 1e-12) + x1)
            inside ^= c
        return inside

    def contains_point(self, p):
        return bool(self.contains_points([p])[0])

D = Path(sys.argv[1])
VIS = str(D/'visual.usda')
C0 = 0.28209479177387814
CLEAR = (-1.97, -1.10, -1.93, -1.20)   # x0, x1, y0, y1: the north half (the vase stands at y < -1.94)
TOP = 0.772                            # the table top as the splats show it
BODY = (-1.75, -1.31, -1.64, -1.32, 0.777, 1.022)  # the microwave at (-1.53, -1.48, 0.772) yaw 180, less 5 mm

st = Usd.Stage.Open(VIS)
pts, lum = [], []
prims = [p for p in st.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat']
cache = {}
for prim in prims:
    q = np.asarray(prim.GetAttribute('positions').Get(), float)
    M = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
    P = (np.c_[q, np.ones(len(q))] @ M)[:, :3]
    near = (P[:, 0] > -2.2) & (P[:, 0] < -0.9) & (P[:, 1] > -2.7) & (P[:, 1] < -1.0) & (P[:, 2] > 0.6) & (P[:, 2] < 1.3)
    if not near.any():
        continue
    sh = np.asarray(prim.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), float)
    n = (prim.GetAttribute('radiance:sphericalHarmonicsDegree').Get() + 1)**2
    L = (0.5 + C0*sh.reshape(len(q), n, 3)[:, 0]) @ np.array([.299, .587, .114])
    cache[prim.GetPath()] = (P, L, prim)
    k = near & (P[:, 2] > TOP - .017) & (P[:, 2] < TOP + .013) & (L > .75)
    pts.append(P[k, :2])
top_xy = np.concatenate(pts)
hull = top_xy[ConvexHull(top_xy).vertices]
c = hull.mean(0)
hull = c + (hull - c)*(1 - .012/np.linalg.norm(hull - c, axis=1))[:, None]   # 1.2 cm inside the edge
table = Poly(hull)
wide = Poly(c + (hull - c)*(1 + .12/np.linalg.norm(hull - c, axis=1))[:, None])  # 12 cm out past the edge (the hull is cut short where the bag lay)
inner = Poly(c + (hull - c)*(1 - .035/np.linalg.norm(hull - c, axis=1))[:, None])  # the top away from its rounded rim
inner2 = Poly(c + (hull - c)*(1 - .09/np.linalg.norm(hull - c, axis=1))[:, None])
print('table hull x', hull[:, 0].min().round(3), hull[:, 0].max().round(3), 'y', hull[:, 1].min().round(3), hull[:, 1].max().round(3))

# the table's white: its bright top splats (the scan's veins and shadows are what made the refill look mottled)
wsamp = []
for P, L, prim in cache.values():
    k = (np.abs(P[:, 2] - TOP) < .012) & (L > .80) & table.contains_points(P[:, :2])
    if k.any():
        sh = np.asarray(prim.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), float)
        wsamp.append(0.5 + C0*sh.reshape(len(P), -1, 3)[k, 0])
WHITE = np.median(np.concatenate(wsamp), 0)
WHITE_DC = ((WHITE - 0.5)/C0).astype(np.float32)
print('table white', WHITE.round(3))
VASE_FOOT = (-1.62, -1.36, -2.30, -1.98)
# the table's real outline, measured on the raw top splats: straight long sides at x -1.925 / -1.115 from
# y -2.38 to -1.35, both short ends shallow circular arcs, apexes y -2.522 (south) and -1.218 (north) at x -1.52
XL, XR, XC = -1.925, -1.115, -1.52
YSS, YNS, YS, YN = -2.38, -1.35, -2.522, -1.218
def outline(grow=0.):
    """Counter-clockwise: the south arc west to east, the east side, the north arc east to west, the west side."""
    h = (XR - XL)/2 + grow
    def arc(apex_y, side_y, sign):
        sag = abs(side_y - apex_y)
        r = (h**2 + sag**2)/(2*sag)
        cy = apex_y - sign*r              # the centre on the far side of the apex
        return [(XC + t, cy + sign*np.sqrt(r**2 - t**2)) for t in np.linspace(-h, h, 40)]
    south = arc(YS - grow, YSS, -1)       # x west -> east
    north = arc(YN + grow, YNS, 1)[::-1]  # x east -> west
    return np.array(south + north)
slab = Poly(outline(.004))     # the table's real edge
rimband = Poly(outline(.05))
vs = []
for P, L, prim in cache.values():
    k = (np.hypot(P[:, 0] + 1.50, P[:, 1] + 2.12) < .15) & (P[:, 2] > TOP + .03) & (P[:, 2] < TOP + .16)
    vs.append(P[k, :2])
VC = np.median(np.concatenate(vs), 0)
print('vase centre', VC.round(3))
whole = Poly(c + (hull - c)*(1 + .010/np.linalg.norm(hull - c, axis=1))[:, None])
layer = Sdf.Layer.CreateAnonymous('splat_cleanup.usdc')  # visual.usda's stage already holds its sublayers' identifiers: export at the end
hid = 0
recol = 0
for path, (P, L, prim) in cache.items():
    inclear = (P[:, 0] > CLEAR[0]) & (P[:, 0] < CLEAR[1]) & (P[:, 1] > CLEAR[2]) & (P[:, 1] < CLEAR[3])
    ontable = inclear & table.contains_points(P[:, :2])
    above = ontable & (P[:, 2] > TOP + .006) & (P[:, 2] < 1.10)                  # the bag, its straps, the phone
    shadow = inclear & inner.contains_points(P[:, :2]) & (P[:, 2] > TOP - .06) & (P[:, 2] <= TOP + .006)  # the top layer here: refilled from clean marble
    rim = inclear & ~ontable & wide.contains_points(P[:, :2]) & (P[:, 2] > 0.55) & (P[:, 2] < TOP + .08) & (L < .30)  # the strap over the edge
    body = ((P[:, 0] > BODY[0]) & (P[:, 0] < BODY[1]) & (P[:, 1] > BODY[2]) & (P[:, 1] < BODY[3])
            & (P[:, 2] > BODY[4]) & (P[:, 2] < BODY[5]))
    strap = ((P[:, 0] > -1.36) & (P[:, 0] < -1.08) & (P[:, 1] > -1.50) & (P[:, 1] < -1.15) & (P[:, 2] > 0.45)
             & (P[:, 2] < 0.86) & (L < .30))  # the bag's strap hanging under the table's east edge
    corner = (inclear & wide.contains_points(P[:, :2]) & (P[:, 1] > -1.46) & (P[:, 2] > 0.70) & (P[:, 2] < TOP + .09)
              & (L < .45))  # grey bag remnants on the north rim (no chairs there; the white rim is luma > .75)
    hide = above | shadow | body | rim | strap | corner
    vase = (P[:, 0] > VASE_FOOT[0]) & (P[:, 0] < VASE_FOOT[1]) & (P[:, 1] > VASE_FOOT[2]) & (P[:, 1] < VASE_FOOT[3])
    in_slab = slab.contains_points(P[:, :2])
    near_vase = np.hypot(P[:, 0] - VC[0], P[:, 1] - VC[1]) < .055
    hide = hide | (in_slab & (P[:, 2] > TOP - .06) & (P[:, 2] < TOP + .004))  # the whole scanned top: a clean slab replaces it
    hide = hide | (in_slab & (P[:, 2] >= TOP + .004) & (P[:, 2] < TOP + .15) & ~near_vase)  # floaters over the top (not the vase)
    hide = hide | (rimband.contains_points(P[:, :2]) & ~in_slab & (P[:, 2] > TOP - .03) & (P[:, 2] < TOP + .03))  # the scanned rim past the slab
    white = np.zeros(len(P), bool)
    probe = (np.abs(P[:, 0] + 1.295) < .01) & (np.abs(P[:, 1] + 1.258) < .01) & (np.abs(P[:, 2] - .785) < .01)
    if probe.any():
        print('probe', path.name, 'hidden', int(hide[probe].sum()), 'of', int(probe.sum()), 'ontable', int(ontable[probe].sum()), 'rim', int(rim[probe].sum()))
    if not (hide.any() or white.any()):
        continue
    hid += int(hide.sum())
    recol += int(white.sum())
    spec = Sdf.CreatePrimInLayer(layer, path)
    spec.specifier = Sdf.SpecifierOver
    op = np.asarray(prim.GetAttribute('opacities').Get(), np.float32).copy()
    op[hide] = 0.
    Sdf.AttributeSpec(spec, 'opacities', Sdf.ValueTypeNames.FloatArray).default = Vt.FloatArray(op.tolist())
    if white.any():
        shc = np.asarray(prim.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), np.float32).reshape(len(P), -1, 3).copy()
        shc[white, 0] = WHITE_DC
        shc[white, 1:] = 0.
        Sdf.AttributeSpec(spec, 'radiance:sphericalHarmonicsCoefficients', Sdf.ValueTypeNames.Float3Array).default = Vt.Vec3fArray.FromNumpy(shc.reshape(-1, 3))
layer.Export(str(D/'splat_cleanup.usdc'))
print('splats hidden', hid, 'recoloured white', recol)

# the table's own white (bright top splats of the north half)
samp = []
for P, L, prim in cache.values():
    k = (P[:, 1] > -2.4) & (P[:, 1] < -1.2) & (np.abs(P[:, 2] - TOP) < .012) & (L > .78) & table.contains_points(P[:, :2])
    if k.any():
        sh = np.asarray(prim.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), float)
        n = (prim.GetAttribute('radiance:sphericalHarmonicsDegree').Get() + 1)**2
        samp.append((0.5 + C0*sh.reshape(len(P), n, 3)[k, 0]))
rgb = np.clip(WHITE, 0, 1)  # the patch under the refill: the same white
print('table rgb', rgb.round(3))

# the slab: the table's outline (1 cm out from the scanned top's hull), its top 2 mm above the splats' top, 1.5 cm thick
ring = outline(0.)  # counter-clockwise: the south arc west to east, the north arc east to west
zt, zb = TOP + .002, TOP - .013
vis = Usd.Stage.Open(VIS)
Minv = np.linalg.inv(np.array(UsdGeom.Xformable(vis.GetPrimAtPath('/Scene')).ComputeLocalToWorldTransform(0)))
n_r = len(ring)
world = np.r_[np.c_[ring, np.full(n_r, zt)], np.c_[ring, np.full(n_r, zb)]]
local = (np.c_[world, np.ones(len(world))] @ Minv)[:, :3]
pl = Sdf.Layer.CreateAnonymous('table_patch.usda')
ps = Usd.Stage.Open(pl)
ps.SetDefaultPrim(ps.OverridePrim('/Scene'))
mesh = UsdGeom.Mesh.Define(ps, '/Scene/A8TableTop')
mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in local]))
faces = [list(range(n_r)), list(range(2*n_r - 1, n_r - 1, -1))] + [[i, n_r + i, n_r + (i + 1) % n_r, (i + 1) % n_r] for i in range(n_r)]
mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])  # ConvexHull 2-D vertices run counter-clockwise: the top faces up
mesh.CreateSubdivisionSchemeAttr('none')
mesh.CreateDoubleSidedAttr(True)
mat = UsdShade.Material.Define(ps, '/Scene/A8TableTop/White')
sh = UsdShade.Shader.Define(ps, '/Scene/A8TableTop/White/Surface')
sh.CreateIdAttr('UsdPreviewSurface')
sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.35)  # a sintered-stone top: a soft sheen
mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
pl.Export(str(D/'table_patch.usda'))
print('slab outline vertices', n_r)

# collision: the scan's columns standing up through the cleared table top cut down to it
cs = Usd.Stage.Open(str(D/'collision.usda'))
cut = 0
for p in cs.TraverseAll():
    if p.GetTypeName() != 'Cube' or not p.IsActive():
        continue
    t, s = p.GetAttribute('xformOp:translate').Get(), p.GetAttribute('xformOp:scale').Get()
    if t is None or s is None:
        continue
    t, s = np.array(t), np.array(s)
    lo, hi = t - s/2, t + s/2
    cx, cy = t[0], t[1]
    if CLEAR[0] < cx < CLEAR[1] and CLEAR[2] < cy < CLEAR[3] and hi[2] > TOP + .005 and lo[2] < TOP and table.contains_point((cx, cy)):
        nz = TOP - lo[2]
        p.GetAttribute('xformOp:scale').Set(Gf.Vec3f(float(s[0]), float(s[1]), float(nz)))
        p.GetAttribute('xformOp:translate').Set(Gf.Vec3d(float(t[0]), float(t[1]), float(lo[2] + nz/2)))
        cut += 1
cs.GetRootLayer().Save()
print('collision columns cut to the top', cut)
