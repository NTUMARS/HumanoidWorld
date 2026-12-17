"""Build the registered rigid chip barrel from the owner's Gaussian-splat scan of the real object.

Run explicitly with the simulator Python; runtime loads the resulting USD and never imports this converter. The
source scan stays unchanged under assets/bundles/user/chip_barrel_scan_20261101 (scanned 2026-11-01).

The scan is a room-scale capture around the barrel standing on a table. The converter levels the table (plane fit of
the opaque splats around the barrel), finds the barrel's axis (circle fit of its wall), keeps the splats inside the
barrel's cylinder above the table and writes them, in the barrel's frame, as the visual
(ParticleField3DGaussianSplat, the project's splat display; OVRTX renders it natively). The collider is one straight
48-gon cylinder, 66 mm across (was 66.8 mm from 2026-11-07; the scan's wall circle fit is 68.4 mm); the 5 mm
rolled lip at the top is left out. The barrel is open at the top (the scan sees into it); it is a rigid shell, nothing enters it in the tasks.
The mass is the real robot's barrel, 202 g; friction is not
measured (see FRICTION).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
ASSET_ID = 'object:project:chip_barrel_scan_001'
SOURCE = ROOT/'assets/bundles/user/chip_barrel_scan_20261101/scan/output/ply-result/point_cloud/iteration_100/point_cloud.ply'
OUTPUT = ASSET_DIR/'chip_barrel_scan.usdc'
# The scan's camera orbit centre (poses.json, radius 0.31 m) locates the barrel; its axis is fitted from the wall.
ORBIT_CENTRE_XY = (-.012, -.195)
TABLE_BAND_M, TABLE_ANNULUS_M = (-.475, -.435), (.07, .25)
WALL_SLAB_M = (.04, .18)  # heights above the table used for the axis fit (no table, no rim)
# Below BASE_BLEND_M the table's splats blur into the wall's (the bands read 44 and 40 mm against 36 mm above): the
# straight wall's median radius over WALL_SLAB_M stands in for those bands.
KEEP_MARGIN_M, BAND_M, SIDES, BASE_BLEND_M = .006, .01, 48, .03
MIN_OPACITY, WALL_OPACITY, MAX_SPLAT_SCALE_M = .05, .5, .02
# Kept within each band's radius plus RADIAL_MARGIN_M, from MIN_Z_M up, and below BASE_Z_M only splats smaller than
# BASE_SCALE_M (2026-11-02). Within the rim's 41 mm plus KEEP_MARGIN_M at every height, the table's light-brown
# splats (rgb about 0.8 0.7 0.5) 3-12 mm outside the 36 mm base and the large ones blurred into its lowest 3 cm
# rendered as a fuzzy brown ring round the bottom and an orange fringe on the wall (b6 reviews).
RADIAL_MARGIN_M, MIN_Z_M, BASE_Z_M, BASE_SCALE_M = .003, .006, .03, .006
# 202 g (the real robot's barrel is fixed at 202 g; the empty barrel weighed 124 g on 2026-11-01).
# the extra 78 g is ballast inside at the bottom (the real barrel does not tip from a brush of the
# hand). Mass model: the empty barrel's 124 g split 3 to 1 between the paper tube (at mid height) and its metal bottom
# (not measured), plus the 78 g ballast at the base: wall 93 g, base 109 g, centre of mass at 0.46 of the height
# (0.059 m; static tip angle 32 deg against 21 deg with the earlier 3:1 split of the whole mass); the inertia follows.
EMPTY_KG, BALLAST_KG, EMPTY_WALL_SHARE = .124, .078, .75
MASS_KG = EMPTY_KG + BALLAST_KG
# Display colour: the scan's baked colours (degree-0 SH, displayed 0.5 + 0.28209 dc) read dark beige, median RGB
# 179/160/114 (R-B +60), where the real D455 videos show a warm white barrel (lit 250/241/219, shaded 167/165/151,
# R-B +16..+31; evaluation/runners/task_data/b6/README.md item 8, 2026-11-05). Per-channel gains on the displayed colour (clipped at 1):
# brightness x1.3 and the chroma of the real barrel; (1, 1, 1) keeps the scan's colours. Physics is untouched.
# 2026-11-06 with the head view's colour LUT (assets/robots/g1/camera_look): (1.20, 1.30, 1.68) mapped to 194/206/218, bluer
# than the real's 216/203/184 (ep0) / 200/198/188 (30 episodes); the LUT inverted at 208/200/186 gives these gains.
COLOUR_GAIN_RGB = (1.267, 1.28, 1.552)
WALL_SHARE = EMPTY_KG*EMPTY_WALL_SHARE/MASS_KG
# The visual's shape (owner review 2026-11-02 of the b6 videos: the barrel looked bent, not a cylinder, and a band near
# its bottom was see-through). The scan's band centres drift 6 mm across its height (+3 mm at the bottom to -3.7 mm at
# the top, with up to 5 mm sideways jitter) and its splat centres stand at 31-32 mm radius low on the wall against
# 32-36 mm above: each band of splats is moved onto the straight axis (its circle fit, smoothed over STRAIGHTEN_BANDS
# bands) and, below RIM_Z_M, scaled radially to the straight wall's median radius. Between FILL_Z_M the table hid the
# wall in the scan: those bands kept 30-118 splats (4-9 of 24 sectors empty) against 130-250 above. They are filled to
# the straight wall's mean density with copies of the wall's splats from SOURCE_Z_M, turned about the axis by a random
# angle (seeded) and moved down: texture standing in for the unseen wall, not measured. The collider is unchanged.
# RIM_Z_M .235: the real barrel's rolled rim is its top 1-2 cm (82 mm across against the 72.8 mm wall); at .20 the
# scan's widening from 21 cm up kept the top 5 cm flared (rebuild review 2026-11-02).
STRAIGHTEN_BANDS, RIM_Z_M = 5, .235
FILL_Z_M, SOURCE_Z_M, FILL_SEED = (.015, .095), (.10, .18), 20261102
FRICTION = .5  # paper wall, not measured
# Collider diameter: the owner's 66 mm (2026-11-14; 66.8 mm from 2026-11-07, chosen after replaying the real b6 grasps on 68.4 / 67 mm barrels)
# (debug/reports/inspire_real_alignment_2026-10-15.md); the scan's wall circle fit is 68.4 mm.
COLLIDER_DIAMETER_M = .066
CONTACT_GAP_M = .005  # detection envelope, no force before touching (the INSPIRE fingers, b6 2026-11-01)


def fingerprint(path: Path) -> dict:
    path = path.resolve(strict=True)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size)


def load_ply(path: Path):
    """Original 3DGS point_cloud.ply: log scales, logit opacity, rot (w, x, y, z), f_dc (degree 0)."""
    with open(path, 'rb') as f:
        header = []
        while (line := f.readline().decode().strip()) != 'end_header':
            header.append(line.split())
        count = next(int(h[2]) for h in header if h[:2] == ['element', 'vertex'])
        names = [h[2] for h in header if h[0] == 'property']
        v = np.fromfile(f, dtype=[(n, '<f4') for n in names], count=count)
    g = lambda *n: np.stack([np.asarray(v[k], np.float64) for k in n], axis=1)
    quat = g('rot_1', 'rot_2', 'rot_3', 'rot_0')
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return dict(pos=g('x', 'y', 'z'), scale=np.exp(g('scale_0', 'scale_1', 'scale_2')), quat=quat,
                opacity=1/(1 + np.exp(-np.asarray(v['opacity'], np.float64))), dc=g('f_dc_0', 'f_dc_1', 'f_dc_2'))


def fit_circle(p):
    x, y = p[:, 0], p[:, 1]
    k = np.linalg.lstsq(np.c_[2*x, 2*y, np.ones_like(x)], x*x + y*y, rcond=None)[0]
    return k[:2], float(np.sqrt(k[2] + k[0]**2 + k[1]**2))


def measure(splats):
    """Level frame and barrel geometry: rotation, table origin, axis, wall radii per band, height."""
    from scipy.spatial.transform import Rotation
    pos, opa = splats['pos'], splats['opacity']
    r0 = np.linalg.norm(pos[:, :2] - ORBIT_CENTRE_XY, axis=1)
    table = ((r0 > TABLE_ANNULUS_M[0]) & (r0 < TABLE_ANNULUS_M[1]) & (opa > .6)
             & (pos[:, 2] > TABLE_BAND_M[0]) & (pos[:, 2] < TABLE_BAND_M[1]))
    t = pos[table]
    origin = t.mean(0)
    normal = np.linalg.svd(t - origin)[2][2]
    normal = normal if normal[2] > 0 else -normal
    level = Rotation.align_vectors([[0., 0., 1.]], [normal])[0]
    x = level.apply(pos - origin)
    near = (np.linalg.norm(x[:, :2] - level.apply(np.r_[ORBIT_CENTRE_XY, origin[2]] - origin)[:2], axis=1) < .08)
    wall = near & (opa > WALL_OPACITY) & (x[:, 2] > WALL_SLAB_M[0]) & (x[:, 2] < WALL_SLAB_M[1])
    centre, radius = fit_circle(x[wall])
    for _ in range(4):  # refit on the shell
        d = np.linalg.norm(x[wall, :2] - centre, axis=1)
        centre, radius = fit_circle(x[wall][np.abs(d - radius) < .006])
    radial = np.linalg.norm(x[:, :2] - centre, axis=1)
    shell = (opa > WALL_OPACITY) & (radial < radius + .012) & (radial > radius - .010) & (x[:, 2] > .003)
    height = float(np.percentile(x[shell, 2], 99.5))
    edges = np.arange(0., height + BAND_M, BAND_M)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = shell & (x[:, 2] >= lo) & (x[:, 2] < hi)
        bands.append(float(np.percentile(radial[s], 90)) if s.sum() >= 10 else None)
    filled = np.array([b if b is not None else np.nan for b in bands])
    for i in range(len(filled)):  # a sparse band takes its nearest measured neighbour
        if np.isnan(filled[i]):
            j = np.flatnonzero(~np.isnan(filled))
            filled[i] = filled[j[np.argmin(np.abs(j - i))]]
    lows = edges[:-1]
    straight = float(np.median(filled[(lows >= WALL_SLAB_M[0]) & (lows < WALL_SLAB_M[1])]))
    filled[lows < BASE_BLEND_M] = straight
    return dict(level=level, origin=origin, centre=centre, radius=radius, height=height, edges=edges,
                band_radii=filled, x=x, radial=radial)


def shape_visual(pos, quat, scale, opacity, dc, height):
    """The visual straightened, its straight wall made round at one radius and its unseen low bands filled (see
    STRAIGHTEN_BANDS, RIM_Z_M, FILL_Z_M). ``pos`` in the barrel frame, ``quat`` xyzw; returns the new arrays and a
    report of the bands before and after."""
    from scipy.spatial.transform import Rotation
    pos, quat, scale, opacity, dc = (np.array(a, float) for a in (pos, quat, scale, opacity, dc))
    lows = np.arange(0., height, BAND_M)
    mids = lows + BAND_M/2

    def band_fits(p):
        centres, radii = np.full((len(lows), 2), np.nan), np.full(len(lows), np.nan)
        for i, lo in enumerate(lows):
            wall = (opacity > WALL_OPACITY) & (p[:, 2] >= lo) & (p[:, 2] < lo + BAND_M)
            if wall.sum() >= 10:
                c, r = fit_circle(p[wall])
                centres[i], radii[i] = c, r
        return centres, radii

    def smooth(values):
        out = np.array(values, float)
        good = ~np.isnan(values)
        for i in range(len(values)):
            j = np.flatnonzero(good & (np.abs(np.arange(len(values)) - i) <= STRAIGHTEN_BANDS//2))
            out[i] = np.mean(values[j]) if len(j) else np.nan
        k = np.flatnonzero(~np.isnan(out))
        return np.interp(np.arange(len(out)), k, out[k])

    centres, radii = band_fits(pos)
    before = dict(centre_drift_mm=float(1e3*np.ptp(np.linalg.norm(centres[~np.isnan(radii)], axis=1))),
                  radius_mm=np.round(1e3*radii, 1).tolist())
    cx, cy = smooth(centres[:, 0]), smooth(centres[:, 1])
    pos[:, 0] -= np.interp(pos[:, 2], mids, cx)
    pos[:, 1] -= np.interp(pos[:, 2], mids, cy)
    _, radii = band_fits(pos)
    target = float(np.nanmedian(radii[(lows >= WALL_SLAB_M[0]) & (lows < WALL_SLAB_M[1])]))
    ratio = target/smooth(radii)
    straight = pos[:, 2] < RIM_Z_M
    pos[straight, :2] *= np.interp(pos[straight, 2], mids, ratio)[:, None]
    source = (pos[:, 2] >= SOURCE_Z_M[0]) & (pos[:, 2] < SOURCE_Z_M[1])
    per_band = source.sum()/((SOURCE_Z_M[1] - SOURCE_Z_M[0])/BAND_M)
    rng = np.random.default_rng(FILL_SEED)
    pick = np.flatnonzero(source)
    added = []
    for lo in lows[(lows >= FILL_Z_M[0] - 1e-9) & (lows < FILL_Z_M[1])]:
        top = min(lo + BAND_M, FILL_Z_M[1])
        have = int(((pos[:, 2] >= lo) & (pos[:, 2] < top)).sum())
        need = int(round(per_band*(top - lo)/BAND_M)) - have
        if need <= 0:
            continue
        src = rng.choice(pick, size=need, replace=True)
        turn = Rotation.from_euler('z', rng.uniform(0., 2*np.pi, need)[:, None])
        p = turn.apply(pos[src])
        p[:, 2] = lo + rng.uniform(0., top - lo, need)
        added.append((p, (turn*Rotation.from_quat(quat[src])).as_quat(), scale[src], opacity[src], dc[src]))
    if added:
        pos, quat, scale, opacity, dc = (np.concatenate([a] + [b[k] for b in added])
                                         for k, a in enumerate((pos, quat, scale, opacity, dc)))
    centres, radii = band_fits(pos)
    after = dict(centre_drift_mm=float(1e3*np.ptp(np.linalg.norm(centres[~np.isnan(radii)], axis=1))),
                 radius_mm=np.round(1e3*radii, 1).tolist(), wall_radius_mm=round(1e3*target, 1),
                 filled_splats=int(sum(len(b[0]) for b in added)),
                 band_counts=[int(((pos[:, 2] >= lo) & (pos[:, 2] < lo + BAND_M)).sum()) for lo in lows])
    return pos, quat, scale, opacity, dc, dict(before=before, after=after)


def _prism(rings):
    """Closed convex hull of SIDES-gons [(z, radius)], circumscribed about each circle."""
    import trimesh
    a = np.linspace(0., 2*np.pi, SIDES, endpoint=False)
    circum = 1/np.cos(np.pi/SIDES)  # the polygon's sides touch the circle
    pts = np.vstack([np.c_[r*circum*np.cos(a), r*circum*np.sin(a), np.full(SIDES, z)] for z, r in rings])
    solid = trimesh.Trimesh(pts, process=True).convex_hull
    if not solid.is_watertight or solid.volume <= 0:
        raise ValueError('collision hull must be closed')
    return np.asarray(solid.vertices), np.asarray(solid.faces, np.int32)


def hull(m):
    """One straight 48-gon cylinder, COLLIDER_DIAMETER_M across (the owner's 66 mm, 2026-11-14; the scan's wall circle fit is
    68.4 mm), base to top. One hull over every band's radius was a cone from the base to the rolled rim, 77.2 mm across
    where the hand holds the barrel; the real barrel is straight and only its top 5 mm lip is wider,
    so the lip is left out."""
    r = COLLIDER_DIAMETER_M/2
    return {'hull': _prism([(0., r), (m['height'], r)])}


def mass_properties(m, mass_kg=MASS_KG):
    """Thin wall (WALL_SHARE of ``mass_kg``) of the mean band radius and a bottom disc (the rest)."""
    r, h = float(np.mean(m['band_radii'])), m['height']
    WALL_MASS_KG, BOTTOM_MASS_KG = mass_kg*WALL_SHARE, mass_kg*(1 - WALL_SHARE)
    mass = WALL_MASS_KG + BOTTOM_MASS_KG
    com_z = WALL_MASS_KG*h/2/mass
    izz = WALL_MASS_KG*r*r + BOTTOM_MASS_KG*r*r/2
    ixx = (WALL_MASS_KG*(r*r/2 + h*h/12) + WALL_MASS_KG*(h/2 - com_z)**2
           + BOTTOM_MASS_KG*r*r/4 + BOTTOM_MASS_KG*com_z**2)
    return mass, np.array([0., 0., com_z]), np.array([ixx, ixx, izz])


def build(output: Path = OUTPUT, mass_kg: float = MASS_KG) -> dict:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    from scipy.spatial.transform import Rotation
    splats = load_ply(SOURCE)
    m = measure(splats)
    band = m['band_radii'][np.clip(np.searchsorted(m['edges'], m['x'][:, 2], 'right') - 1, 0, len(m['band_radii']) - 1)]
    scale, z = splats['scale'].max(1), m['x'][:, 2]
    keep = ((m['radial'] < band + RADIAL_MARGIN_M) & (z > MIN_Z_M) & (z < m['height'] + KEEP_MARGIN_M)
            & (splats['opacity'] > MIN_OPACITY) & (scale < MAX_SPLAT_SCALE_M) & ~((z < BASE_Z_M) & (scale > BASE_SCALE_M)))
    pos = m['x'][keep] - np.r_[m['centre'], 0.]
    quat = (m['level']*Rotation.from_quat(splats['quat'][keep])).as_quat()  # xyzw, barrel frame
    pos, quat, scales, opacities, colours, shape = shape_visual(pos, quat, splats['scale'][keep],
                                                               splats['opacity'][keep], splats['dc'][keep],
                                                               m['height'])
    pieces = hull(m)
    mass, com, inertia = mass_properties(m, mass_kg)
    displayed = np.clip((.5 + .28209*np.asarray(colours, np.float64))*np.asarray(COLOUR_GAIN_RGB, np.float64), 0., 1.)
    colours = (displayed - .5)/.28209

    output = Path(output).resolve()
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/ChipBarrel')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(mass)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    visual = stage.DefinePrim('/ChipBarrel/visual', 'ParticleField3DGaussianSplat')
    visual.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pos, np.float32)))
    visual.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(
        Vt.QuatfArray([Gf.Quatf(float(w), float(x), float(y), float(z)) for x, y, z, w in quat]))
    visual.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(scales, np.float32)))
    visual.CreateAttribute('opacities', Sdf.ValueTypeNames.FloatArray).Set(
        Vt.FloatArray.FromNumpy(np.ascontiguousarray(opacities, np.float32)))
    visual.CreateAttribute('radiance:sphericalHarmonicsCoefficients', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colours, np.float32)))
    visual.CreateAttribute('radiance:sphericalHarmonicsDegree', Sdf.ValueTypeNames.Int,
                           variability=Sdf.VariabilityUniform).Set(0)
    visual.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray([Gf.Vec3f(*pos.min(0).tolist()), Gf.Vec3f(*pos.max(0).tolist())]))
    material = UsdShade.Material.Define(stage, '/ChipBarrel/physics_material')
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION)
    api.CreateDynamicFrictionAttr(FRICTION)
    api.CreateRestitutionAttr(0.)
    for name, (vertices, faces) in pieces.items():
        collider = UsdGeom.Mesh.Define(stage, f'/ChipBarrel/collision/{name}')
        collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
        collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        collider.GetPrim().CreateAttribute('newton:maxHullVertices', Sdf.ValueTypeNames.Int).Set(len(vertices))
        collider.GetPrim().CreateAttribute('newton:contactGap', Sdf.ValueTypeNames.Float).Set(CONTACT_GAP_M)
        collider.GetPrim().CreateAttribute('newton:contactMargin', Sdf.ValueTypeNames.Float).Set(0.)
        UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(material, materialPurpose='physics')
    stage.GetRootLayer().Save()

    reopened = Usd.Stage.Open(str(output))
    rigid = [p.GetPath().pathString for p in reopened.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliders = [p.GetPath().pathString for p in reopened.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    if rigid != ['/ChipBarrel'] or sorted(colliders) != sorted(f'/ChipBarrel/collision/{n}' for n in pieces):
        raise ValueError(f'expected one rigid body and the collider pieces: {rigid}, {colliders}')
    allv = np.vstack([v for v, _ in pieces.values()])
    lo, hi = allv.min(0), allv.max(0)
    report = dict(
        asset_id=ASSET_ID, output=fingerprint(output), sources=[fingerprint(SOURCE)],
        level=dict(table_normal_tilt_deg=float(np.degrees(np.arccos(m['level'].inv().apply([0, 0, 1])[2]))),
                   table_origin_scan_m=m['origin'].tolist(), axis_scan_level_xy_m=m['centre'].tolist()),
        wall_radius_fit_m=m['radius'], wall_band_p90_radius_m=m['band_radii'].round(4).tolist(), band_m=BAND_M,
        height_m=m['height'], diameter_m=COLLIDER_DIAMETER_M,
        splats=int(len(pos)), scan_splats_kept=int(keep.sum()), visual_shape=shape,
        collision_pieces={n: dict(vertices=len(v), triangles=len(f)) for n, (v, f) in pieces.items()},
        collision_radius_m=COLLIDER_DIAMETER_M/2, hull_bounds_m=[lo.tolist(), hi.tolist()],
        mass_kg=mass, center_of_mass_m=com.tolist(),
        diagonal_inertia_kg_m2=inertia.tolist(), friction=FRICTION, contact_gap_m=CONTACT_GAP_M,
        static_tip_angle_deg=float(np.degrees(np.arctan2(COLLIDER_DIAMETER_M/2, com[2]))),
        mass_evidence=('The real robot\'s barrel, 202 g' if mass_kg == MASS_KG
                       else f'{1e3*mass_kg:.0f} g: a trial build (--mass-kg), not the weighing'),
        assumptions='The 3:1 wall/bottom split of the mass, friction 0.5 and the uniform wall are not measured',
        origin='bottom centre (the table plane), +Z the barrel axis, open end up', runtime_generation=False,
        colour_gain_rgb=list(COLOUR_GAIN_RGB), displayed_colour_median_rgb=(255*np.median(displayed[opacities > .5], axis=0)).round(0).tolist(),
        colour_evidence='Per-channel gains on the scan colours towards the real videos\' warm white barrel (README item 8, 2026-11-05)')
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--mass-kg', type=float, default=MASS_KG, help='a trial mass (default: the weighing)')
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.mass_kg), indent=2))
