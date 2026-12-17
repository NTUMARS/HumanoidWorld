"""Build the registered rigid variant of the owner's Drive chips can without duplicating its visual.

Run explicitly with the simulator Python. Runtime loads the resulting USD; it never imports this converter or
regenerates geometry. The source package stays unchanged under assets/bundles/user/chips_can_tape_001.

The source collides as 192 wall boxes and two end discs so that its cavity stays open; its lid is fixed, so no
object ever enters the cavity and its outside contact equals one convex shell's. One convex hull replaces the 194
colliders (fewer contact points for a grasping hand; the source README notes that MuJoCo's midphase dropped some
inner-wall contacts of the composite). The hull is circumscribed about the source's outer visual meshes (tape, metal
base, lid rim, lid). Mass, centre of mass, inertia and friction are the source's. The origin moves to the can's
bottom (the project's prop convention); the source origin is its height midpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
ASSET_ID = 'object:project:chips_can_tape_rigid_001'
SOURCE_ASSET_ID = 'object:project:chips_can_tape_001'
OUTPUT = ASSET_DIR / 'chips_can_rigid.usdc'
OUTER_MESHES = ('PaperTape', 'MetalBase', 'ClearLidRim', 'ClearLid')
SIDES, BEVEL_SIDES, BEVEL_DEG = 48, 24, (30., 60.)  # hull face directions
# Contact detection envelope of the hull (no force before the surfaces touch): with zero a fast INSPIRE finger was
# found only once it was millimetres inside the 100 g can, and the solver threw the can at up to 13 m/s (b6 smokes
# 2026-11-01 01:51 and 02:17). The margin stays zero.
CONTACT_GAP_M = .005


def fingerprint(path: Path) -> dict:
    path = path.resolve(strict=True)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size)


def hull_directions() -> np.ndarray:
    """Unit normals: SIDES around the axis, BEVEL_SIDES at each bevel elevation above and below, the two ends."""
    a = np.linspace(0., 2*np.pi, SIDES, endpoint=False)
    out = [np.c_[np.cos(a), np.sin(a), np.zeros(SIDES)]]
    b = np.linspace(0., 2*np.pi, BEVEL_SIDES, endpoint=False)+np.pi/BEVEL_SIDES
    for elevation in np.radians(BEVEL_DEG):
        for sign in (-1., 1.):
            out.append(np.c_[np.cos(b)*np.cos(elevation), np.sin(b)*np.cos(elevation),
                             np.full(BEVEL_SIDES, sign*np.sin(elevation))])
    out.append(np.array([[0., 0., 1.], [0., 0., -1.]]))
    return np.vstack(out)


def collision_geometry(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented convex polyhedron circumscribed about `points` (every face plane touches them)."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    import trimesh

    normals = hull_directions()
    offsets = (points @ normals.T).max(axis=0)
    seed = HalfspaceIntersection(np.c_[normals, -offsets], points.mean(0)).intersections
    hull = ConvexHull(seed)
    faces = hull.simplices.copy()
    tri = seed[faces]
    inward = np.einsum('ij,ij->i', np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    used, inverse = np.unique(faces, return_inverse=True)
    vertices, faces = seed[used], inverse.reshape(-1, 3).astype(np.int32)
    solid = trimesh.Trimesh(vertices, faces, process=False)
    if not solid.is_watertight or not solid.is_winding_consistent or solid.volume <= 0:
        raise ValueError('Collision hull must be a closed, outward-oriented convex surface')
    return vertices, faces


def build(output: Path = OUTPUT, *, report_path: Path | None = None) -> dict:
    """Write one rigid USD referencing the source visual and return its dependency report."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    import trimesh
    from humanoid_newton.runtime.project_catalog import asset_file

    source_usd = asset_file(SOURCE_ASSET_ID, 'newton_usd')
    source_json = asset_file(SOURCE_ASSET_ID, 'physics_parameters')
    params = json.loads(source_json.read_text(encoding='utf-8'))
    source = Usd.Stage.Open(str(source_usd))
    root_prim = source.GetDefaultPrim()
    outer = np.vstack([np.asarray(UsdGeom.Mesh(root_prim.GetChild(name)).GetPointsAttr().Get(), np.float64)
                       for name in OUTER_MESHES])
    lift = -float(outer[:, 2].min())  # source origin (height midpoint) to the bottom
    mass_api = UsdPhysics.MassAPI(root_prim)
    mass_kg = float(mass_api.GetMassAttr().Get())
    com = np.asarray(mass_api.GetCenterOfMassAttr().Get(), np.float64)+[0., 0., lift]
    inertia = np.asarray(mass_api.GetDiagonalInertiaAttr().Get(), np.float64)
    principal = mass_api.GetPrincipalAxesAttr().Get()
    vertices, faces = collision_geometry(outer+[0., 0., lift])

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/ChipsCanRigid')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(mass_kg)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    mass.CreatePrincipalAxesAttr(principal)
    # The source visual, unchanged, raised to the bottom origin; its own rigid body and box colliders switched off.
    visual = UsdGeom.Xform.Define(stage, '/ChipsCanRigid/visual')
    visual.AddTranslateOp().Set(Gf.Vec3d(0., 0., lift))
    visual.GetPrim().GetReferences().AddReference(os.path.relpath(source_usd, output.parent))
    visual.GetPrim().SetMetadata('apiSchemas', Sdf.TokenListOp.Create(
        deletedItems=['PhysicsRigidBodyAPI', 'PhysicsMassAPI']))
    stage.OverridePrim('/ChipsCanRigid/visual/Collision').SetActive(False)
    collider = UsdGeom.Mesh.Define(stage, '/ChipsCanRigid/collision/hull')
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
    material = UsdShade.Material.Define(stage, '/ChipsCanRigid/physics_material')
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(float(params['friction']))
    api.CreateDynamicFrictionAttr(float(params['friction']))
    api.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(material, materialPurpose='physics')
    stage.GetRootLayer().Save()

    reopened = Usd.Stage.Open(str(output))
    restored = UsdGeom.Mesh(reopened.GetPrimAtPath('/ChipsCanRigid/collision/hull'))
    if (not np.array_equal(np.asarray(restored.GetPointsAttr().Get()), vertices.astype(np.float32))
            or not np.array_equal(np.asarray(restored.GetFaceVertexIndicesAttr().Get()), faces.ravel())):
        raise ValueError('USD round trip changed the collision hull')
    rigid = [p.GetPath().pathString for p in reopened.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliders = [p.GetPath().pathString for p in reopened.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    if rigid != ['/ChipsCanRigid'] or colliders != ['/ChipsCanRigid/collision/hull']:
        raise ValueError(f'Expected one rigid body and one collider, got {rigid} and {colliders}')
    solid = trimesh.Trimesh(vertices, faces, process=False)
    lo, hi = vertices.min(0), vertices.max(0)
    base = vertices[np.isclose(vertices[:, 2], lo[2], atol=1e-7)]
    base_r = float(np.hypot(base[:, 0], base[:, 1]).min())
    com_h = float(com[2]-lo[2])
    radial = np.hypot(outer[:, 0], outer[:, 1])
    report = dict(
        asset_id=ASSET_ID, source_asset=SOURCE_ASSET_ID, output=fingerprint(output),
        sources=[fingerprint(source_usd), fingerprint(source_json)],
        rigid_bodies=1, convex_colliders=1, collision_vertices=len(vertices), collision_triangles=len(faces),
        hull_face_directions=dict(sides=SIDES, bevel_sides=BEVEL_SIDES, bevel_elevations_deg=list(BEVEL_DEG), ends=2),
        bounds_m=[lo.tolist(), hi.tolist()], size_xyz_m=(hi-lo).tolist(),
        source_outer_radius_max_m=float(radial.max()), source_height_m=float(np.ptp(outer[:, 2])),
        hull_max_radial_excess_m=float(np.hypot(vertices[:, 0], vertices[:, 1]).max()-radial.max()),
        base_inscribed_radius_m=base_r, com_height_m=com_h,
        static_tip_angle_deg=float(np.degrees(np.arctan2(base_r, com_h))),
        hull_volume_m3=float(solid.volume), mass_kg=mass_kg, center_of_mass_m=com.tolist(),
        diagonal_inertia_kg_m2=inertia.tolist(), friction=float(params['friction']),
        origin='bottom centre; local +Z is the can axis (lid up)', origin_lift_from_source_m=lift,
        visual_reference='Source USD referenced unchanged; its RigidBodyAPI/MassAPI deleted and Collision deactivated',
        parameters='Source assumptions (100 g, centre of mass 20 mm below mid-height, source inertia, friction 0.45)',
        contact_gap_m=CONTACT_GAP_M, contact_margin_m=0.,
        runtime_generation=False, usd_round_trip_geometry_equal=True)
    report_path = Path(report_path) if report_path is not None else output.parent/'build_report.json'
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    print(json.dumps(build(parser.parse_args().output), indent=2))
