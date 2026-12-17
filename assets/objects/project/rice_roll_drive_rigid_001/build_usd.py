"""Build the registered flat-base rigid variant without duplicating its source visual.

Run explicitly with the simulator Python. Runtime loads the resulting USD; it never
imports this converter or regenerates geometry. The source soft asset remains intact.

The 50 support-plane envelope is the geometry qualified by the isolated 2026-10-29
CPU placement/drop/push and Newton GPU push checks. Mass/friction are inherited
source assumptions; the inertia assumes a uniform-density convex solid.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
ASSET_ID = 'object:project:rice_roll_drive_rigid_001'
SOURCE_ASSET_ID = 'object:project:rice_roll_drive_001'
OUTPUT = ASSET_DIR / 'rice_roll_rigid.usdc'


def fingerprint(path: Path) -> dict:
    path = path.resolve(strict=True)
    return dict(path=path.relative_to(ROOT).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size)


def collision_geometry(visual_points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return outward-oriented flat-base envelope vertices, triangles and unique edges."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    import trimesh

    visual_points = np.asarray(visual_points, dtype=np.float64)
    if (visual_points.ndim != 2 or visual_points.shape[1] != 3
            or not np.isfinite(visual_points).all()):
        raise ValueError('Visual vertices must be finite N x 3 coordinates in metres')
    directions = [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
    directions += [v for v in itertools.product((-2, -1, 0, 1, 2), repeat=3)
                   if sorted(abs(x) for x in v) == [0, 1, 2]]
    normals = np.asarray(directions, dtype=float)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets = (visual_points @ normals.T).max(axis=0)
    seed = HalfspaceIntersection(np.c_[normals, -offsets], visual_points.mean(0)).intersections
    hull = ConvexHull(seed)
    faces = hull.simplices.copy()
    triangles = seed[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    inward = np.einsum('ij,ij->i', face_normals, hull.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    selected, inverse = np.unique(faces, return_inverse=True)
    points, faces = seed[selected], inverse.reshape(-1, 3).astype(np.int32)
    solid = trimesh.Trimesh(points, faces, process=False)
    if not solid.is_watertight or not solid.is_winding_consistent or solid.volume <= 0:
        raise ValueError('Rigid envelope must be a closed, outward-oriented convex surface')
    edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                             faces[:, [2, 0]])), axis=1), axis=0)
    return points, faces, edges


def geometry_report(points: np.ndarray, faces: np.ndarray, visual_points: np.ndarray,
                    mass_kg: float) -> dict:
    """Measure the collider support patch, uniform-solid inertia and sampled visual error."""
    from scipy.spatial import ConvexHull
    import trimesh

    solid = trimesh.Trimesh(points, faces, process=False)
    inertia = solid.moment_inertia * mass_kg / solid.volume
    support = np.flatnonzero(np.isclose(points[:, 1], points[:, 1].max(), atol=1e-8))
    patch = points[support][:, [0, 2]]
    patch_hull = ConvexHull(patch)
    edge_distances = -(patch_hull.equations[:, :2] @ solid.center_mass[[0, 2]]
                       + patch_hull.equations[:, 2])
    com_height = points[:, 1].max() - solid.center_mass[1]
    source_hull = trimesh.convex.convex_hull(visual_points)
    samples = np.vstack((points, points[faces].mean(axis=1)))
    distances = np.concatenate([trimesh.proximity.closest_point_naive(source_hull, block)[1]
                               for block in np.array_split(samples, max(1, int(np.ceil(len(samples) / 32))))])
    return dict(
        collision_shape='flat-base', support_plane_count=50,
        flat_support_patch=dict(
            local_normal=[0., 1., 0.], width_m=float(np.ptp(patch[:, 0])),
            length_m=float(np.ptp(patch[:, 1])), area_m2=float(patch_hull.volume),
            com_height_m=float(com_height),
            minimum_static_tip_angle_deg=float(np.rad2deg(np.arctan(edge_distances.min() / com_height)))),
        sampled_distance_to_original_visual_hull_max_m=float(distances.max()),
        error_scope='Collider vertices and triangle centres versus original visual convex hull; not a global bound',
        rigid_bodies=1, convex_colliders=1, soft_particles=0, tetrahedra=0,
        collision_vertices=len(points), collision_triangles=len(faces),
        bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
        size_xyz_m=np.ptp(points, axis=0).tolist(), convex_volume_m3=float(solid.volume),
        mass_kg=float(mass_kg), center_of_mass_m=solid.center_mass.tolist(), inertia_kg_m2=inertia.tolist())


def build(output: Path = OUTPUT, *, report_path: Path | None = None) -> dict:
    """Write one rigid USD referencing the original visual and return its dependency report."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    from scipy.spatial.transform import Rotation
    from humanoid_newton.runtime.project_catalog import asset_file

    visual = asset_file(SOURCE_ASSET_ID, 'visual_usd')
    visual_arrays = asset_file(SOURCE_ASSET_ID, 'deformable_visual')
    physics_path = asset_file(SOURCE_ASSET_ID, 'physics_parameters')
    physics = json.loads(physics_path.read_text(encoding='utf-8-sig'))
    with np.load(visual_arrays, allow_pickle=False) as data:
        visual_points = data['vertices'].astype(np.float64)
    points, faces, _ = collision_geometry(visual_points)
    report = geometry_report(points, faces, visual_points, float(physics['mass_kg']))
    moments, axes = np.linalg.eigh(np.asarray(report['inertia_kg_m2']))
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    quat = Rotation.from_matrix(axes).as_quat()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/RiceRollRigid')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(report['mass_kg'])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*report['center_of_mass_m']))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
    skin = UsdGeom.Xform.Define(stage, '/RiceRollRigid/visual')
    skin.GetPrim().GetReferences().AddReference(os.path.relpath(visual, output.parent))
    collider = UsdGeom.Mesh.Define(stage, '/RiceRollRigid/collision/hull')
    collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    # Preserve all authored hull vertices through the native Newton/MuJoCo importer.
    collider.GetPrim().CreateAttribute('newton:maxHullVertices', Sdf.ValueTypeNames.Int).Set(len(points))
    for name in ('newton:contactGap', 'newton:contactMargin'):
        collider.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(0.)
    material = UsdShade.Material.Define(stage, '/RiceRollRigid/physics_material')
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(float(physics['friction']))
    api.CreateDynamicFrictionAttr(float(physics['friction']))
    api.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(material, materialPurpose='physics')
    stage.GetRootLayer().Save()
    report.update(asset_id=ASSET_ID, source_asset=SOURCE_ASSET_ID,
                  output=fingerprint(output), candidate=fingerprint(output),
                  sources=[fingerprint(p) for p in (visual, visual_arrays, physics_path)],
                  friction=float(physics['friction']), visual_geometry_or_textures_changed=False,
                  parameters='Inherited unmeasured nominal mass/friction; uniform hull inertia',
                  visual_reference='Original source visual USD; no mesh, UV, normal or texture copy',
                  runtime_generation=False)
    reopened = Usd.Stage.Open(str(output))
    restored = UsdGeom.Mesh(reopened.GetPrimAtPath('/RiceRollRigid/collision/hull'))
    if (not np.array_equal(np.asarray(restored.GetPointsAttr().Get()), points.astype(np.float32))
            or not np.array_equal(np.asarray(restored.GetFaceVertexIndicesAttr().Get()), faces.ravel())):
        raise ValueError('USD round trip changed rigid collision geometry')
    report['usd_round_trip_geometry_equal'] = True
    report_path = Path(report_path) if report_path is not None else output.parent / 'build_report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))
