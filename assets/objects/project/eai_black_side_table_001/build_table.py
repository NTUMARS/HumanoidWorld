"""Author a stand-in for the black round side table in the eai room (user photos, 2026-10-17) as a Newton rigid body.

Look from the photos: black glass round top with a chrome rim, a chrome ring on the floor, one vertical and one
diagonal chrome rod joining them (a C/Z side table). Dimensions are estimates from the photos (no measurement):
top diameter 0.40 m at 0.56 m, base ring 0.38 m. It is an obstacle for the clothes task, not a manipulated object.

- Visual: top disc (dark glossy), rim torus, base torus and two rods (chrome).
- Collision: convex hulls of the top disc, each rod and the base ring (a 12 mm-high disc); guide purpose.
- Mass 5.0 kg (engineering estimate for a glass-top steel side table).

    PYTHONPATH=src .venv_sim/bin/python assets/objects/project/eai_black_side_table_001/build_table.py
"""
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
NAME = 'eai_black_side_table_001'
TOP_RADIUS, TOP_Z, TOP_THICKNESS = .20, .56, .010
BASE_RADIUS, TUBE_RADIUS = .19, .006
MASS_KG = 5.
TOP_COLOR, CHROME_COLOR = (.015, .015, .016), (.80, .80, .82)


def torus(major, minor, z, segments=96, sides=16):
    u, v = np.meshgrid(np.linspace(0, 2*np.pi, segments, endpoint=False), np.linspace(0, 2*np.pi, sides, endpoint=False),
                       indexing='ij')
    points = np.stack([(major+minor*np.cos(v))*np.cos(u), (major+minor*np.cos(v))*np.sin(u), z+minor*np.sin(v)], -1)
    faces = [(i*sides+j, ((i+1) % segments)*sides+j, ((i+1) % segments)*sides+(j+1) % sides, i*sides+(j+1) % sides)
             for i in range(segments) for j in range(sides)]
    return points.reshape(-1, 3), faces


def tube(a, b, radius, sides=16):
    """Closed cylinder between points a and b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = (b-a)/np.linalg.norm(b-a)
    e1 = np.cross(axis, [1., 0., 0.] if abs(axis[0]) < .9 else [0., 1., 0.]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    ring = [radius*(np.cos(t)*e1+np.sin(t)*e2) for t in np.linspace(0, 2*np.pi, sides, endpoint=False)]
    points = np.array([a+r for r in ring]+[b+r for r in ring]+[a, b])
    n = sides
    faces = [(k, (k+1) % n, n+(k+1) % n, n+k) for k in range(n)]
    faces += [(2*n, (k+1) % n, k) for k in range(n)]+[(2*n+1, n+k, n+(k+1) % n) for k in range(n)]
    return points, faces


def disc(radius, z0, z1, segments=96):
    t = np.linspace(0, 2*np.pi, segments, endpoint=False)
    ring = np.stack([radius*np.cos(t), radius*np.sin(t)], -1)
    points = np.vstack([np.c_[ring, np.full(segments, z0)], np.c_[ring, np.full(segments, z1)], [[0, 0, z0], [0, 0, z1]]])
    n = segments
    faces = [(k, (k+1) % n, n+(k+1) % n, n+k) for k in range(n)]
    faces += [(2*n, (k+1) % n, k) for k in range(n)]+[(2*n+1, n+k, n+(k+1) % n) for k in range(n)]
    return points, faces


def define_mesh(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def material(stage, path, color, roughness, metallic):
    look = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return look


def build():
    path = HERE/f'{NAME}.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, f'/{NAME}')
    stage.SetDefaultPrim(root.GetPrim())
    top_look = material(stage, f'/{NAME}/materials/black_glass', TOP_COLOR, .08, 0.)
    chrome_look = material(stage, f'/{NAME}/materials/chrome', CHROME_COLOR, .12, 1.)
    top_z0 = TOP_Z-TOP_THICKNESS
    rod_top, rod_base = TOP_RADIUS-.015, BASE_RADIUS
    rods = {'vertical_rod': ((rod_top, 0., top_z0), (rod_base, 0., TUBE_RADIUS)),
            'diagonal_rod': ((rod_top, 0., top_z0), (-rod_base, 0., TUBE_RADIUS))}
    parts = {'top': (disc(TOP_RADIUS-.004, top_z0, TOP_Z), top_look),
             'top_rim': (torus(TOP_RADIUS-.004, .005, TOP_Z-TOP_THICKNESS/2), chrome_look),
             'base_ring': (torus(BASE_RADIUS, TUBE_RADIUS, TUBE_RADIUS), chrome_look)}
    parts.update({name: (tube(a, b, TUBE_RADIUS), chrome_look) for name, (a, b) in rods.items()})
    for name, ((points, faces), look) in parts.items():
        mesh = define_mesh(stage, f'/{NAME}/visual/{name}', points, faces)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    hulls = {'top': disc(TOP_RADIUS, top_z0, TOP_Z, 32), 'base': disc(BASE_RADIUS+TUBE_RADIUS, 0., 2*TUBE_RADIUS, 32)}
    hulls.update({name: tube(a, b, TUBE_RADIUS, 8) for name, (a, b) in rods.items()})
    for name, (points, faces) in hulls.items():
        hull = define_mesh(stage, f'/{NAME}/physics/{name}_hull', points, faces)
        hull.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(hull.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(hull.GetPrim()).CreateApproximationAttr().Set('convexHull')
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(MASS_KG)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(.03, 0., .30))
    r, h = TOP_RADIUS, TOP_Z
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(MASS_KG*np.array([(3*r*r+h*h)/12, (3*r*r+h*h)/12, r*r/2]))))
    stage.GetRootLayer().Save()
    report = {'usd': str(path.relative_to(HERE.parents[3])), 'top_diameter_m': 2*TOP_RADIUS, 'height_m': TOP_Z,
              'base_ring_diameter_m': 2*BASE_RADIUS, 'mass_kg': MASS_KG, 'collision_hulls': list(hulls)}
    (HERE/'build_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    build()
