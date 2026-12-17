"""Convert the official IKEA EKRAR GLB to a PBR, collidable Newton USD."""
from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.cluster.vq import kmeans2
from scipy.spatial import ConvexHull
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'source' / 'official' / 'EKRAR_IKEA_IQP1.glb'
OUT = ROOT / 'assets' / 'EKRAR_Official_PBR_Newton.usdc'
TEXTURES = ROOT / 'assets' / 'textures'
REPORT = ROOT / 'validation' / 'official_asset_report.json'
URL = 'https://web-api.ikea.com/dimma/assets/1.2/10415594/PS01_S01_NV01/iqp1/glb/b02c859e0e0f4076bd94c18931fba7e9-10415594_PS01_S01_NV01_IQP1_2.0.glb?cn=pip'
TEXTURES.mkdir(parents=True, exist_ok=True)

scene = trimesh.load(SOURCE, force='scene')
assert len(scene.geometry) == 1
mesh = next(iter(scene.geometry.values()))
assert isinstance(mesh.visual.material, trimesh.visual.material.PBRMaterial)

# glTF is Y-up. Rotate the official product into the existing Z-up EKRAR frame.
original = np.asarray(mesh.vertices, dtype=np.float64)
points = np.column_stack((-original[:, 0], original[:, 2], original[:, 1]))
scale = 1.69 / np.ptp(points[:, 2])
points *= scale
points[:, 2] -= points[:, 2].min()
ground = points[points[:, 2] < .03, :2]
seeds = np.array([ground[np.argmin(ground[:, 0])],
                  ground[np.argmax(ground[:, 0])],
                  ground[np.argmax(ground[:, 1])]])
centers, labels = kmeans2(ground, seeds, minit='matrix', iter=30)
center = centers.mean(axis=0)
points[:, :2] -= center
foot_centers = centers - center
faces = np.asarray(mesh.faces, dtype=np.int32)
uv = np.asarray(mesh.visual.uv, dtype=np.float32)

mat = mesh.visual.material
for prop, filename in [
    ('baseColorTexture', 'EKRAR_official_basecolor.png'),
    ('metallicRoughnessTexture', 'EKRAR_official_metallicroughness.png'),
    ('normalTexture', 'EKRAR_official_normal.png'),
    ('occlusionTexture', 'EKRAR_official_occlusion.png'),
]:
    getattr(mat, prop).save(TEXTURES / filename)

stage = Usd.Stage.CreateNew(str(OUT))
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
root = UsdGeom.Xform.Define(stage, '/EKRAR')
stage.SetDefaultPrim(root.GetPrim())
root.GetPrim().CreateAttribute('asset:sourceUrl', Sdf.ValueTypeNames.String).Set(URL)
root.GetPrim().CreateAttribute('asset:product', Sdf.ValueTypeNames.String).Set('IKEA EKRAR 104.155.94')
root.GetPrim().CreateAttribute('asset:visualSource', Sdf.ValueTypeNames.String).Set('IKEA product page GLB, height normalized to 1.69 m')
UsdGeom.Scope.Define(stage, '/EKRAR/Looks')
UsdGeom.Scope.Define(stage, '/EKRAR/Visual')
UsdGeom.Scope.Define(stage, '/EKRAR/Colliders')

material = UsdShade.Material.Define(stage, '/EKRAR/Looks/OfficialPBR')
uvreader = UsdShade.Shader.Define(stage, '/EKRAR/Looks/OfficialPBR/UV')
uvreader.CreateIdAttr('UsdPrimvarReader_float2')
uvreader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
pbr = UsdShade.Shader.Define(stage, '/EKRAR/Looks/OfficialPBR/Surface')
pbr.CreateIdAttr('UsdPreviewSurface')
pbr.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.87, .87, .85))
pbr.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0)
pbr.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.34)
pbr.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.5)

def texture(name, filename, space, output, value_type):
    tex = UsdShade.Shader.Define(stage, '/EKRAR/Looks/OfficialPBR/' + name)
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./textures/' + filename))
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(space)
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uvreader.ConnectableAPI(), 'result')
    tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateOutput(output, value_type)
    return tex

base = texture('BaseColor', 'EKRAR_official_basecolor.png', 'sRGB', 'rgb', Sdf.ValueTypeNames.Float3)
pbr.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(base.ConnectableAPI(), 'rgb')
mr = texture('MetallicRoughness', 'EKRAR_official_metallicroughness.png', 'raw', 'g', Sdf.ValueTypeNames.Float)
mr.CreateOutput('b', Sdf.ValueTypeNames.Float)
pbr.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(mr.ConnectableAPI(), 'g')
pbr.CreateInput('metallic', Sdf.ValueTypeNames.Float).ConnectToSource(mr.ConnectableAPI(), 'b')
norm = texture('Normal', 'EKRAR_official_normal.png', 'raw', 'rgb', Sdf.ValueTypeNames.Float3)
norm.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
norm.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
pbr.CreateInput('normal', Sdf.ValueTypeNames.Normal3f).ConnectToSource(norm.ConnectableAPI(), 'rgb')
ao = texture('Occlusion', 'EKRAR_official_occlusion.png', 'raw', 'r', Sdf.ValueTypeNames.Float)
pbr.CreateInput('occlusion', Sdf.ValueTypeNames.Float).ConnectToSource(ao.ConnectableAPI(), 'r')
pbr.CreateOutput('surface', Sdf.ValueTypeNames.Token)
material.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), 'surface')
physics_mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
physics_mat.CreateStaticFrictionAttr(.5)
physics_mat.CreateDynamicFrictionAttr(.38)
physics_mat.CreateRestitutionAttr(.08)

visual = UsdGeom.Mesh.Define(stage, '/EKRAR/Visual/OfficialMesh')
visual.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
visual.CreateFaceVertexCountsAttr([3] * len(faces))
visual.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
visual.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
st = UsdGeom.PrimvarsAPI(visual).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
st.Set(Vt.Vec2fArray.FromNumpy(uv))
UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)

def clip(poly, height, keep_above):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ia, ib = (a[2] >= height), (b[2] >= height)
        if not keep_above:
            ia, ib = not ia, not ib
        if ia:
            out.append(a)
        if ia != ib:
            t = (height - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.asarray(out)

# Clip each visual triangle at horizontal bands before building convex pieces.
# This keeps long, sparse GLB triangles from creating oversized collision hulls.
bands = [0, .32, .64, .78, .9, 1.1, 1.24, 1.4, 1.57, 1.69]
groups = {}
directions = foot_centers / np.linalg.norm(foot_centers, axis=1)[:, None]
for tri in points[faces]:
    for b in range(len(bands) - 1):
        if tri[:, 2].max() < bands[b] or tri[:, 2].min() > bands[b+1]:
            continue
        poly = clip(tri, bands[b], True)
        if len(poly) < 3:
            continue
        poly = clip(poly, bands[b+1], False)
        if len(poly) < 3:
            continue
        sector = -1 if bands[b] >= 1.1 and bands[b+1] <= 1.24 else int(np.argmax(directions @ poly[:, :2].mean(axis=0)))
        groups.setdefault((b, sector), []).extend(poly)

colliders = []
for (band, sector), verts in sorted(groups.items()):
    vertices = np.unique(np.round(verts, 6), axis=0)
    if len(vertices) < 4:
        continue
    try:
        hull = ConvexHull(vertices)
    except Exception:
        continue
    # Consistent outward winding is required by the plane contact path.
    triangles = hull.simplices.copy()
    normals = np.cross(vertices[triangles[:,1]]-vertices[triangles[:,0]],
                       vertices[triangles[:,2]]-vertices[triangles[:,0]])
    inward = np.einsum('ij,ij->i', normals, hull.equations[:,:3]) < 0
    triangles[inward,1], triangles[inward,2] = triangles[inward,2].copy(), triangles[inward,1].copy()
    name = f'Band_{band:02d}_Center' if sector == -1 else f'Band_{band:02d}_Leg_{sector+1}'
    path = '/EKRAR/Colliders/' + name
    c = UsdGeom.Mesh.Define(stage, path)
    c.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    c.CreateFaceVertexCountsAttr([3] * len(triangles))
    c.CreateFaceVertexIndicesAttr(triangles.ravel().tolist())
    c.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    c.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr('convexHull')
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(material, materialPurpose='physics')
    colliders.append((path,vertices,hull))

for i, (x,y) in enumerate(foot_centers, 1):
    c = UsdGeom.Cylinder.Define(stage, f'/EKRAR/Colliders/FootSole_{i}')
    c.CreateRadiusAttr(.006)
    c.CreateHeightAttr(.003)
    c.CreateAxisAttr(UsdGeom.Tokens.z)
    c.AddTranslateOp().Set(Gf.Vec3d(float(x),float(y),.0015))
    c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    c.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(material, materialPurpose='physics')

body = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
body.CreateRigidBodyEnabledAttr(True)
mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
mass.CreateMassAttr(2.6)
mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,.93))
root.GetPrim().CreateAttribute('physical:massEstimated', Sdf.ValueTypeNames.Bool).Set(True)
stage.GetRootLayer().Save()

signed = np.min(np.array([(points @ hull.equations[:,:3].T + hull.equations[:,3]).max(axis=1)
                          for _,_,hull in colliders]), axis=0)
report = {'source_url': URL, 'source_glb': str(SOURCE), 'asset_usd': str(OUT),
          'visual_vertices': len(points), 'visual_triangles': len(faces),
          'collider_count': len(colliders)+3, 'height_m': float(np.ptp(points[:,2])),
          'foot_centers_m': foot_centers.tolist(), 'estimated_mass_kg': 2.6,
          'max_vertex_outside_collision_m': float(signed.max()),
          'vertices_within_0_1mm': int(np.count_nonzero(signed <= .0001)),
          'source_material_maps': ['baseColor','metallicRoughness','normal','occlusion']}
REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
