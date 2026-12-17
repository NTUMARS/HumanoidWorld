"""Build `object:project:butter_roll_okajima_001` from the Sketchfab "ButterRoll(Low Poly, 1.2k Tri)" (okajima, CC BY 4.0).

Source: the Objaverse 1.0 copy of the model, kept unchanged in assets/bundles/sketchfab/butterroll_okajima/. The model
is one mesh with one unlit, photo-baked base colour texture. The builder converts glTF (Y up) to Z up, turns the roll
so its long axis runs along x and its flat base faces -z (principal axes of the vertices; the base is the side whose
convex hull has the larger downward-facing area), stands it on z = 0, scales it to LENGTH_M and writes
- visual/butter_roll_visual.usdc: UsdPreviewSurface with the base colour texture (extracted), constant roughness;
- butter_roll_okajima_001.usda: the rigid body (mass, inertia) referencing the visual, with a convex hull collider.

    PYTHONPATH=src .venv_sim/bin/python -I assets/objects/project/butter_roll_okajima_001/build_usd.py
"""
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

ASSET_DIR = Path(__file__).resolve().parent
REPO = ASSET_DIR.parents[3]
SOURCE_GLB = REPO/'assets/bundles/sketchfab/butterroll_okajima/37ae05c23fe34e3199ee6d2175fbe23f.glb'
SOURCE_SHA256 = '1bb9bce2792129b7ceeaa802bc2a5caf836ad337d11ff33115e7a600834da26b'
SOURCE = {'title': 'ButterRoll(Low Poly, 1.2k Tri)', 'author': 'okajima', 'license': 'CC BY 4.0',
          'url': 'https://sketchfab.com/3d-models/butterrolllow-poly-12k-tri-37ae05c23fe34e3199ee6d2175fbe23f',
          'objaverse': 'allenai/objaverse glbs/000-144/37ae05c23fe34e3199ee6d2175fbe23f.glb'}
LENGTH_M = 0.13  # a Japanese butter roll is about 11-13 cm long, 6-7 cm wide, 4-5 cm high; the source is flatter
# (length : width : height 1 : 0.51 : 0.31), so 13 cm gives 6.6 cm wide and 4.1 cm high
MASS_KG = 0.045  # estimate: butter rolls of this size weigh 35-50 g; not measured
FRICTION = {'static': 0.8, 'dynamic': 0.7, 'restitution': 0.0}  # estimate for a dry bread crust; not measured
ROUGHNESS = 0.8  # matte crust (the source material is unlit with baked shading)
HULL_VOXEL_M = 0.006  # hull vertices merged on this grid before the final hull
BASE_COS = np.cos(np.radians(25.))  # hull faces within 25 deg of straight down count as base area
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def read_glb(path):
    data = Path(path).read_bytes()
    length = struct.unpack('<I', data[12:16])[0]
    gltf = json.loads(data[20:20+length])
    binary = data[20+length+8:]
    return gltf, binary


def accessor(gltf, binary, index):
    a = gltf['accessors'][index]
    view = gltf['bufferViews'][a['bufferView']]
    dtype, width = COMPONENT[a['componentType']], WIDTH[a['type']]
    start = view.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = view.get('byteStride', 0) or np.dtype(dtype).itemsize*width
    raw = np.frombuffer(binary, np.uint8, count=stride*(a['count']-1)+np.dtype(dtype).itemsize*width, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, (a['count'], np.dtype(dtype).itemsize*width), (stride, 1))
    return np.ascontiguousarray(rows).view(dtype).reshape(a['count'], width).squeeze()


def node_matrix(node):
    if 'matrix' in node:
        return np.asarray(node['matrix'], float).reshape(4, 4).T  # glTF is column-major
    m = np.eye(4)
    if 'scale' in node:
        m = np.diag([*node['scale'], 1.])@m
    if 'rotation' in node:
        x, y, z, w = node['rotation']
        r = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        m = np.block([[r, np.zeros((3, 1))], [np.zeros((1, 3)), 1.]])@m
    if 'translation' in node:
        t = np.eye(4)
        t[:3, 3] = node['translation']
        m = t@m
    return m


def world_matrices(gltf):
    out, stack = {}, [(i, np.eye(4)) for i in gltf['scenes'][gltf.get('scene', 0)]['nodes']]
    while stack:
        i, parent = stack.pop()
        m = parent@node_matrix(gltf['nodes'][i])
        out[i] = m
        stack += [(c, m) for c in gltf['nodes'][i].get('children', [])]
    return out


def image(gltf, binary, texture_index):
    view = gltf['bufferViews'][gltf['images'][gltf['textures'][texture_index]['source']]['bufferView']]
    start = view.get('byteOffset', 0)
    return Image.open(io.BytesIO(binary[start:start+view['byteLength']]))


def source_mesh():
    """The roll's mesh in Z-up coordinates of the source model: points, normals, uv, faces, base colour image."""
    digest = hashlib.sha256(SOURCE_GLB.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f'Source GLB differs from the recorded SHA-256: {SOURCE_GLB}')
    gltf, binary = read_glb(SOURCE_GLB)
    worlds = world_matrices(gltf)
    meshes = [(i, n) for i, n in enumerate(gltf['nodes']) if 'mesh' in n]
    if len(meshes) != 1 or len(gltf['meshes'][meshes[0][1]['mesh']]['primitives']) != 1:
        raise ValueError('Expected one mesh node with one primitive')
    index, node = meshes[0]
    primitive = gltf['meshes'][node['mesh']]['primitives'][0]
    m = worlds[index]
    attrs = primitive['attributes']
    p = accessor(gltf, binary, attrs['POSITION']).astype(float)
    n = accessor(gltf, binary, attrs['NORMAL']).astype(float)
    p = (np.c_[p, np.ones(len(p))]@m.T)[:, :3]@Y_UP_TO_Z_UP.T
    n = n@np.linalg.inv(m[:3, :3])@Y_UP_TO_Z_UP.T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv = accessor(gltf, binary, attrs['TEXCOORD_0']).astype(float)
    faces = accessor(gltf, binary, primitive['indices']).astype(np.int64).reshape(-1, 3)
    texture = gltf['materials'][primitive['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
    return p, n, uv, faces, image(gltf, binary, texture), digest


def base_area(points, down):
    """Area of the convex hull's faces whose outward normal is within 25 deg of ``down``."""
    h = ConvexHull(points)
    area = 0.
    for simplex, equation in zip(h.simplices, h.equations):
        if equation[:3]@down >= BASE_COS:
            a, b, c = points[simplex]
            area += .5*np.linalg.norm(np.cross(b-a, c-a))
    return area


def orientation(points):
    """Rotation (rows: new x, y, z) putting the long axis on x and the flat base towards -z, right-handed."""
    centred = points - points.mean(0)
    _, vectors = np.linalg.eigh(np.cov(centred.T))  # ascending variance
    long_axis, short_axis = vectors[:, 2], vectors[:, 0]
    turned = centred@np.stack([long_axis, np.cross(short_axis, long_axis), short_axis])
    if base_area(turned, np.array([0., 0., 1.])) > base_area(turned, np.array([0., 0., -1.])):
        short_axis = -short_axis  # the flatter side is up: turn it over about x
    return np.stack([long_axis, np.cross(short_axis, long_axis), short_axis])


def build_visual(p, n, uv, faces, texture, turn, offset, scale):
    (ASSET_DIR/'visual/textures').mkdir(parents=True, exist_ok=True)
    texture.convert('RGB').save(ASSET_DIR/'visual/textures/butter_roll_basecolor.png')
    stage = Usd.Stage.CreateNew(str(ASSET_DIR/'visual/butter_roll_visual.usdc'))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/ButterRoll')
    stage.SetDefaultPrim(root.GetPrim())
    mat = UsdShade.Material.Define(stage, '/ButterRoll/Looks/crust')
    surface = UsdShade.Shader.Define(stage, '/ButterRoll/Looks/crust/surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(ROUGHNESS)
    surface.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    reader = UsdShade.Shader.Define(stage, '/ButterRoll/Looks/crust/st')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tex = UsdShade.Shader.Define(stage, '/ButterRoll/Looks/crust/diffuseColor_texture')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set('./textures/butter_roll_basecolor.png')
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')  # glTF sampler: REPEAT
    tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    mesh = UsdGeom.Mesh.Define(stage, '/ButterRoll/Geom/roll')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(((p@turn.T-offset)*scale).astype(np.float32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((n@turn.T).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(np.c_[uv[:, 0], 1-uv[:, 1]].astype(np.float32)))  # glTF v runs downwards
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    root.GetPrim().SetCustomDataByKey('source', SOURCE)
    stage.GetRootLayer().Save()


def hull(points):
    """Convex hull of the visual, its vertices merged on a HULL_VOXEL_M grid."""
    first = points[ConvexHull(points).vertices]
    keys = np.floor(first/HULL_VOXEL_M).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    merged = np.array([first[inverse.ravel() == i].mean(0) for i in range(inverse.max()+1)])
    final = ConvexHull(merged)
    faces = final.simplices.copy()
    centre = merged[final.vertices].mean(0)
    for f in faces:  # outward winding
        if np.dot(np.cross(merged[f[1]]-merged[f[0]], merged[f[2]]-merged[f[0]]), merged[f].mean(0)-centre) < 0:
            f[[1, 2]] = f[[2, 1]]
    used = np.unique(faces)
    remap = -np.ones(len(merged), np.int64)
    remap[used] = np.arange(len(used))
    return merged[used], remap[faces], final.volume


def build_physics(points, faces, size):
    stage = Usd.Stage.CreateNew(str(ASSET_DIR/'butter_roll_okajima_001.usda'))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/ButterRoll')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(MASS_KG)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*points.mean(0)))
    s = np.asarray(size)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(MASS_KG*(s[[1, 0, 0]]**2+s[[2, 2, 1]]**2)/12)))  # box estimate
    visual = UsdGeom.Xform.Define(stage, '/ButterRoll/visual')
    visual.GetPrim().GetReferences().AddReference('./visual/butter_roll_visual.usdc')
    physics_material = UsdShade.Material.Define(stage, '/ButterRoll/PhysicsMaterial')
    api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION['static'])
    api.CreateDynamicFrictionAttr(FRICTION['dynamic'])
    api.CreateRestitutionAttr(FRICTION['restitution'])
    collider = UsdGeom.Mesh.Define(stage, '/ButterRoll/collision/hull')
    collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(physics_material, UsdShade.Tokens.fallbackStrength,
                                                                'physics')
    root.GetPrim().SetCustomDataByKey('source', SOURCE)
    stage.GetRootLayer().Save()


def main():
    p, n, uv, faces, texture, digest = source_mesh()
    turn = orientation(p)
    turned = p@turn.T
    low, high = turned.min(0), turned.max(0)
    scale = LENGTH_M/(high[0]-low[0])
    offset = np.array([(low[0]+high[0])/2, (low[1]+high[1])/2, low[2]])
    build_visual(p, n, uv, faces, texture, turn, offset, scale)
    points, hull_faces, volume = hull((turned-offset)*scale)
    size = (high-low)*scale
    build_physics(points, hull_faces, size)
    report = {'source': SOURCE, 'source_sha256': digest, 'triangles': int(len(faces)),
              'size_m': [round(float(v), 4) for v in size], 'scale_from_source': round(float(scale), 6),
              'rotation_rows': np.round(turn, 6).tolist(),
              'hull': {'vertices': len(points), 'faces': len(hull_faces), 'volume_cm3': round(volume*1e6, 1)},
              'base_area_cm2': round(base_area(points, np.array([0., 0., -1.]))*1e4, 1),
              'mass_kg': MASS_KG, 'friction': FRICTION, 'texture_size': list(texture.size)}
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
