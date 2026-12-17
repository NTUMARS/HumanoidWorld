"""Build `object:project:onigiri_nestaeric_001` from one rice ball of the Sketchfab "Onigiri" model (Nestaeric, CC BY 4.0).

Source: the Objaverse 1.0 copy of the model, kept unchanged in assets/bundles/sketchfab/onigiri_nestaeric/. The builder
takes node `rice001` (five rice meshes) and its child `seaweed001`, drops the wooden board and the other two rice balls,
converts glTF (Y up) to Z up, stands the ball on z = 0 with its thin axis along y, scales it to WIDTH_M and writes
- visual/onigiri_visual.usdc: UsdPreviewSurface specular workflow (roughness = 1 - glossiness), textures extracted;
- onigiri_nestaeric_001.usda: the rigid body (mass, inertia) referencing the visual, with a convex hull collider.

    PYTHONPATH=src .venv_sim/bin/python -I assets/objects/project/onigiri_nestaeric_001/build_usd.py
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
SOURCE_GLB = REPO/'assets/bundles/sketchfab/onigiri_nestaeric/6b52802c8b174df2a09f1775a7c69f89.glb'
SOURCE_SHA256 = '7fd2a9996c4c8bfdab82225f7a0f9c06145822d12c15eabf8510e194b9b9d922'
SOURCE = {'title': 'Onigiri', 'author': 'Nestaeric', 'license': 'CC BY 4.0',
          'url': 'https://sketchfab.com/3d-models/onigiri-6b52802c8b174df2a09f1775a7c69f89',
          'objaverse': 'allenai/objaverse glbs/000-016/6b52802c8b174df2a09f1775a7c69f89.glb'}
WIDTH_M = 0.09  # a convenience-store rice ball; the source ball is 5.5 cm wide
MASS_KG = 0.11  # estimate: about 110 cm3 of pressed rice; not measured
FRICTION = {'static': 0.6, 'dynamic': 0.5, 'restitution': 0.0}  # estimate for cling film over rice; not measured
HULL_VOXEL_M = 0.006  # hull vertices merged on this grid before the final hull
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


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
        t = np.eye(4); t[:3, 3] = node['translation']; m = t@m
    return m


def world_matrices(gltf):
    out, stack = {}, [(i, np.eye(4)) for i in gltf['scenes'][gltf.get('scene', 0)]['nodes']]
    while stack:
        i, parent = stack.pop()
        m = parent@node_matrix(gltf['nodes'][i]); out[i] = m
        stack += [(c, m) for c in gltf['nodes'][i].get('children', [])]
    return out


def image(gltf, binary, texture_index):
    view = gltf['bufferViews'][gltf['images'][gltf['textures'][texture_index]['source']]['bufferView']]
    start = view.get('byteOffset', 0)
    return Image.open(io.BytesIO(binary[start:start+view['byteLength']]))


def material(stage, path, textures, name):
    """Specular workflow: diffuse and specular colour textures, roughness = 1 - glossiness (specGloss alpha)."""
    diffuse, spec_gloss = textures
    files = {f'{name}_diffuse.png': diffuse.convert('RGB'), f'{name}_specular.png': spec_gloss.convert('RGB'),
             f'{name}_roughness.png': Image.fromarray(255-np.asarray(spec_gloss.convert('RGBA'))[..., 3])}
    for file, im in files.items():
        im.save(ASSET_DIR/'visual/textures'/file)
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path+'/surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    reader = UsdShade.Shader.Define(stage, path+'/st')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    for input_name, file, output, kind, space in [('diffuseColor', f'{name}_diffuse.png', 'rgb', Sdf.ValueTypeNames.Float3, 'sRGB'),
                                                  ('specularColor', f'{name}_specular.png', 'rgb', Sdf.ValueTypeNames.Float3, 'sRGB'),
                                                  ('roughness', f'{name}_roughness.png', 'r', Sdf.ValueTypeNames.Float, 'raw')]:
        tex = UsdShade.Shader.Define(stage, f'{path}/{input_name}_texture')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(f'./textures/{file}')
        tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(space)
        tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')  # glTF sampler: REPEAT; UVs leave [0, 1]
        tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        surface.CreateInput(input_name, kind if input_name == 'roughness' else Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.ConnectableAPI(), output)
        tex.CreateOutput(output, kind)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    return mat


def source_parts():
    """Rice and seaweed meshes of `rice001` in Z-up world coordinates of the source model."""
    if hashlib.sha256(SOURCE_GLB.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'Source GLB differs from the recorded SHA-256: {SOURCE_GLB}')
    gltf, binary = read_glb(SOURCE_GLB)
    worlds = world_matrices(gltf)
    names = {n.get('name'): i for i, n in enumerate(gltf['nodes'])}
    parts = []  # (label, material index, points, normals, uv, faces)
    y_up_to_z_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    for parent in ('rice001', 'seaweed001'):
        for child in gltf['nodes'][names[parent]].get('children', []):
            node = gltf['nodes'][child]
            if 'mesh' not in node:
                continue
            m = worlds[child]
            for primitive in gltf['meshes'][node['mesh']]['primitives']:
                attrs = primitive['attributes']
                p = accessor(gltf, binary, attrs['POSITION']).astype(float)
                n = accessor(gltf, binary, attrs['NORMAL']).astype(float)
                p = (np.c_[p, np.ones(len(p))]@m.T)[:, :3]@y_up_to_z_up.T
                n = n@np.linalg.inv(m[:3, :3])@y_up_to_z_up.T
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                uv = accessor(gltf, binary, attrs['TEXCOORD_0']).astype(float)
                faces = accessor(gltf, binary, primitive['indices']).astype(np.int64).reshape(-1, 3)
                parts.append((node['name'], primitive['material'], p, n, uv, faces))
    return gltf, binary, parts


def build_visual(gltf, binary, parts, turn, offset, scale):
    (ASSET_DIR/'visual/textures').mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(ASSET_DIR/'visual/onigiri_visual.usdc'))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Onigiri'); stage.SetDefaultPrim(root.GetPrim())
    materials = {}
    for index, name in ((1, 'rice'), (2, 'seaweed')):
        ext = gltf['materials'][index]['extensions']['KHR_materials_pbrSpecularGlossiness']
        textures = (image(gltf, binary, ext['diffuseTexture']['index']), image(gltf, binary, ext['specularGlossinessTexture']['index']))
        materials[index] = material(stage, f'/Onigiri/Looks/{name}', textures, name)
    for k, (label, mat, p, n, uv, faces) in enumerate(parts):
        mesh = UsdGeom.Mesh.Define(stage, f'/Onigiri/Geom/{label}_{k}')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(((p@turn.T-offset)*scale).astype(np.float32)))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((n@turn.T).astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(np.c_[uv[:, 0], 1-uv[:, 1]].astype(np.float32)))  # glTF v runs downwards
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[mat])
    root.GetPrim().SetCustomDataByKey('source', SOURCE)
    stage.GetRootLayer().Save()


def hull(points):
    """Convex hull of the visual, its vertices merged on a HULL_VOXEL_M grid (fewer than ~150 hull vertices)."""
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
    remap = -np.ones(len(merged), np.int64); remap[used] = np.arange(len(used))
    return merged[used], remap[faces], final.volume


def build_physics(points, faces, volume, size):
    stage = Usd.Stage.CreateNew(str(ASSET_DIR/'onigiri_nestaeric_001.usda'))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Onigiri'); stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(MASS_KG)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*points.mean(0)))
    s = np.asarray(size)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(MASS_KG*(s[[1, 0, 0]]**2+s[[2, 2, 1]]**2)/12)))  # box estimate
    visual = UsdGeom.Xform.Define(stage, '/Onigiri/visual')
    visual.GetPrim().GetReferences().AddReference('./visual/onigiri_visual.usdc')
    physics_material = UsdShade.Material.Define(stage, '/Onigiri/PhysicsMaterial')
    api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION['static']); api.CreateDynamicFrictionAttr(FRICTION['dynamic'])
    api.CreateRestitutionAttr(FRICTION['restitution'])
    collider = UsdGeom.Mesh.Define(stage, '/Onigiri/collision/hull')
    collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(physics_material, UsdShade.Tokens.fallbackStrength, 'physics')
    root.GetPrim().SetCustomDataByKey('source', SOURCE)
    stage.GetRootLayer().Save()
    return volume


def main():
    gltf, binary, parts = source_parts()
    every = np.concatenate([part[2] for part in parts])
    xy = every[:, :2]-every[:, :2].mean(0)
    _, vectors = np.linalg.eigh(np.cov(xy.T))
    thin = vectors[:, 0]  # thin horizontal axis -> y
    yaw = np.arctan2(thin[0], thin[1])
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    turned = every@turn.T
    low, high = turned.min(0), turned.max(0)
    scale = WIDTH_M/(high[0]-low[0])
    offset = np.array([(low[0]+high[0])/2, (low[1]+high[1])/2, low[2]])
    build_visual(gltf, binary, parts, turn, offset, scale)
    points, faces, volume = hull((turned-offset)*scale)
    size = (high-low)*scale
    build_physics(points, faces, volume, size)
    report = {'source': SOURCE, 'source_sha256': SOURCE_SHA256, 'parts': len(parts),
              'triangles': int(sum(len(p[5]) for p in parts)), 'size_m': [round(float(v), 4) for v in size],
              'scale_from_source': round(float(scale), 4), 'hull': {'vertices': len(points), 'faces': len(faces),
              'volume_cm3': round(volume*1e6, 1)}, 'mass_kg': MASS_KG, 'friction': FRICTION}
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
