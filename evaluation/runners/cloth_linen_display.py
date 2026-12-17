"""Linen mesh display of the simulated garments: a fine linen mesh instead of the scan splats, which sit as a 2-3 cm
shell around the physics sheet and hide or bury the hand.

The display mesh is one Loop subdivision of the physics mesh: a fixed sparse matrix maps simulated vertices to display
vertices, so what is shown is exactly the simulated surface, smoothed. Texture coordinates are a planar projection of
the first recorded (hanging) shape: vertical along z, horizontal along the garment's widest horizontal axis, in tiles
of the linen scan's physical size. Material: UsdPreviewSurface with the Poly Haven "Rough Linen" scan (CC0) tinted to
each garment's scan colour (assets/bundles/user/eai_clothes_task_001/linen/provenance.json). No normal map: connected
to UsdPreviewSurface `normal` it rendered the garments black in OVRTX; the weave shading is in the albedo.
"""
import numpy as np
from scipy.sparse import coo_matrix

from humanoid_newton.runtime.project_catalog import REPO_ROOT

LINEN = REPO_ROOT/'assets/bundles/user/eai_clothes_task_001/linen'
TILE_M = .27  # the scan's physical tile size


def loop_subdivision(faces, n):
    """One Loop step for a triangle mesh with boundaries: (W, new faces), new positions = W @ old positions."""
    faces = np.asarray(faces, np.int64)
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, inverse, count = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    boundary = count == 1
    opposite = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])  # the corner opposite each face edge
    rows, cols, vals = [], [], []
    for k, (a, b) in enumerate(edges):  # edge points
        if boundary[k]:
            rows += [n+k]*2; cols += [a, b]; vals += [.5, .5]
        else:
            rows += [n+k]*2; cols += [a, b]; vals += [3/8, 3/8]
    for i, k in enumerate(inverse):
        if not boundary[k]:
            rows.append(n+k); cols.append(opposite[i]); vals.append(1/8)
    neighbours = [set() for _ in range(n)]
    boundary_neighbours = [set() for _ in range(n)]
    for (a, b), on_boundary in zip(edges, boundary):
        neighbours[a].add(b); neighbours[b].add(a)
        if on_boundary:
            boundary_neighbours[a].add(b); boundary_neighbours[b].add(a)
    for v in range(n):  # vertex points
        if boundary_neighbours[v]:
            ring = sorted(boundary_neighbours[v])
            rows += [v]+[v]*len(ring); cols += [v]+ring; vals += [3/4]+[1/4/len(ring)]*len(ring)
        elif neighbours[v]:
            k = len(neighbours[v]); beta = 3/16 if k == 3 else 3/(8*k)
            rows += [v]+[v]*k; cols += [v]+sorted(neighbours[v]); vals += [1-k*beta]+[beta]*k
        else:
            rows.append(v); cols.append(v); vals.append(1.)
    W = coo_matrix((vals, (rows, cols)), shape=(n+len(edges), n)).tocsr()
    m = n+inverse.reshape(3, -1).T  # per face: edge points of (0,1), (1,2), (2,0)
    new = np.concatenate([np.c_[faces[:, 0], m[:, 0], m[:, 2]], np.c_[faces[:, 1], m[:, 1], m[:, 0]],
                          np.c_[faces[:, 2], m[:, 2], m[:, 1]], m])
    return W, new.astype(np.int32)


def vertex_normals(x, faces):
    n = np.cross(x[faces[:, 1]]-x[faces[:, 0]], x[faces[:, 2]]-x[faces[:, 0]])  # area weighted
    out = np.zeros_like(x)
    for c in range(3):
        np.add.at(out, faces[:, c], n)
    return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class LinenDisplay:
    """Display mesh of one garment: physics faces and the first recorded (hanging) physics positions."""

    def __init__(self, faces, rest, levels=1):
        n = len(rest)
        self.W, self.faces = None, np.asarray(faces, np.int32)
        for _ in range(levels):
            W, self.faces = loop_subdivision(self.faces, n if self.W is None else self.W.shape[0])
            self.W = W if self.W is None else W@self.W
        x = self.points(rest)
        flat = x[:, :2]-x[:, :2].mean(0)
        axis = np.linalg.svd(flat, full_matrices=False)[2][0]  # widest horizontal direction
        self.uv = np.c_[flat@axis, x[:, 2]-x[:, 2].min()]/TILE_M

    def points(self, physics):
        return np.asarray(self.W@np.asarray(physics, float))

    def normals(self, points):
        return vertex_normals(points, self.faces)


def linen_material(stage, path, garment):
    """UsdPreviewSurface: tinted linen albedo (sRGB) and roughness, repeating."""
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f'{path}/Surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    reader = UsdShade.Shader.Define(stage, f'{path}/st')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')

    def texture(name, file, colour_space):
        shader = UsdShade.Shader.Define(stage, f'{path}/{name}')
        shader.CreateIdAttr('UsdUVTexture')
        shader.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(LINEN/file))
        shader.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(colour_space)
        shader.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        shader.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        shader.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        return shader

    # texture outputs declared with their own types (Float3 / Float), as gs_textured_fronts.py does
    albedo = texture('albedo', f'{garment}_albedo.png', 'sRGB')
    surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
        albedo.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
    rough = texture('roughness', 'linen_roughness.png', 'raw')
    surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(
        rough.CreateOutput('r', Sdf.ValueTypeNames.Float))
    surface.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.04, .04, .04))
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    return material


def define_mesh(stage, path, display, material):
    """The garment's display mesh prim (topology, texture coordinates); callers set points and normals."""
    from pxr import Sdf, UsdGeom, UsdShade, Vt
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr([3]*len(display.faces))
    mesh.CreateFaceVertexIndicesAttr(display.faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(display.uv.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh
