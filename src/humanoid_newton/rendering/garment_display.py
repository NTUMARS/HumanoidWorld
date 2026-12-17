"""Recorded garments (engine/home_soft/garment.py) in an episode and in the offline renderer.

``garment_states.npz`` beside an episode's states.jsonl (GarmentFrames, written by collect.recorder.EpisodeRecorder for
any task whose scene has garments): per garment its name, its name in its package (``sources``), the stand instance it hangs on, its physics triangles and
its particle interval; per recorded frame the frame index, every particle's world position (float32), each garment's
state (0 frozen, 1 hanging, 2 free) and the number of particles the grip pin holds.

Display (author_garments, called by rendering.episode_render.build_stage): one Loop subdivision of the physics mesh, so
what is shown is exactly the simulated surface, smoothed; texture coordinates are a planar projection of the first
recorded (hanging) shape; UsdPreviewSurface with the Poly Haven "Rough Linen" scan tinted to the garment's scan colour
(assets/bundles/user/eai_clothes_task_001/linen). The stand's rigid scan splats of that garment are hidden. Scan splats
bound to the cloth are not supported.
"""
from pathlib import Path

import numpy as np

STATES_FILE = 'garment_states.npz'
STATE_CODES = dict(frozen=0, hanging=1, free=2)
LINEN = 'assets/bundles/user/eai_clothes_task_001/linen'
TILE_M = .27  # the linen scan's physical tile size


class GarmentFrames:
    """Collects a scene's garments at every recorded frame and writes STATES_FILE."""

    def __init__(self, scene):
        self.scene = scene
        self.frame_index, self.positions, self.state, self.pinned = [], [], [], []

    def add(self, frame_index: int) -> None:
        solver = self.scene.garments
        self.frame_index.append(int(frame_index))
        self.positions.append(np.asarray(self.scene.host('particle_q'), np.float32).copy())
        self.state.append([STATE_CODES[s] for s in solver.states])
        self.pinned.append([len(solver.grip[k][1]) if k in solver.grip else 0 for k in range(len(solver.garments))])

    def write(self, directory: Path) -> None:
        if not self.frame_index:
            return
        garments = self.scene.garments.garments
        np.savez_compressed(Path(directory)/STATES_FILE,
                            names=np.array([g.name for g in garments]), stands=np.array([g.stand for g in garments]),
                            sources=np.array([g.source for g in garments]),
                            ranges=np.array([[g.start, g.stop] for g in garments], np.int32),
                            frame_index=np.array(self.frame_index, np.int32), positions=np.stack(self.positions),
                            state=np.array(self.state, np.uint8), pinned=np.array(self.pinned, np.int16),
                            **{f'faces{k}': g.faces for k, g in enumerate(garments)})


def read_states(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def at_frames(states: dict, frame_indices) -> dict:
    """The recorded garments at the given recorded frame indices (the renderer's selected rows)."""
    lookup = {int(f): k for k, f in enumerate(states['frame_index'])}
    missing = [f for f in frame_indices if int(f) not in lookup]
    if missing:
        raise ValueError(f'{STATES_FILE} lacks frames {missing[:5]}')
    rows = np.array([lookup[int(f)] for f in frame_indices])
    return dict(states, frame_index=np.asarray(frame_indices, np.int32), positions=states['positions'][rows],
                state=states['state'][rows], pinned=states['pinned'][rows])


def loop_subdivision(faces, n):
    """One Loop step for a triangle mesh with boundaries: (W, new faces), new positions = W @ old positions."""
    from scipy.sparse import coo_matrix
    faces = np.asarray(faces, np.int64)
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, inverse, count = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    boundary = count == 1
    opposite = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])  # the corner opposite each face edge
    rows, cols, vals = [], [], []
    for k, (a, b) in enumerate(edges):  # edge points
        weight = .5 if boundary[k] else 3/8
        rows += [n + k]*2
        cols += [a, b]
        vals += [weight, weight]
    for i, k in enumerate(inverse):
        if not boundary[k]:
            rows.append(n + k)
            cols.append(opposite[i])
            vals.append(1/8)
    neighbours = [set() for _ in range(n)]
    boundary_neighbours = [set() for _ in range(n)]
    for (a, b), on_boundary in zip(edges, boundary):
        neighbours[a].add(b)
        neighbours[b].add(a)
        if on_boundary:
            boundary_neighbours[a].add(b)
            boundary_neighbours[b].add(a)
    for v in range(n):  # vertex points
        if boundary_neighbours[v]:
            ring = sorted(boundary_neighbours[v])
            rows += [v] + [v]*len(ring)
            cols += [v] + ring
            vals += [3/4] + [1/4/len(ring)]*len(ring)
        elif neighbours[v]:
            k = len(neighbours[v])
            beta = 3/16 if k == 3 else 3/(8*k)
            rows += [v] + [v]*k
            cols += [v] + sorted(neighbours[v])
            vals += [1 - k*beta] + [beta]*k
        else:
            rows.append(v)
            cols.append(v)
            vals.append(1.)
    W = coo_matrix((vals, (rows, cols)), shape=(n + len(edges), n)).tocsr()
    m = n + inverse.reshape(3, -1).T  # per face: edge points of (0,1), (1,2), (2,0)
    new = np.concatenate([np.c_[faces[:, 0], m[:, 0], m[:, 2]], np.c_[faces[:, 1], m[:, 1], m[:, 0]],
                          np.c_[faces[:, 2], m[:, 2], m[:, 1]], m])
    return W, new.astype(np.int32)


def vertex_normals(x, faces):
    n = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])  # area weighted
    out = np.zeros_like(x)
    for c in range(3):
        np.add.at(out, faces[:, c], n)
    return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _material(stage, path, garment, root):
    """UsdPreviewSurface: the garment's tinted linen albedo (sRGB) and roughness, repeating; a plain colour when the
    garment has no linen texture."""
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f'{path}/Surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    albedo_file = root/LINEN/f'{garment}_albedo.png'
    if albedo_file.is_file():
        reader = UsdShade.Shader.Define(stage, f'{path}/st')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')

        def texture(name, file, colour_space):
            shader = UsdShade.Shader.Define(stage, f'{path}/{name}')
            shader.CreateIdAttr('UsdUVTexture')
            shader.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(file))
            shader.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(colour_space)
            shader.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
            shader.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
            shader.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
            return shader
        surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture('albedo', albedo_file, 'sRGB').CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
        surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(
            texture('roughness', root/LINEN/'linen_roughness.png', 'raw').CreateOutput('r', Sdf.ValueTypeNames.Float))
    else:
        surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.45, .5, .42))
        surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.9)
    surface.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.04, .04, .04))
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    return material


def author_garments(stage, states: dict, sequence) -> dict:
    """Each recorded garment as its linen display mesh with points and normals on the time codes of ``sequence``
    (time code k shows states row sequence[k]); the stand's rigid scan splats of that garment hidden."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    UsdGeom.Xform.Define(stage, '/World/Garments')
    UsdGeom.Scope.Define(stage, '/World/Garments/Looks')
    names, stands = [str(n) for n in states['names']], [str(s) for s in states['stands']]
    sources = [str(s) for s in states['sources']] if 'sources' in states else names
    hidden = 0
    for prim in list(stage.Traverse()):
        path = str(prim.GetPath())
        if any(prim.GetName() == source and f'/objects/{stand}/' in path for source, stand in zip(sources, stands)):
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden += 1
    out = {}
    q = states['positions']
    for k, (name, source, (a, b)) in enumerate(zip(names, sources, states['ranges'])):
        faces = np.asarray(states[f'faces{k}'], np.int32)
        W, display_faces = loop_subdivision(faces, b - a)
        rest = np.asarray(W@q[0, a:b].astype(float))
        flat = rest[:, :2] - rest[:, :2].mean(0)
        axis = np.linalg.svd(flat, full_matrices=False)[2][0]  # the widest horizontal direction of the hang
        uv = np.c_[flat@axis, rest[:, 2] - rest[:, 2].min()]/TILE_M
        mesh = UsdGeom.Mesh.Define(stage, f'/World/Garments/{name}')
        mesh.CreateFaceVertexCountsAttr([3]*len(display_faces))
        mesh.CreateFaceVertexIndicesAttr(display_faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_material(stage, f'/World/Garments/Looks/{name}', source, REPO_ROOT))
        points, normals = mesh.CreatePointsAttr(), mesh.CreateNormalsAttr()
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        shown = {}
        for code, frame in enumerate(sequence):
            if frame not in shown:
                x = np.asarray(W@q[frame, a:b].astype(float))
                shown[frame] = (Vt.Vec3fArray.FromNumpy(x.astype(np.float32)),
                                Vt.Vec3fArray.FromNumpy(vertex_normals(x, display_faces).astype(np.float32)))
                low, high = np.minimum(low, x.min(0)), np.maximum(high, x.max(0))
            points.Set(shown[frame][0], Usd.TimeCode(code))
            normals.Set(shown[frame][1], Usd.TimeCode(code))
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))]))
        out[name] = dict(vertices=int(len(rest)), triangles=int(len(display_faces)), frames=len(shown))
    return dict(garments=out, hidden_rigid_prims=hidden)
