"""Source-surface deformable kitchen props; no rigid collision core.

Detailed visual topology is retained. Coincident source vertices are welded,
and explicit physics_faces settings select a reduced physical surface;
and nearby disconnected material layers are joined by finite-stiffness seams.
Material constants are nominal estimates, not fitted measurements.
"""
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np


@dataclass
class SoftProp:
    key: str
    body_name: str
    path: str
    start: int
    vertices: np.ndarray
    faces: np.ndarray
    mass_kg: float
    young_pa: float
    thickness_m: float
    poisson: float
    sealed: bool
    color: tuple
    origin: np.ndarray
    quaternion: np.ndarray
    texture_file: str | None = None
    face_uv: np.ndarray | None = None
    visual_vertices: np.ndarray | None = None
    visual_faces: np.ndarray | None = None
    visual_binding: tuple | None = None
    physics_visual_lod: bool = False
    seam_pairs: np.ndarray | None = None
    paper_material: dict | None = None
    particle_thickness: np.ndarray | None = None
    particle_density: np.ndarray | None = None
    paper_arrays: dict | None = None

    @property
    def stop(self):
        return self.start + len(self.vertices)


MATERIALS = {
    'paper_cup_double_wall': (5.84e9, .000375, .28, False),
    'iros_crumpled_paper_000': (1.e9, .00010, .30, False),
    'iros_paper_cup_000': (1.e9, .00030, .30, False),
    'benchmark_beverage_bottle_023': (2.e9, .00030, .38, True),
    'iros_beverage_bottle_002': (2.e9, .00030, .38, True),
    'benchmark_disposable_paper_cup_packaging_bag_000': (2.e8, .00003, .45, False),
    'benchmark_carton_000': (3.e8, .00050, .30, False),
}

# Previous fast equivalent shell; selected explicitly, never on solver failure.
NATIVE_CUP_MATERIAL = (.5e9, .000375, .30, False)


def material_parameters(key, instance):
    """Object-only nominal modulus/thickness scaling; gas sealing is preserved."""
    young, thickness, poisson, sealed = MATERIALS[key]
    if key == 'paper_cup_double_wall' and instance.get('paper_model') == 'native':
        young, thickness, poisson, sealed = NATIVE_CUP_MATERIAL
    values = []
    for field in ('elasticity_scale', 'thickness_scale'):
        value = instance.get(field, 1.)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or not 0 < value <= 1):
            raise ValueError(f'Invalid {field} for {key}: {value}')
        values.append(value)
    return young * values[0], thickness * values[1], poisson, sealed


def split_soft_geometry(xml, definition, root):
    """Return rigid-only MJCF and world-space surfaces with optional physics LOD."""
    import mujoco
    import trimesh
    source = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(source)
    mujoco.mj_forward(source, data)
    tree = ET.fromstring(xml)
    world = tree.find('worldbody')
    texture_files = {node.get('name'): node.get('file') for node in tree.findall('asset/texture')}
    result = []
    for instance in definition['instances']:
        key = instance['name']
        if key not in MATERIALS:
            raise ValueError(f'No flexible material assigned to grasp prop: {key}')
        if not instance.get('enabled', True):
            continue
        node = world.find(f"body[@name='{instance['body_name']}']")
        if node is None:
            raise ValueError(f'Missing source prop {key}')
        names = {body.get('name') for body in node.iter('body')}
        ids = [source.body(name).id for name in names]
        geoms = [i for i in range(source.ngeom) if source.geom_bodyid[i] in ids
                 and source.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                 and source.geom_contype[i] == 0 and source.geom_rgba[i, 3] > 0]
        if not geoms:
            raise ValueError(f'No preserved visual surface for {key}')
        parts, texture_paths, face_uv = [], [], []
        for i in geoms:
            mesh = int(source.geom_dataid[i])
            va, nv = int(source.mesh_vertadr[mesh]), int(source.mesh_vertnum[mesh])
            fa, nf = int(source.mesh_faceadr[mesh]), int(source.mesh_facenum[mesh])
            points = source.mesh_vert[va:va+nv].astype(float)
            points = points @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
            parts.append(trimesh.Trimesh(points, source.mesh_face[fa:fa+nf], process=False))
            mid = int(source.geom_matid[i])
            texture_ids = [int(t) for t in source.mat_texid[mid] if t >= 0] if mid >= 0 else []
            if texture_ids:
                name = mujoco.mj_id2name(source, mujoco.mjtObj.mjOBJ_TEXTURE, texture_ids[0])
                texture_paths.append(texture_files.get(name))
                ta, tn = int(source.mesh_texcoordadr[mesh]), int(source.mesh_texcoordnum[mesh])
                indices = source.mesh_facetexcoord[fa:fa+nf].reshape(-1)
                if not texture_paths[-1] or tn <= 0 or np.any(indices < 0):
                    raise ValueError(f'Missing preserved texture/UV coordinates for {key}')
                face_uv.append(source.mesh_texcoord[ta:ta+tn][indices].copy())
        surface = trimesh.util.concatenate(parts)
        surface.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=8)
        surface.remove_unreferenced_vertices()
        if not np.isfinite(surface.vertices).all() or np.any(surface.area_faces <= 1.e-16):
            raise ValueError(f'Degenerate flexible source surface: {key}')
        young, thickness, poisson, sealed = material_parameters(key, instance)
        mid = source.geom_matid[geoms[0]]
        color = tuple(source.mat_rgba[mid] if mid >= 0 else source.geom_rgba[geoms[0]])
        result.append(SoftProp(key, instance['body_name'], root + '/' + instance['body_name'],
            0, np.asarray(surface.vertices).copy(), np.asarray(surface.faces).copy(),
            float(instance['mass_kg']), young, thickness, poisson, sealed, color,
            data.xpos[source.body(instance['body_name']).id].copy(),
            data.xquat[source.body(instance['body_name']).id][[1, 2, 3, 0]].copy()))
        if texture_paths:
            if len(texture_paths) != len(parts) or len(set(texture_paths)) != 1:
                raise ValueError(f'Multiple surface textures require explicit material subsets: {key}')
            result[-1].texture_file = texture_paths[0]
            result[-1].face_uv = np.concatenate(face_uv)
        if instance.get('deformable_asset'):
            from .authored_shell import load_authored_shell
            load_authored_shell(result[-1], instance)
            world.remove(node)
            continue
        target = int(instance.get('physics_faces', 0))
        if instance.get('paper_surface') == 'coarse_envelope':
            prop = result[-1]
            if key != 'iros_crumpled_paper_000' or prop.texture_file:
                raise ValueError('Coarse paper envelope is only supported for the untextured paper prop')
            from .coarse_paper import paper_envelope
            # Use the authored body frame to avoid world-axis-dependent sampling.
            from scipy.spatial.transform import Rotation
            rotation = Rotation.from_quat(prop.quaternion)
            points = rotation.inv().apply(prop.vertices - prop.origin)
            points, prop.faces = paper_envelope(points, target)
            prop.vertices = rotation.apply(points) + prop.origin
            prop.physics_visual_lod = True
        elif target and target < len(result[-1].faces):
            from .surface_lod import cached_reduction
            prop = result[-1]
            prop.physics_visual_lod = bool(instance.get('physics_visual_lod', False))
            if prop.physics_visual_lod and prop.texture_file:
                raise ValueError('Shared physics/visual LOD requires an untextured source')
            if not prop.physics_visual_lod:
                prop.visual_vertices, prop.visual_faces = prop.vertices.copy(), prop.faces.copy()
            bending_resolution = dict(edge_weight=.01, max_edge_m=.025) if (
                key == 'iros_paper_cup_000' and target >= 600) else {}
            if instance.get('physics_max_edge_m'):
                bending_resolution = dict(edge_weight=.01, max_edge_m=float(instance['physics_max_edge_m']))
            if key == 'iros_crumpled_paper_000':
                bending_resolution['allow_open'] = True
            prop.vertices, prop.faces, prop.visual_binding = cached_reduction(
                prop.vertices, prop.faces, target, preserve_visual=not prop.physics_visual_lod,
                **bending_resolution)
            if prop.physics_visual_lod:
                if key != 'iros_crumpled_paper_000':
                    raise ValueError('Shared visual LOD is validated only for the untextured paper scan')
                from .surface_lod import condition_paper_surface
                prop.vertices, prop.faces = condition_paper_surface(prop.vertices, prop.faces)
        world.remove(node)
    remaining = {n.get('name') for n in world.iter('joint')}
    for parent in tree.findall('equality'):
        for node in list(parent):
            if any(node.get(a) and node.get(a) not in remaining for a in ('joint1', 'joint2')):
                parent.remove(node)
    return ET.tostring(tree, encoding='unicode'), result


def contact_radius(prop):
    """Physical contact skin, independent of material thickness and mass."""
    if prop.paper_material is not None:
        return float(np.max(prop.particle_thickness)/2)
    radius = .0015 if prop.key == 'iros_paper_cup_000' else prop.thickness_m / 2
    if prop.visual_binding is not None and prop.key != 'iros_paper_cup_000':
        radius = max(radius, .0005 + float(np.linalg.norm(prop.visual_binding[2], axis=1).max()))
    return radius


def add_soft_props(builder, props):
    """Build membrane/bending DOFs for every configured physics triangle."""
    import warp as wp
    import trimesh
    from scipy.spatial import cKDTree
    from .shell_material import plane_stress_membrane, metric_hinge_stiffness
    for prop in props:
        prop.start = len(builder.particle_q)
        edge_start = len(builder.edge_indices)
        surface = trimesh.Trimesh(prop.vertices, prop.faces, process=False)
        mu, lam = plane_stress_membrane(prop.young_pa, prop.thickness_m, prop.poisson)
        # Collision skin covers the bounded visual binding offset and
        # finite penalty-contact indentation. It is not material thickness:
        # mass, membrane and hinge coefficients still use the actual sheet.
        builder.add_cloth_mesh(pos=wp.vec3(0.), rot=wp.quat_identity(), scale=1.,
            vertices=prop.vertices, indices=prop.faces.ravel(), vel=wp.vec3(0.),
            density=prop.mass_kg / surface.area, tri_ke=0. if prop.paper_material else mu,
            tri_ka=0. if prop.paper_material else lam, tri_kd=0. if prop.paper_material else .001,
            edge_ke=0., edge_kd=0., particle_radius=contact_radius(prop))
        if prop.paper_material is not None:
            from .source_paper import build_source_material
            build_source_material(builder, prop, edge_start)
            continue
        hinges = np.asarray(builder.edge_indices[edge_start:])
        ke = metric_hinge_stiffness(builder.particle_q, hinges,
                                   prop.young_pa, prop.thickness_m, prop.poisson)
        builder.edge_bending_properties[edge_start:] = [(float(k), float(k * .0002)) for k in ke]
        # Distinct scanned layers must not become independently flying pieces.
        # Only actual nearby surfaces are stitched; gaps are never bridged by a rigid core.
        components = trimesh.graph.connected_components(surface.edges_unique,
            nodes=np.arange(len(prop.vertices)), min_len=1)
        if prop.seam_pairs is not None:
            for a, b in prop.seam_pairs:
                builder.add_spring(prop.start + int(a), prop.start + int(b),
                                   ke=1000., kd=.01, control=0.)
            continue
        if len(components) > 1:
            labels = np.empty(len(prop.vertices), dtype=int)
            for i, component in enumerate(components):
                labels[component] = i
            seam_radius = .004 if prop.key == 'benchmark_carton_000' else .0015
            pairs = cKDTree(prop.vertices).query_pairs(seam_radius, output_type='ndarray')
            pairs = pairs[labels[pairs[:, 0]] != labels[pairs[:, 1]]]
            # Keep only the nearest two cross-layer bonds per vertex. An
            # all-pairs proximity graph would add mesh-density-dependent
            # artificial stiffness and over a million redundant paper springs.
            distances = np.linalg.norm(prop.vertices[pairs[:, 0]] - prop.vertices[pairs[:, 1]], axis=1)
            order = np.argsort(distances)
            degree = np.zeros(len(prop.vertices), dtype=int)
            selected = []
            for index in order:
                a, b = pairs[index]
                if degree[a] < 2 and degree[b] < 2:
                    selected.append(index)
                    degree[a] += 1
                    degree[b] += 1
            pairs = pairs[selected]
            joined = set()
            for a, b in pairs:
                distance = float(np.linalg.norm(prop.vertices[a] - prop.vertices[b]))
                if distance > 1.e-7:
                    builder.add_spring(prop.start + int(a), prop.start + int(b), ke=1000., kd=.01, control=0.)
                    joined.update((int(labels[a]), int(labels[b])))
            if len(joined) != len(components):
                raise ValueError(f'Unconnected material panels require authored seams: {prop.key}')
    builder.color(include_bending=True)


def author_soft_visuals(stage, props):
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    for prop in props:
        mesh = UsdGeom.Mesh.Define(stage, prop.path + '/soft_surface')
        vertices = prop.vertices if prop.visual_vertices is None else prop.visual_vertices
        faces = prop.faces if prop.visual_faces is None else prop.visual_faces
        mesh.CreatePointsAttr(vertices.tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float, prop.color[:3]))])
        material = UsdShade.Material.Define(stage, prop.path + '/material')
        shader = UsdShade.Shader.Define(stage, prop.path + '/material/surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, prop.color[:3])))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.55)
        if prop.texture_file:
            from simple_newton.rendering.kitchen_bundle_visuals import bind_surface_texture
            bind_surface_texture(stage, mesh, shader, prop.path + '/material', prop.texture_file, prop.face_uv)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def assert_all_soft(model, props):
    if not props or sum(len(p.vertices) for p in props) != model.particle_count:
        raise RuntimeError('Flexible prop particle coverage is incomplete; rigid fallback is forbidden')
    labels = list(model.body_label)
    for prop in props:
        if any(label.rsplit('/', 1)[-1] == prop.body_name for label in labels):
            raise RuntimeError(f'Grasp prop still has a rigid body: {prop.key}')
    if model.tri_count != sum(len(p.faces) for p in props):
        raise RuntimeError('Flexible collision surface lost configured physics triangles')
    masses = model.particle_mass.numpy()
    for prop in props:
        actual = masses[prop.start:prop.stop]
        if (not np.isfinite(actual).all() or np.any(actual <= 0.)
                or not np.isclose(actual.sum(dtype=np.float64), prop.mass_kg, rtol=1.e-5, atol=1.e-9)):
            raise RuntimeError(f'Flexible particle mass differs from configured object mass: {prop.key}')
