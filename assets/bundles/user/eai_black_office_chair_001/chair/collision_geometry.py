"""Shared contact geometry for the solver and its diagnostic USD overlay."""
import numpy as np
from pathlib import Path
import json


def wheel_contacts(rig):
    for caster in rig['casters']:
        axle = np.asarray(caster['axle'], dtype=float)
        axle /= np.linalg.norm(axle)
        for wheel in caster['wheels']:
            yield dict(key=wheel['key'], axis=axle.copy(), radius=caster['radius'],
                       half_width=caster['width'] * .19,
                       label=f'contact_{caster["index"]}_{wheel["side"]}')


def floor_contact(placement):
    dx, dy = placement['floor_plane_dx_dy']
    normal = np.array([-dx, -dy, 1.]); normal /= np.linalg.norm(normal)
    point = np.r_[placement['xy'], placement['floor_plane_center_z']]
    return normal, point


def author_collision_overlay(stage, rig, placement):
    """Draw actual contact-cylinder boundaries, never a mesh approximation of the chair."""
    from pxr import UsdGeom, UsdShade, Gf, Sdf

    def material(name, color):
        mat = UsdShade.Material.Define(stage, '/World/ChairCollisionMaterials/' + name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + '/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1.)
        shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        return mat

    wheel_mat = material('WheelOrange', (1., .21, .015))
    floor_mat = material('FloorCyan', (.015, .65, 1.))
    hull_mat = material('BodyGreen', (.12, 1., .12))

    def wires(path, segments, thickness, mat):
        # Opaque thin tubes work with native Gaussian compositing, unlike
        # alpha-blended diagnostic surfaces. Their centerlines are the exact
        # cylinder boundaries; thickness is only a display stroke width.
        vertices = []; faces = []; sides = 6
        for a, b in segments:
            a = np.asarray(a); b = np.asarray(b); direction = b - a
            direction /= np.linalg.norm(direction)
            u = np.cross(direction, [0, 0, 1] if abs(direction[2]) < .9 else [1, 0, 0])
            u /= np.linalg.norm(u); v = np.cross(direction, u)
            base = len(vertices)
            for point in (a, b):
                for angle in np.arange(sides) * (2 * np.pi / sides):
                    vertices.append(point + thickness * (np.cos(angle) * u + np.sin(angle) * v))
            for j in range(sides):
                k = (j + 1) % sides
                faces.extend([[base+j, base+k, base+sides+k], [base+j, base+sides+k, base+sides+j]])
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(np.asarray(vertices, dtype=np.float32).tolist()); mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr(UsdGeom.PointBased(mesh).ComputeExtent(mesh.GetPointsAttr().Get()))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        UsdGeom.Xformable(mesh).AddTransformOp(opSuffix='debug').Set(Gf.Matrix4d(1.))
        mesh.GetPrim().CreateAttribute('userProperties:diagnosticOnly', Sdf.ValueTypeNames.Bool).Set(True)
        return str(mesh.GetPath())

    paths = []; descriptions = []
    for shape in wheel_contacts(rig):
        axis = shape['axis']; u = np.cross(axis, [0, 0, 1]); u /= np.linalg.norm(u)
        v = np.cross(axis, u); rings = []
        for sign in (-1, 1):
            rings.append([sign*shape['half_width']*axis + shape['radius']*(np.cos(t)*u + np.sin(t)*v)
                          for t in np.arange(64)*(2*np.pi/64)])
        segments = [(ring[j], ring[(j+1)%64]) for ring in rings for j in range(64)]
        segments += [(rings[0][j], rings[1][j]) for j in range(0, 64, 8)]
        parent = '/World/ChairReview' + rig['group_paths'][shape['key']][len('/Chair'):]
        path = wires(parent + '/ContactCollisionWire', segments, .00065, wheel_mat)
        paths.append(path)
        descriptions.append(dict(key=shape['key'], path=path, radius_m=shape['radius'],
                                 half_width_m=shape['half_width'], axis=axis.tolist(), solver_label=shape['label']))

    full_path=Path(__file__).resolve().parent/'motion/full_collisions.json'
    full=json.loads(full_path.read_text()) if full_path.exists() else None
    if full:
        for part in full['pieces']:
            vertices=np.asarray(part['vertices']);faces=np.asarray(part['faces'])
            edges=sorted({tuple(sorted((int(a),int(b)))) for face in faces
                          for a,b in zip(face,np.roll(face,-1))})
            segments=[(vertices[a],vertices[b]) for a,b in edges]
            parent='/World/ChairReview'+rig['group_paths'][part['key']][len('/Chair'):]
            paths.append(wires(parent+'/ContactHullWire_'+part['name'],segments,.0008,hull_mat))

    n, point = floor_contact(placement)
    u = np.array([1., 0., 0.]); u -= n * float(u@n); u /= np.linalg.norm(u)
    v = np.cross(n, u); origin = point + n*.001
    segments = []
    for offset in np.arange(-1.25, 1.251, .25):
        segments += [(origin + u*offset - v*1.25, origin + u*offset + v*1.25),
                     (origin + v*offset - u*1.25, origin + v*offset + u*1.25)]
    paths.append(wires('/World/ChairCollisionFloor/Grid', segments, .00065, floor_mat))
    # Record original display meshes, so the live viewer can expose contacts
    # without hiding the wheel-body hierarchy that carries the wire overlay.
    surfaces = [str(p.GetPath()) for p in stage.Traverse()
                if p.IsA(UsdGeom.Mesh) and str(p.GetPath()).startswith('/World/ChairReview/')
                and not p.GetName().startswith(('ContactCollisionWire','ContactHullWire_'))
                and '/PhysicsCollisions/' not in str(p.GetPath())]
    return dict(default_visible=True, default_surfaces_visible=not bool(full),
                overlay_paths=paths, surface_paths=surfaces, wheels=descriptions,
                mesh_shapes=full['mesh_shape_count'] if full else 0,
                mesh_triangles=full['mesh_triangles'] if full else 0,
                budget_triangles=full['with_floor_equivalent_triangles'] if full else None,
                floor_normal=n.tolist(), floor_point=point.tolist(),
                floor_display_extent_m=2.5, floor_display_offset_m=.001,
                stroke_radius_m=.00065, wheel_count=10, floor_collision='infinite plane',
                notes='Same convex hull vertices, cylinders and floor plane as ChairDynamics. Line tubes are diagnostic drawing only, excluded from collision triangle budget. Room furniture remains visual-only.')
