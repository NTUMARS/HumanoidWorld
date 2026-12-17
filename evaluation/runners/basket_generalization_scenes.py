"""Build the leveled HumanWorld rooms for A20, B8 and B5.

All furniture triangles are retained. Only low floor triangles in the audited
clear task rectangle are clipped; outside fragments remain exact triangles.
The inverse task placement puts the room in the original task frame.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from basket_generalization import ROOT, PLAN, digest
from humanoid_newton.env.registry import load_task_config
from humanoid_newton.env.scene import resolve_scene

SCREEN = ROOT/'evaluation/runners/task_data/example_transfer_basket/20261117_flat_scene_screen'
# E rooms come only from the 25 kosmo_assets environments; cases E001-E010 and E021-E030 use kosmo 03_079 / 11_002,
# placed by --kosmo-room from KOSMO_E_ROOMS.
ROOMS = ('003', '080', '085', '079', '002')
KOSMO_E_ROOMS = ROOT/'configs/examples/humanworld_kosmo_e_rooms.json'
# The task-frame flat floor rectangles of every E room (A20 envelope, B5 chair-push area), as in 003 / 080 / 085.
TASK_RECTANGLES = {
    'a20': ([-2.8288604763708793, -5.670083953142166], [-1.279999976158142, -3.3450900488162634]),
    'b5': ([-2.520000023841858, -5.670083953142166], [-1.279999976158142, -2.6719807805187537]),
}
FLOOR_PRIMS = {'a20': 'training_floor', 'b5': 'floor_collision'}
# The official HumanWorld scene.usd applies this Y-up to Z-up transform to collisions.usdc.
SOURCE_COLLISION_BASIS = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def half_polygon(poly, axis, edge, positive):
    result = []
    for a, b in zip(poly, [*poly[1:], poly[0]]):
        da, db = (a[axis]-edge)*positive, (b[axis]-edge)*positive
        if da >= 0:
            result.append(a)
        if (da >= 0) != (db >= 0):
            result.append(a+(b-a)*da/(da-db))
    return result


def subtract_rectangle(triangle, lo, hi):
    """Disjoint outside polygons of a triangle minus the XY rectangle."""
    remaining, result = list(triangle), []
    for axis, edge, sign in ((0, lo[0], 1), (0, hi[0], -1), (1, lo[1], 1), (1, hi[1], -1)):
        if len(remaining) < 3:
            break
        outside = half_polygon(remaining, axis, edge, -sign)
        result.extend([outside[0], outside[k], outside[k+1]] for k in range(1, len(outside)-1))
        remaining = half_polygon(remaining, axis, edge, sign)
    return result


def source_triangles(path, floor_z):
    """Read the authored collision triangles in the floor-normalized room frame."""
    stage = Usd.Stage.Open(str(path))
    transforms = UsdGeom.XformCache()
    chunks = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() or not np.all(counts == 3):
            raise ValueError(f'{prim.GetPath()}: expected enabled triangle collision mesh')
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        transform = np.asarray(transforms.GetLocalToWorldTransform(prim))
        points = (points @ transform[:3, :3] + transform[3, :3]) @ SOURCE_COLLISION_BASIS
        points[:, 2] -= floor_z
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        chunks.append(points[faces].astype(np.float32))
    return np.concatenate(chunks)


def registration(spec):
    """Map the retained Z-up scan into the coordinate frame of the authored poses."""
    transform = spec.get('source_to_task_scan_row_vector')
    if transform is None:
        return None
    matrix = np.asarray(transform, dtype=float)
    rotation = matrix[:3, :3] if matrix.shape == (4, 4) else None
    if (rotation is None or not np.isfinite(matrix).all()
            or not np.allclose(matrix[:, 3], [0., 0., 0., 1.])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0.)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-9, rtol=0.)):
        raise ValueError('Expected a rigid scan registration in row-vector convention')
    return matrix


def registered_triangles(source, spec):
    """Register before floor normalization, preserving the published float32 rounding."""
    transform = registration(spec)
    floor = spec['source_floor_z_m']
    if transform is None:
        return source_triangles(source, floor)
    triangles = source_triangles(source, 0.)
    for start in range(0, len(triangles), 60000):
        block = triangles[start:start + 60000]
        block[:] = block.astype(float) @ transform[:3, :3] + transform[3, :3]
    triangles[:, :, 2] -= floor
    return triangles


def write_collision(path, triangles, matrix, lo, hi, *, floor_prim="training_floor"):
    """Clip only the task-area floor and put the retained geometry in the task frame."""
    physics = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(physics, 'Z'); UsdGeom.SetStageMetersPerUnit(physics, 1.)
    root = UsdGeom.Xform.Define(physics, '/Room'); physics.SetDefaultPrim(root.GetPrim())
    material = UsdShade.Material.Define(physics, '/Room/PhysicsMaterial')
    properties = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    properties.CreateStaticFrictionAttr(.7); properties.CreateDynamicFrictionAttr(.7); properties.CreateRestitutionAttr(0)
    removed, retained, fragments = 0, 0, 0

    def bind(prim):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose='physics')
        prim.CreateAttribute('newton:contactGap', Sdf.ValueTypeNames.Float).Set(0.)
        prim.CreateAttribute('newton:contactMargin', Sdf.ValueTypeNames.Float).Set(0.)
        UsdGeom.Imageable(prim).CreateVisibilityAttr('invisible')

    for start in range(0, len(triangles), 50000):
        t = (np.asarray(triangles[start:start+50000], float)-matrix[3, :3]) @ matrix[:3, :3].T
        lower, upper = t.min(axis=1), t.max(axis=1)
        intersect = (upper[:, 2] < .02) & np.all(upper[:, :2] > lo, axis=1) & np.all(lower[:, :2] < hi, axis=1)
        inside = intersect & np.all(lower[:, :2] >= lo, axis=1) & np.all(upper[:, :2] <= hi, axis=1)
        pieces = []
        for tri in t[intersect & ~inside]:
            pieces.extend(subtract_rectangle(tri, lo, hi))
        removed += int(intersect.sum()); retained += int((~intersect).sum()); fragments += len(pieces)
        kept = t[~intersect]
        if pieces:
            kept = np.concatenate([kept, np.asarray(pieces)])
        if not len(kept):
            continue
        # Weld within each source-sized tile; preserve every retained triangle, no decimation.
        points, indices = np.unique(kept.astype(np.float32).reshape(-1, 3), axis=0, return_inverse=True)
        mesh = UsdGeom.Mesh.Define(physics, f'/Room/tile_{start//50000:04d}')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(kept), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr('none')
        bind(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
    slab = UsdGeom.Cube.Define(physics, f'/Room/{floor_prim}')
    slab.CreateSizeAttr(1.)
    slab.AddTranslateOp().Set(Gf.Vec3d(*((lo+hi)/2), -.5))
    slab.AddScaleOp().Set(Gf.Vec3f(*(hi-lo), 1.))
    bind(slab.GetPrim())
    physics.GetRootLayer().Save()
    return removed, retained, fragments


def rebuild_collision(sid, task='a20'):
    destination = ROOT/f'assets/scenes/project/humanworld_{sid}_{task}_flat'
    recipe = json.loads((destination/'derivation.json').read_text())
    target = destination/'collision.usdc'
    expected = recipe['collision_usdc_sha256']
    if target.is_file() and digest(target) == expected:
        print(f'{sid}: using verified {target.relative_to(ROOT)}')
        return
    source = (ROOT/recipe['source']).with_name('collisions.usdc')
    if digest(source) != recipe['source_collision_sha256']:
        raise ValueError(f'{source}: expected the registered HumanWorld collision source SHA256')
    triangles = registered_triangles(source, recipe)
    matrix = np.asarray(recipe['task_to_normalized_room_transform_row_vector'])
    lo, hi = np.asarray(recipe['flat_task_rectangle_xy_m'])
    with TemporaryDirectory(dir=destination) as directory:
        staged = Path(directory)/target.name
        write_collision(staged, triangles, matrix, lo, hi,
                        floor_prim=recipe.get('floor_prim', 'training_floor'))
        if digest(staged) != expected:
            raise ValueError(f'{sid}: regenerated collision SHA256 differs from the published asset')
        staged.replace(target)
    print(f'{sid}: regenerated and verified {target.relative_to(ROOT)}')


def write_visual(destination, source, matrix, floor):
    inverse = np.linalg.inv(matrix)
    visual = Usd.Stage.CreateNew(str(destination/'visual.usda'))
    UsdGeom.SetStageUpAxis(visual, 'Z'); UsdGeom.SetStageMetersPerUnit(visual, 1.)
    root = UsdGeom.Xform.Define(visual, '/Room'); visual.SetDefaultPrim(root.GetPrim())
    normalize = np.eye(4); normalize[3, 2] = -floor
    root.AddTransformOp().Set(Gf.Matrix4d((normalize @ inverse).tolist()))
    root.GetPrim().GetReferences().AddReference(os.path.relpath(source, destination))
    visual_path = destination/'visual.usda'
    visual_path.write_text(visual.GetRootLayer().ExportToString().rstrip() + '\n')
    return (normalize @ inverse).tolist()


def build(sid):
    """Author a basket room from a local placement audit."""
    audit = json.loads((SCREEN/f'{sid}_audit.json').read_text())
    matrix = np.asarray(audit['transform_row_vector'])
    floor = json.loads((ROOT/f'cache/humanworld_scenes/renders/cameras/{sid}.json').read_text())['view']['floor_z']
    destination = ROOT/f'assets/scenes/project/humanworld_{sid}_a20_flat'
    destination.mkdir(parents=True, exist_ok=True)
    source = ROOT/f'cache/humanworld_scenes/usd/{sid}/scene.usd'
    room_transform = write_visual(destination, source, matrix, floor)
    bounds = np.asarray(audit['envelope_original_m'])
    lo, hi = bounds[0, :2]-.02, bounds[1, :2]+.02
    triangles = np.load(SCREEN/f'{sid}_triangles.npy', mmap_mode='r')
    collision = destination/'collision.usdc'
    removed, retained, fragments = write_collision(collision, triangles, matrix, lo, hi)
    receipt = dict(scene=sid, source=str(source.relative_to(ROOT)), source_sha256=digest(source),
        triangle_cache_sha256=digest(SCREEN/f'{sid}_triangles.npy'),
        source_triangles=len(triangles), original_triangles_retained=retained,
        floor_triangles_clipped_or_removed=removed, boundary_fragment_triangles=fragments,
        flat_task_rectangle_xy_m=[lo.tolist(), hi.tolist()], top_z_m=0., thickness_m=1., friction=.7,
        room_transform_row_vector=room_transform, furniture_decimation=False,
        source_collision_sha256=digest(source.with_name('collisions.usdc')), source_floor_z_m=floor,
        task_to_normalized_room_transform_row_vector=matrix.tolist(),
        collision_usdc_sha256=digest(collision), collision_usdc_bytes=collision.stat().st_size)
    (destination/'derivation.json').write_text(json.dumps(receipt, indent=2)+'\n')
    asset_id = f'scene:project:humanworld_{sid}_a20_flat'
    manifest = dict(id=asset_id, type='scene', source=receipt['source'],
        license='CC-BY-4.0',
        files={key:str((destination/file).relative_to(ROOT)) for key,file in
               [('visual_usd','visual.usda'),('collision_usd','collision.usdc'),('derivation','derivation.json')]})
    (destination/'asset.json').write_text(json.dumps(manifest, indent=2)+'\n')
    index_path = ROOT/'assets/index.json'
    index = json.loads(index_path.read_text())
    index['assets'][asset_id] = str((destination/'asset.json').relative_to(ROOT/'assets'))
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False)+'\n')
    _, scene = resolve_scene(load_task_config('example_transfer_basket'))
    scene['id'] = f'humanworld_{sid}_a20_flat'
    scene['background_asset'] = asset_id
    scene['background_field'], scene['collision_field'] = 'visual_usd', 'collision_usd'
    scene['fixed_objects'] = [x for x in scene['fixed_objects'] if x['name'] in ('basket_table','basket_source_table')]
    scene['furniture'] = []
    scene.pop('articulated', None)
    # The source scene is already lit in its captured appearance; use neutral fill for G1 and task props.
    for key in ('area_lights','distant_lights','light_probe','shadow_catcher','shader_float_overrides',
                'collision_corrections','lighting_note','lighting_revision'):
        scene.pop(key, None)
    scene['light_intensity'] = 1000.
    scene['coordinate_policy'] = 'Inverse approved task placement; flat task floor, exact source furniture mesh'
    (PLAN.parent/f'scene_{sid}.json').write_text(json.dumps(scene, indent=2)+'\n')
    print(json.dumps(receipt), flush=True)


def placement_matrix(placement):
    """Task frame -> floor-normalized room (row vectors): yaw about z, xy translation, local floor height."""
    c, s = np.cos(np.radians(placement['yaw_deg'])), np.sin(np.radians(placement['yaw_deg']))
    matrix = np.eye(4)
    matrix[0, :2], matrix[1, :2] = (c, s), (-s, c)
    matrix[3, :3] = (*placement['translation_xy_m'], placement['local_floor_z_m'])
    return matrix


def write_kosmo_visual(destination, environment, room_transform, sid, *, transform=None):
    rows = ', '.join('(' + ', '.join(repr(float(v)) for v in row) + ')' for row in room_transform)
    scan = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    description = (f"kosmo_assets {environment}: the splats of HumanWorld scan {sid} (task-scenes scenes/{sid}), "
                   "under the HumanWorld scene.usd's Y-up to Z-up rotation; the collision is derived from the scan's "
                   "own collisions.usdc (collision.usdc, derivation.json)")
    if transform is not None:
        scan = scan @ transform
        description = (f"Room {sid}: the retained scan is rotated into Z-up and registered to the original task frame. "
                       "Robot and object poses, table overlays and collision layers keep their authored coordinates.")
    def number(v):
        return str(round(float(v))) if abs(v - round(float(v))) < 1e-11 else f'{v:.12f}'
    scan_rows = ', '.join('(' + ', '.join(number(v) for v in row) + ')' for row in scan)
    (destination/'visual.usda').write_text(f'''#usda 1.0
(
    defaultPrim = "Room"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Room"
{{
    matrix4d xformOp:transform = ( {rows} )
    uniform token[] xformOpOrder = ["xformOp:transform"]

    def Xform "Scan" (
        doc = "{description}"
        prepend references = @../../../external/kosmo_assets/environments/{environment}/gaussian.usdz@</World/Gaussians>
    )
    {{
        matrix4d xformOp:transform = ({scan_rows})
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
''')


def placement_check(triangles, matrix, lo, hi, z_band=(.02, 1.65)):
    """Retained source triangles that reach into the flat task rectangle between the floor and z_band[1]."""
    hits = 0
    for start in range(0, len(triangles), 200000):
        t = (np.asarray(triangles[start:start+200000], float)-matrix[3, :3]) @ matrix[:3, :3].T
        lower, upper = t.min(axis=1), t.max(axis=1)
        overlap = np.all(upper[:, :2] > lo, axis=1) & np.all(lower[:, :2] < hi, axis=1)
        hits += int((overlap & (upper[:, 2] >= z_band[0]) & (lower[:, 2] <= z_band[1])).sum())
    return dict(geometry='Retained scan triangles overlapping the level task rectangle', z_band_m=list(z_band),
                intersecting_triangles=hits)


def build_kosmo(sid):
    """Author the A20 and B5 flat rooms of a kosmo_assets scan from its recorded placement (KOSMO_E_ROOMS)."""
    spec = json.loads(KOSMO_E_ROOMS.read_text())['rooms'][sid]
    collisions = ROOT/f'cache/humanworld_scenes/usd/{sid}/collisions.usdc'
    if digest(collisions) != spec['source_collision_sha256']:
        raise ValueError(f'{collisions}: run evaluation/runners/fetch_humanworld_collisions.py --room {sid} first')
    floor = spec['source_floor_z_m']
    matrix = placement_matrix(spec['placement'])
    normalize = np.eye(4); normalize[3, 2] = -floor
    room_transform = (normalize @ np.linalg.inv(matrix)).tolist()
    triangles = registered_triangles(collisions, spec)
    index_path = ROOT/'assets/index.json'
    index = json.loads(index_path.read_text())
    for task in ('a20', 'b5'):
        destination = ROOT/f'assets/scenes/project/humanworld_{sid}_{task}_flat'
        destination.mkdir(parents=True, exist_ok=True)
        lo, hi = (np.asarray(v) for v in TASK_RECTANGLES[task])
        check = placement_check(triangles, matrix, lo, hi)
        if check['intersecting_triangles']:
            raise ValueError(f'{sid} {task}: scan geometry inside the task rectangle: {check}')
        write_kosmo_visual(destination, spec['kosmo_environment'], room_transform, sid, transform=registration(spec))
        collision = destination/'collision.usdc'
        removed, retained, fragments = write_collision(collision, triangles, matrix, lo, hi, floor_prim=FLOOR_PRIMS[task])
        receipt = dict(scene=sid, source=f'cache/humanworld_scenes/usd/{sid}/scene.usd',
            source_sha256=spec['source_scene_sha256'], source_triangles=len(triangles),
            original_triangles_retained=retained, floor_triangles_clipped_or_removed=removed,
            boundary_fragment_triangles=fragments, flat_task_rectangle_xy_m=[lo.tolist(), hi.tolist()],
            top_z_m=0., thickness_m=1., friction=.7, room_transform_row_vector=room_transform,
            furniture_decimation=False, placement_check=check, floor_prim=FLOOR_PRIMS[task],
            collision_usdc_sha256=digest(collision), collision_usdc_bytes=collision.stat().st_size,
            source_collision_sha256=spec['source_collision_sha256'],
            source_collision_note=spec.get('source_collision_note') or
                                  f"humanoid-benchmark/task-scenes@{spec['task_scenes_revision'][:8]} "
                                  f"{spec['task_scenes_path']} collisions.usdc",
            source_floor_z_m=floor, task_to_normalized_room_transform_row_vector=matrix.tolist(),
            placement_source=str(KOSMO_E_ROOMS.relative_to(ROOT)))
        if 'source_to_task_scan_row_vector' in spec:
            receipt['source_to_task_scan_row_vector'] = spec['source_to_task_scan_row_vector']
        (destination/'derivation.json').write_text(json.dumps(receipt, indent=2)+'\n')
        asset_id = f'scene:project:humanworld_{sid}_{task}_flat'
        manifest = dict(id=asset_id, type='scene', source=receipt['source'],
            license='CC-BY-4.0',
            files={key: str((destination/file).relative_to(ROOT)) for key, file in
                   [('visual_usd', 'visual.usda'), ('collision_usd', 'collision.usdc'), ('derivation', 'derivation.json')]})
        (destination/'asset.json').write_text(json.dumps(manifest, indent=2)+'\n')
        index['assets'][asset_id] = str((destination/'asset.json').relative_to(ROOT/'assets'))
        # The runtime scene: room 003's definition with this room's background (every E room shares the task layout).
        scene_dir = PLAN.parent if task == 'a20' else ROOT/'configs/examples/b5_policy_evaluation'
        scene = json.loads((scene_dir/'scene_003.json').read_text())
        scene = json.loads(json.dumps(scene).replace('humanworld_003_', f'humanworld_{sid}_'))
        (scene_dir/f'scene_{sid}.json').write_text(json.dumps(scene, indent=2)+'\n')
        print(json.dumps({k: receipt[k] for k in ('scene', 'collision_usdc_sha256', 'placement_check')} | {'task': task}),
              flush=True)
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collision-only', action='store_true',
                        help='Rebuild the registered collision files from the downloaded HumanWorld collision layers')
    parser.add_argument('--task', choices=('a20', 'b5', 'all'), default='a20',
                        help='Collision layers to rebuild. B8 uses the A20 floor.')
    parser.add_argument('--room', choices=ROOMS, action='append', help='Limit to these rooms (repeatable)')
    parser.add_argument('--kosmo-room', action='append', default=[], metavar='SID',
                        help=f'Author the A20 and B5 rooms of this scan from {KOSMO_E_ROOMS.name} (repeatable)')
    args = parser.parse_args()
    if args.kosmo_room:
        for sid in args.kosmo_room:
            build_kosmo(sid)
    elif args.collision_only:
        for sid in args.room or ROOMS:
            for task in (('a20', 'b5') if args.task == 'all' else (args.task,)):
                rebuild_collision(sid, task)
    else:
        if args.task != 'a20':
            parser.error('--task b5/all requires --collision-only')
        # The original authoring screen is not part of this release; 079 / 002: --kosmo-room.
        for sid in args.room or ('085',):
            build(sid)
