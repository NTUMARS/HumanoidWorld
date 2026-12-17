"""Build the A3/A7 E rooms from the pinned Kosmo captures (configs/scenes/eval_e_rooms_kosmo.json).

For each room and task: the environment's full Gaussian capture (gaussian.usdz) under its Z-up transform
(scene.usdc /World/Background), placed in the task frame (room yaw about its capture centre, shift, floor to z = 0)
and cropped round the task object: within the crop radius (xy) and height band, opacity at or above the minimum,
the object's own volume cleared, at most max_splats (the most opaque). The splat attributes are copied unchanged; the
placement is the transform of /Room, so view-dependent colour turns with the room. Writes, per task and room,
assets/scenes/project/eval_ek_<task>_<scene>/ visual.usdc, collision.usda (the floor and a wall slab behind the
object) and asset.json, registers them in assets/index.json and checks the crop against the recorded splat count and
SHA-256 (``--record`` writes them instead, for a new placement).

    # sources from the Hub (HF_TOKEN or a cached login with access to the private dataset)
    .venv_sim/bin/python -B -m infra.assets.build_eval_kosmo_rooms
    # or from a local copy laid out like the dataset (environments/<NN_ID_name>/gaussian.usdz, scene.usdc)
    .venv_sim/bin/python -B -m infra.assets.build_eval_kosmo_rooms --source /data/kosmo_assets
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from evaluation.task_suites.room_layouts import LAYOUT, LAYOUT_PATH, REAR_DEPTH, ROOMS, TARGET, WALL_GAP_M, asset_id

# The task object in the training frame (the shared initial scene, configs/tasks/eai_kitchen_initial_scene.yaml):
# position, yaw and the box it occupies (front-to-back depth from the rear, half width), cleared of room splats.
OBJECTS = {
    'A3': {'position_m': [-6.4566, -2.4405, 0.0], 'yaw_deg': -1.2, 'depth_m': 1.25, 'half_width_m': .36, 'height_m': 1.9},
    'A7': {'position_m': [-6.51, -3.345, .07], 'yaw_deg': -1.2, 'depth_m': 1.25, 'half_width_m': .46, 'height_m': .95},
}
PARTICLE = 'ParticleField3DGaussianSplat'
FLOOR_KEEP_M = .06   # the captured floor under and in front of the object stays
# Kosmo tags its splats display-referred sRGB; the training room's splats carry no tag (scene-linear) and the policy
# cameras' exposure is set for those, so the tagged capture renders washed out. Copy the colours untagged.
DROPPED = ('colorSpace:name',)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch(room, source, repo=None):
    """The room's gaussian.usdz and scene.usdc, from ``source`` or the pinned dataset revision; SHA-256 checked.

    A room with ``gaussian`` takes its splats from that dataset file instead of the environment's gaussian.usdz (same
    capture and frame; 13_008 uses task-scenes 008fixed.usd); its Z-up transform stays the
    environment's scene.usdc. A dataset path under assets/ is installed in the checkout itself."""
    files = {}
    for name in ('gaussian.usdz', 'scene.usdc'):
        relative = f'environments/{room["environment"]}/{name}'
        if name == 'gaussian.usdz' and room.get('gaussian'):
            relative = room['gaussian']['path']
        if source and relative.startswith('assets/') and repo is not None:
            path = Path(repo) / relative
        elif source:
            path = Path(source) / relative
        else:
            from evaluation.hb_eval.hub import hf_hub_download
            path = Path(hf_hub_download(LAYOUT['source']['dataset'], relative, repo_type='dataset',
                                        revision=LAYOUT['source']['revision']))
        expected = room['gaussian']['sha256'] if name == 'gaussian.usdz' and room.get('gaussian') else room['sha256'][name]
        if _sha256(path) != expected:
            raise ValueError(f'{path}: SHA-256 differs from {LAYOUT_PATH.name} ({expected})')
        files[name] = path
    return files


def background_transform(scene_usdc):
    """The capture's Z-up transform (row vectors: world = [p, 1] @ M)."""
    stage = Usd.Stage.Open(str(scene_usdc), load=Usd.Stage.LoadNone)
    prim = stage.GetPrimAtPath('/World/Background')
    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim))


def placement_matrix(placement):
    """Row-vector matrix taking Z-up capture points into the task frame: rotate yaw about the centre, shift, floor
    to z = 0."""
    yaw = math.radians(placement['yaw_deg'])
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = placement['centre_xy']
    sx, sy = placement['shift_xy']
    m = np.eye(4)
    m[0, :2] = c, s
    m[1, :2] = -s, c
    m[3, :3] = (sx - (c*cx - s*cy), sy - (s*cx + c*cy), -placement['floor_z'])
    return m


def _object_mask(points, task):
    spec = OBJECTS[task]
    yaw = math.radians(spec['yaw_deg'])
    d = points[:, :2] - spec['position_m'][:2]
    along = d[:, 0]*math.cos(yaw) + d[:, 1]*math.sin(yaw)     # +x: the object's front
    across = -d[:, 0]*math.sin(yaw) + d[:, 1]*math.cos(yaw)
    rear = REAR_DEPTH[task] + WALL_GAP_M - .01
    return ((along > -rear) & (along < spec['depth_m'] - rear) & (np.abs(across) < spec['half_width_m'])
            & (points[:, 2] > FLOOR_KEEP_M) & (points[:, 2] < spec['height_m'] + spec['position_m'][2]))


def crop(gaussian_usdz, to_z_up, placement, task):
    """The kept splats of every chunk: {chunk path: indices} and the count / digest of the crop."""
    settings = LAYOUT['crop']
    world = to_z_up @ placement_matrix(placement)
    target = np.array(OBJECTS[task]['position_m'][:2])
    stage = Usd.Stage.Open(str(gaussian_usdz))
    chunks = [prim for prim in stage.Traverse() if prim.GetTypeName() == PARTICLE]
    candidates = []
    for n, prim in enumerate(chunks):
        positions = np.asarray(prim.GetAttribute('positions').Get(), np.float64)
        opacity = np.asarray(prim.GetAttribute('opacities').Get(), np.float64)
        local = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
        p = (np.c_[positions, np.ones(len(positions))] @ local @ world)[:, :3]
        keep = ((np.linalg.norm(p[:, :2] - target, axis=1) <= settings['radius_m'])
                & (p[:, 2] >= settings['z_m'][0]) & (p[:, 2] <= settings['z_m'][1])
                & (opacity >= settings['min_opacity']) & ~_object_mask(p, task))
        index = np.flatnonzero(keep)
        candidates.append((np.full(len(index), n), index, opacity[index]))
    chunk = np.concatenate([c[0] for c in candidates])
    index = np.concatenate([c[1] for c in candidates])
    opacity = np.concatenate([c[2] for c in candidates])
    order = np.lexsort((index, chunk, -opacity))[:settings['max_splats']]   # most opaque first, ties by position
    chosen = {}
    for n in np.unique(chunk[order]):
        chosen[chunks[n].GetPath()] = np.sort(index[order][chunk[order] == n])
    digest = hashlib.sha256()
    for path in sorted(chosen, key=str):
        prim = stage.GetPrimAtPath(path)
        idx = chosen[path]
        digest.update(str(path).encode())
        digest.update(np.asarray(prim.GetAttribute('positions').Get(), np.float32)[idx].tobytes())
        digest.update(np.asarray(prim.GetAttribute('opacities').Get(), np.float32)[idx].tobytes())
    return stage, chosen, int(sum(len(i) for i in chosen.values())), digest.hexdigest()


def write_visual(path, stage, chosen, to_z_up, placement):
    out = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(out, 1.)
    room = UsdGeom.Xform.Define(out, '/Room')
    out.SetDefaultPrim(room.GetPrim())
    room.AddTransformOp().Set(Gf.Matrix4d(placement_matrix(placement).tolist()))
    background = UsdGeom.Xform.Define(out, '/Room/Background')
    background.AddTransformOp().Set(Gf.Matrix4d(to_z_up.tolist()))
    UsdGeom.Xform.Define(out, '/Room/Background/Gaussians')
    for n, (source_path, idx) in enumerate(sorted(chosen.items(), key=lambda item: str(item[0]))):
        source = stage.GetPrimAtPath(source_path)
        local = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(source))
        if not np.allclose(local, np.eye(4)):
            raise ValueError(f'{source_path}: chunks with their own transform are not supported')
        prim = out.DefinePrim(f'/Room/Background/Gaussians/chunk_{n:04d}', PARTICLE)
        count = len(source.GetAttribute('positions').Get())
        for attribute in source.GetAttributes():
            value = attribute.Get()
            if value is None or attribute.GetName() in DROPPED:
                continue
            target = prim.CreateAttribute(attribute.GetName(), attribute.GetTypeName(), attribute.IsCustom())
            if attribute.GetName() == 'extent':
                positions = np.asarray(source.GetAttribute('positions').Get())[idx]
                target.Set([Gf.Vec3f(*positions.min(0).tolist()), Gf.Vec3f(*positions.max(0).tolist())])
            elif hasattr(value, '__len__') and not isinstance(value, str) and len(value) and len(value) % count == 0:
                array = np.asarray(value)
                per = len(value) // count
                kept = array.reshape(count, per, *array.shape[1:])[idx].reshape(len(idx) * per, *array.shape[1:])
                target.Set(type(value).FromNumpy(kept) if hasattr(type(value), 'FromNumpy') else kept.tolist())
            else:
                target.Set(value)
            for key, meta in attribute.GetAllMetadata().items():
                if key not in ('typeName', 'custom', 'variability', 'default'):
                    target.SetMetadata(key, meta)
    out.GetRootLayer().Save()


def write_collision(path, task):
    """The floor and a wall slab behind the object, in the task frame."""
    spec = OBJECTS[task]
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    room = UsdGeom.Xform.Define(stage, '/Room')
    stage.SetDefaultPrim(room.GetPrim())
    material = UsdShade.Material.Define(stage, '/Room/Friction')
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(.7)
    physics.CreateDynamicFrictionAttr(.7)
    physics.CreateRestitutionAttr(0.)
    x, y, _ = spec['position_m']
    yaw = spec['yaw_deg']
    rear = REAR_DEPTH[task] + WALL_GAP_M + .05
    a = math.radians(yaw)
    for name, centre, size, rotate in (
        ('Floor', (x, y, -.05), (20., 20., .1), 0.),
        ('Wall', (x - rear*math.cos(a), y - rear*math.sin(a), 1.3), (.1, 2.4, 2.6), yaw),
    ):
        shape = UsdGeom.Cube.Define(stage, '/Room/' + name)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*centre))
        shape.AddRotateZOp().Set(rotate)
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        shape.CreatePurposeAttr('proxy')
        shape.MakeInvisible()
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material, materialPurpose='physics')
    stage.GetRootLayer().Save()


def build(repo, source=None, record=False, tasks=('A3', 'A7')):
    index_path = repo / 'assets/index.json'
    index = json.loads(index_path.read_text(encoding='utf-8'))
    layout = json.loads(LAYOUT_PATH.read_text(encoding='utf-8'))
    for room_index, room in enumerate(ROOMS):
        files = fetch(room, source, repo)
        to_z_up = background_transform(files['scene.usdc'])
        for task in tasks:
            placement = room['placements'][task]
            stage, chosen, count, digest = crop(files['gaussian.usdz'], to_z_up, placement, task)
            if record:
                layout['rooms'][room_index]['placements'][task].update(splats=count, splat_sha256=digest)
            elif (count, digest) != (placement['splats'], placement['splat_sha256']):
                raise ValueError(f'{task} {room["scene"]}: crop {count} splats {digest} differs from the record '
                                 f'{placement["splats"]} {placement["splat_sha256"]}')
            asset = asset_id(task, room)
            folder = repo / 'assets/scenes/project' / asset.rsplit(':', 1)[1]
            folder.mkdir(parents=True, exist_ok=True)
            for old in ('visual.usdc', 'collision.usda'):
                (folder / old).unlink(missing_ok=True)
            write_visual(folder / 'visual.usdc', stage, chosen, to_z_up, placement)
            write_collision(folder / 'collision.usda', task)
            manifest = {
                'id': asset, 'type': 'scene',
                'source': (f'{LAYOUT["source"]["dataset"]}@{LAYOUT["source"]["revision"]} '
                           f'{room["gaussian"]["path"] if room.get("gaussian") else "environments/" + room["environment"]}'
                           f', cropped round the {task} object ({LAYOUT_PATH.name})'),
                'license': 'CC-BY-4.0',
                'status': 'static_layout', 'coordinate_policy': 'metres, Z up, original task fixture frame',
                'wall_gap_m': WALL_GAP_M, 'target': TARGET[task], 'splats': count, 'splat_sha256': digest,
                'files': {'visual_usd': str((folder / 'visual.usdc').relative_to(repo)),
                          'collision_usd': str((folder / 'collision.usda').relative_to(repo))},
            }
            (folder / 'asset.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            index['assets'][asset] = str((folder / 'asset.json').relative_to(repo / 'assets'))
            print(task, room['scene'], count, digest[:12], flush=True)
    index_path.write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    if record:
        LAYOUT_PATH.write_text(json.dumps(layout, indent=1) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--source', type=Path, help='a local copy laid out like the dataset (default: the Hub)')
    parser.add_argument('--task', choices=('A3', 'A7'), action='append')
    parser.add_argument('--record', action='store_true', help='write the crop count and digest into the layout')
    args = parser.parse_args()
    build(args.repo.resolve(), args.source, args.record, tuple(args.task or ('A3', 'A7')))


if __name__ == '__main__':
    main()
