"""Build the A10 E (cross-scene) rooms from the pinned Kosmo captures: configs/evaluation/a10_cross_scene_kosmo.json.

The HumanWorld rooms of the original E (configs/evaluation/a10_cross_scene.json) are not distributed; these five
kosmo_assets environments replace them. Per room this writes a registered scene, as the HumanWorld rooms had:

- assets/scenes/project/<id>/visual.usda: the environment's gaussian.usdz (installed under
  assets/external/kosmo_assets) under its Z-up capture transform (scene.usdc /World/Background), then the floor under
  the lane levelled onto z = 0 (plane fit to the floor splats, as the HumanWorld rooms); the recorded lane start and
  heading (capture frame) are carried into the scene frame;
  Kosmo tags its splats display sRGB and the training room's splats are untagged (scene-linear), so every chunk's
  colorSpace:name is set to the untagged default (as infra/assets/build_eval_kosmo_rooms.py drops the tag);
- assets/scenes/project/<id>/collision.usda: floor slab and static boxes from the splat centres
  (evaluation/runners/gs_scan_collision.py --splats), then checked: no box may cut the recorded lane;
- asset.json, configs/scenes/<id>.json, configs/evaluation/a10_cross_scene_kosmo/tasks/<id>.json and the index entries.

The lane (robot start, heading) of each room is recorded in the matrix; it was found with kosmo_lane_screen.py
(a clear 5 m x 2.4 m straight floor corridor). The alignment box stands 3.05 m ahead of the start and 0.75 m to the
right, as in the HumanWorld rooms.

    .venv_sim/bin/python -B evaluation/a10_dr/build_kosmo_e.py [--kosmo assets/external/kosmo_assets]
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MATRIX = REPO / 'configs/evaluation/a10_cross_scene_kosmo.json'
PARTICLE = 'ParticleField3DGaussianSplat'
UNTAGGED = 'lin_rec709_scene'
BOX_AHEAD_M, BOX_RIGHT_M = 3.05, 0.75
LANE_LENGTH_M, LANE_WIDTH_M = 5.0, 2.4


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def capture_frame(scene_usdc):
    """Z-up transform of the capture (row vectors) and the top of the authored floor collider."""
    stage = Usd.Stage.Open(str(scene_usdc), load=Usd.Stage.LoadNone)
    cache = UsdGeom.XformCache()
    to_z_up = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Background')))
    cube = stage.GetPrimAtPath('/World/FloorCollider')
    size = UsdGeom.Cube(cube).GetSizeAttr().Get() or 2.0
    floor_z = float((np.array([0, 0, size / 2, 1]) @ np.array(cache.GetLocalToWorldTransform(cube)))[2])
    return to_z_up, floor_z


def floor_points(gaussian, to_z_up, floor_z):
    """Floor evidence in the Z-up capture frame: splats of opacity >= 0.05 within 15 cm of the authored floor."""
    floor = []
    source = Usd.Stage.Open(str(gaussian))
    for prim in source.Traverse():
        if prim.GetTypeName() != PARTICLE:
            continue
        p = np.asarray(prim.GetAttribute('positions').Get(), np.float64)
        o = np.asarray(prim.GetAttribute('opacities').Get(), np.float64)
        w = (np.c_[p, np.ones(len(p))] @ np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)) @ to_z_up)[:, :3]
        floor.append(w[(o >= .05) & (np.abs(w[:, 2] - floor_z) < .15)])
    return np.concatenate(floor)


def level(floor, floor_z, start, yaw_deg):
    """Level the floor under the lane onto z = 0 (as the HumanWorld rooms, a10_cross_scene_prepare): a plane fitted to
    the floor splats inside the lane rectangle (three 15 mm inlier passes), rotated horizontal about the lane centre.
    Returns the row-vector matrix (capture Z-up -> scene), the fit and the lane start / heading in the scene frame."""
    d = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))])
    centre = np.asarray(start) + (LANE_LENGTH_M / 2 - .4) * d
    q = (floor[:, :2] - centre) @ np.array([d, [-d[1], d[0]]]).T
    lane = floor[(np.abs(q[:, 0]) < LANE_LENGTH_M / 2) & (np.abs(q[:, 1]) < LANE_WIDTH_M / 2)
                 & (np.abs(floor[:, 2] - floor_z) < .1)]
    design = np.c_[lane[:, :2], np.ones(len(lane))]
    coef = np.linalg.lstsq(design, lane[:, 2], rcond=None)[0]
    for _ in range(3):
        error = lane[:, 2] - design @ coef
        keep = np.abs(error - np.median(error)) < .015
        coef = np.linalg.lstsq(design[keep], lane[keep, 2], rcond=None)[0]
    normal = np.r_[-coef[:2], 1.]
    normal /= np.linalg.norm(normal)
    axis = np.cross(normal, [0, 0, 1])
    angle = math.atan2(np.linalg.norm(axis), normal[2])
    rotation = Rotation.from_rotvec(axis / (np.linalg.norm(axis) + 1e-15) * angle).as_matrix()
    origin = np.r_[centre, np.r_[centre, 1] @ coef]
    translation = np.r_[centre, 0.] - rotation @ origin
    matrix = np.eye(4)
    matrix[:3, :3], matrix[3, :3] = rotation.T, translation     # row vectors: [p, 1] @ matrix
    s = np.asarray(start)
    start_scene = (rotation @ np.r_[s, np.r_[s, 1] @ coef] + translation)[:2]
    forward = (rotation @ np.r_[d, coef[:2] @ d])[:2]
    residual = (lane[keep] @ rotation.T + translation)[:, 2]
    fit = dict(z_ax_by_c=coef.tolist(), tilt_deg=math.degrees(angle), lane_floor_splats=int(len(lane)),
               residual_quantiles_m=np.quantile(residual, [.01, .5, .99]).tolist())
    return matrix, fit, dict(position_xy_m=[round(float(v), 4) for v in start_scene],
                             yaw_deg=round(math.degrees(math.atan2(forward[1], forward[0])), 4))


def floor_bounds(floor, matrix):
    """XY extent of the floor evidence in the scene frame, 0.5-99.5 %, metres."""
    xy = (np.c_[floor, np.ones(len(floor))] @ matrix)[:, :2]
    lo, hi = np.percentile(xy, .5, axis=0), np.percentile(xy, 99.5, axis=0)
    return [round(float(v), 2) for v in (*lo, *hi)]


def write_visual(path, gaussian, to_z_up, levelling):
    source = Usd.Stage.Open(str(gaussian))
    chunks = [p.GetPath() for p in source.Traverse() if p.GetTypeName() == PARTICLE]
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, '/Scene')
    stage.SetDefaultPrim(root.GetPrim())
    root.AddTransformOp().Set(Gf.Matrix4d(*map(float, levelling.ravel())))
    room = UsdGeom.Xform.Define(stage, '/Scene/Room')
    room.AddTransformOp().Set(Gf.Matrix4d(*map(float, to_z_up.ravel())))
    room.GetPrim().GetReferences().AddReference(os.path.relpath(gaussian, path.parent).replace(os.sep, '/'))
    for chunk in chunks:   # /World/... in the capture -> /Scene/Room/... here
        over = stage.OverridePrim('/Scene/Room' + str(chunk)[len('/World'):])
        over.CreateAttribute('colorSpace:name', Sdf.ValueTypeNames.Token, custom=False, variability=Sdf.VariabilityUniform).Set(UNTAGGED)
    stage.GetRootLayer().Save()
    return len(chunks)


def lane_hits(collision, start, yaw_deg):
    """Obstacle boxes cutting the lane (start + heading, LANE_LENGTH_M x LANE_WIDTH_M)."""
    d = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))])
    centre = np.asarray(start) + (LANE_LENGTH_M / 2 - .4) * d
    axes = np.array([d, [-d[1], d[0]]])
    hits = []
    stage = Usd.Stage.Open(str(collision))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Cube) and prim.GetName().startswith('obstacle_'):
            t = np.array(prim.GetAttribute('xformOp:translate').Get())
            size = np.array(prim.GetAttribute('xformOp:scale').Get())
            # separating axes: the lane's two and the (axis-aligned) box's two
            q = axes @ (t[:2] - centre)
            on_lane = np.all(np.abs(q) < np.array([LANE_LENGTH_M / 2, LANE_WIDTH_M / 2]) + np.abs(axes) @ (size[:2] / 2))
            lane_half_xy = np.abs(axes.T) @ np.array([LANE_LENGTH_M / 2, LANE_WIDTH_M / 2])
            on_box = np.all(np.abs(t[:2] - centre) < size[:2] / 2 + lane_half_xy)
            if on_lane and on_box:
                hits.append(str(prim.GetPath()))
    return hits


def build(scene_id, room, kosmo):
    env = kosmo / 'environments' / room['environment']
    gaussian, scene_usdc = env / 'gaussian.usdz', env / 'scene.usdc'
    if room.get('gaussian'):  # the same capture from another dataset file (008: task-scenes 008fixed.usd)
        gaussian = REPO / room['gaussian']
    for path, key in ((gaussian, 'gaussian_sha256'), (scene_usdc, 'scene_sha256')):
        if sha256(path) != room[key]:
            raise SystemExit(f'{scene_id}: {path} does not match the pinned SHA-256')
    to_z_up, floor_z = capture_frame(scene_usdc)
    out = REPO / 'assets/scenes/project' / scene_id
    out.mkdir(parents=True, exist_ok=True)
    floor = floor_points(gaussian, to_z_up, floor_z)
    levelling, fit, start = level(floor, floor_z, room['robot_start']['position_xy_m'], room['robot_start']['yaw_deg'])
    chunks = write_visual(out / 'visual.usda', gaussian, to_z_up, levelling)
    asset = dict(id=f'scene:project:{scene_id}', type='scene',
                 source=f'humanoid-benchmark/kosmo_assets environments/{room["environment"]}@{MATRIX_DATA["revision"]}',
                 license='CC-BY-4.0',
                 status='a10_cross_scene_kosmo',
                 files=dict(visual_usd=str((out / 'visual.usda').relative_to(REPO)),
                            collision_usd=str((out / 'collision.usda').relative_to(REPO))),
                 coordinate_policy='Kosmo Z-up capture frame, floor under the lane levelled onto z=0 (capture_to_scene)',
                 collision_floor=dict(bounds_xy_m=floor_bounds(floor, levelling), top_z_source_units=0.,
                                      friction=.7, restitution=0.),
                 source_revision=MATRIX_DATA['revision'], capture_to_z_up=to_z_up.tolist(), floor_z_capture=floor_z,
                 capture_to_scene=levelling.tolist(), floor_fit=fit,
                 splat_chunks=chunks,
                 limitations=['Static boxes from splat centres; overhangs are solid; evaluation only.'])
    write(out / 'asset.json', asset)
    write(REPO / 'configs/scenes' / f'{scene_id}.json',
          dict(schema_version=1, id=scene_id, compiler='gaussian_floor_v1', background_asset=asset['id'],
               background_field='visual_usd', collision_field='collision_usd', light_intensity=100, instances=[],
               coordinate_policy=asset['coordinate_policy'],
               walking_probe=dict(spawn_xy_source_units=start['position_xy_m'])))
    for path, group, key, value in (
            (REPO / 'assets/index.json', 'assets', asset['id'], f'scenes/project/{scene_id}/asset.json'),
            (REPO / 'configs/index.json', 'scenes', scene_id, f'scenes/{scene_id}.json')):
        index = json.loads(path.read_text())
        index[group][key] = value
        write(path, index)
    command = [sys.executable, '-B', str(REPO / 'evaluation/runners/gs_scan_collision.py'), scene_id, '--splats',
               '--res', '.1', '--tolerance', '.05', '--spawn', *map(str, start['position_xy_m'])]
    process = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    (out / 'collision_generation.log').write_text(process.stdout + process.stderr)
    if process.returncode:
        raise SystemExit(f'{scene_id}: collision generation failed\n{process.stderr[-1500:]}')
    hits = lane_hits(out / 'collision.usda', start['position_xy_m'], start['yaw_deg'])
    if hits:
        raise SystemExit(f'{scene_id}: generated obstacles cut the lane: {hits[:4]}')
    yaw = math.radians(start['yaw_deg'])
    box = [start['position_xy_m'][0] + BOX_AHEAD_M * math.cos(yaw) + BOX_RIGHT_M * math.sin(yaw),
           start['position_xy_m'][1] + BOX_AHEAD_M * math.sin(yaw) - BOX_RIGHT_M * math.cos(yaw), 0.]
    write(REPO / room['task_config'],
          dict(schema_version=2, id='trolley_push', scene=scene_id,
               layout=dict(robot_start=start, add_fixed_objects=[dict(name='alignment_box', position_m=box)])))
    print(json.dumps(dict(scene=scene_id, chunks=chunks, tilt_deg=round(fit['tilt_deg'], 3),
                          residual_m=[round(v, 4) for v in fit['residual_quantiles_m']], start=start, lane_hits=0)), flush=True)


def main():
    global MATRIX_DATA
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--kosmo', type=Path, default=REPO / 'assets/external/kosmo_assets')
    parser.add_argument('scenes', nargs='*', help='default: every scene of the matrix')
    args = parser.parse_args()
    MATRIX_DATA = json.loads(MATRIX.read_text())
    for scene_id in args.scenes or sorted(MATRIX_DATA['scenes']):
        build(scene_id, MATRIX_DATA['scenes'][scene_id], args.kosmo.resolve())


MATRIX_DATA = None

if __name__ == '__main__':
    main()
