"""Head/chest D455 views (no robot body) from candidate G1 start poses in the registered eai scene, for
matching the first frame of real recordings. Poses are pelvis x y yaw_deg; waist is assumed straight.

    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python \
        evaluation/runners/eai_start_pose_views.py --output results/outputs/<dir> --pose -1.6 -3.3 20 [--top -0.9 -3.2]
"""
import argparse
import math
from pathlib import Path

import newton
import numpy as np
from PIL import Image
from pxr import Gf, UsdGeom, Usd
from scipy.spatial.transform import Rotation

from humanoid_newton.engine.scene_builder import AssetSceneBuilder
from humanoid_newton.rendering.camera_mounts import optical_pose
from humanoid_newton.rendering.splat_render import MODE, SAMPLES_PER_STEP, apply_splat_render_profile, render_still
from humanoid_newton.runtime.project_catalog import build_project_scene
from humanoid_newton.runtime.project_scene import author_scene_lighting
from gs_lab_collision_floor import Manager
from gs_lab_fridge import read_config
from render_gs_first_frame import add_camera, add_product

PELVIS_Z = 0.793
PELVIS_TO_TORSO = np.array([-0.0039635, 0., 0.044])  # g1_29dof_with_inspire_official_hand.xml, waist at zero
# Real recordings are 640x480 (4:3); keep the D455 65 deg vertical field of view -> 80.7 deg horizontal.
RESOLUTION = (640, 480)
APERTURE = (36., 27.)
FOCAL = APERTURE[1] / 2 / math.tan(math.radians(65.) / 2)


def mount_camera(stage, path, pelvis_xy, yaw_deg, mount):
    torso = Rotation.from_euler('z', yaw_deg, degrees=True)
    origin = np.array([*pelvis_xy, PELVIS_Z]) + torso.apply(PELVIS_TO_TORSO)
    position, rotation = optical_pose(mount)
    eye = origin + torso.apply(position)
    world = torso * rotation  # USD camera: looks along -z, +y up
    target = eye + world.apply([0., 0., -1.])
    up = world.apply([0., 1., 0.])
    camera = add_camera(stage, path, eye.tolist(), target.tolist(), FOCAL, up=tuple(up), vertical_aperture=APERTURE[1])
    camera.CreateHorizontalApertureAttr(APERTURE[0])
    return camera


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', default='eai_room_fridge_001')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--pose', nargs=3, type=float, action='append', default=[], help='pelvis x y yaw_deg')
    p.add_argument('--top', nargs=2, type=float, help='also render a top-down view centred here (x up in image)')
    p.add_argument('--top-height', type=float, default=2.5, help='below the scanned ceiling')
    p.add_argument('--top-focal', type=float, default=14., help='mm on a 36 mm square aperture')
    p.add_argument('--top-res', type=int, default=960)
    p.add_argument('--place', nargs=4, action='append', default=[], metavar=('NAME', 'X', 'Y', 'YAW'),
                   help='in-memory override of a scene instance pose (the scene file is not changed)')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = read_config(args.scene)
    for name, x, y, yaw in args.place:
        (item,) = [i for i in config['instances'] if i['name'] == name]
        item['position_m'][:2] = [float(x), float(y)]
        item['rotation_deg'][2] = float(yaw)
    stage = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    scene = AssetSceneBuilder(Manager(), stage)
    scene.builder.begin_world(); build_project_scene(scene, config); scene.builder.end_world()
    labels = scene.builder.body_label
    model = scene.builder.finalize(device='cpu')
    author_scene_lighting(stage, config)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    for label, pose in zip(labels, state.body_q.numpy()):
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(label))
        xf.ClearXformOpOrder()
        q = pose[3:]
        xf.AddTransformOp(opSuffix='native_pose').Set(
            Gf.Matrix4d(Gf.Rotation(Gf.Quatd(float(q[3]), *map(float, q[:3]))), Gf.Vec3d(*map(float, pose[:3]))))
    views = {}
    for x, y, yaw in args.pose:
        for mount in ('head', 'chest'):
            views[f'{mount}_x{x:+.2f}_y{y:+.2f}_yaw{yaw:+04.0f}'] = (
                lambda path, x=x, y=y, yaw=yaw, mount=mount: mount_camera(stage, path, (x, y), yaw, mount), RESOLUTION)
    if args.top:
        cx, cy = args.top
        views['top'] = (lambda path: add_camera(stage, path, (cx, cy, args.top_height), (cx, cy, 0.), args.top_focal,
                                                 up=(1., 0., 0.), vertical_aperture=36.), (args.top_res, args.top_res))
    for name, (make, resolution) in views.items():
        camera = make('/Render/Camera')
        product = add_product(stage, '/Render/Product', camera, resolution, SAMPLES_PER_STEP, MODE)
        apply_splat_render_profile(stage, [product])
        path = args.output / f'{name}.usda'
        stage.GetRootLayer().Export(str(path))
        (image,) = render_still(path, [product], args.output / f'{name}.log', steps=32)
        Image.fromarray(image.astype(np.uint8)).save(args.output / f'{name}.png')
        path.unlink()
        stage.RemovePrim('/Render')
        print(name, flush=True)


if __name__ == '__main__':
    main()
