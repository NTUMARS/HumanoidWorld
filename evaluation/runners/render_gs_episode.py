"""Replay a recorded G1 episode over a Gaussian-splat room with OVRTX (visual only, no physics).

Robot body world poses come from the episode's `body_q`; visuals are the MJCF meshes of the same
G1 model the simulation used. The whole trajectory is moved by one rigid floor transform into
the splat room and checked against the splat occupancy map before rendering. Contact shadows use
the differential passes of render_gs_first_frame.py (static passes rendered once per camera).

    .venv_sim/bin/python evaluation/runners/render_gs_episode.py room30k.usdc EPISODE out.mp4 \
        --frames 200 560 --place 0.4 -1.2 --path-yaw 90 --views ex ey ez tx ty tz
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from render_gs_first_frame import add_camera, add_floor_proxy, add_product, make_probe  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
G1_MJCF = REPO / 'whole_body_controller/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_inspire_hand.xml'
ROBOT_PREFIX = '/World/envs/env_0/g1/'


def read_stl(path):
    data = Path(path).read_bytes()
    count = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    if len(data) != 84 + 50 * count:
        raise ValueError(f'{path}: only binary STL is supported')
    tris = np.frombuffer(data, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count, 84)['v']
    return tris.reshape(-1, 3)


def mjcf_visuals(mjcf):
    """{body: [(mesh vertices in body frame, rgba)]} for every mesh geom of the MJCF."""
    root = ET.parse(mjcf).getroot()
    meshdir = Path(mjcf).parent / root.find('compiler').get('meshdir', '')
    files = {m.get('name'): meshdir / m.get('file') for m in root.iter('mesh')}
    visuals = {}
    for body in root.iter('body'):
        for geom in body.findall('geom'):
            if geom.get('type') != 'mesh':
                continue
            points = read_stl(files[geom.get('mesh')])
            w, x, y, z = map(float, geom.get('quat', '1 0 0 0').split())
            points = Rotation.from_quat([x, y, z, w]).apply(points) + np.fromstring(geom.get('pos', '0 0 0'), sep=' ')
            rgba = np.fromstring(geom.get('rgba', '0.7 0.7 0.7 1'), sep=' ')
            visuals.setdefault(body.get('name'), []).append((points, rgba))
    return visuals


def load_trajectory(episode, first, last, stride):
    labels = json.loads((episode / 'metadata.json').read_text())['body_labels']
    robot = [i for i, label in enumerate(labels) if label.startswith(ROBOT_PREFIX)]
    poses = []
    with (episode / 'states.jsonl').open() as stream:
        for index, line in enumerate(stream):
            if index >= last:
                break
            if index >= first and (index - first) % stride == 0:
                poses.append(np.asarray(json.loads(line)['body_q'], np.float64)[robot])
    names = [labels[i][len(ROBOT_PREFIX):] for i in robot]
    poses = np.asarray(poses)  # (frames, bodies, px py pz qx qy qz qw)
    if not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-3):
        raise ValueError('episode has non-unit body quaternions')
    return names, poses


def place_trajectory(names, poses, place, path_yaw):
    """Rigid floor transform: start pelvis at `place`, start-to-end pelvis direction along `path_yaw`."""
    pelvis = poses[:, names.index('pelvis'), :2]
    heading = np.arctan2(*(pelvis[-1] - pelvis[0])[::-1])
    turn = Rotation.from_euler('z', np.radians(path_yaw) - heading)
    out = poses.copy()
    flat = poses[..., :3] - np.r_[pelvis[0], 0]
    out[..., :3] = turn.apply(flat.reshape(-1, 3)).reshape(flat.shape) + np.r_[place, 0]
    out[..., 3:] = (turn * Rotation.from_quat(poses[..., 3:].reshape(-1, 4))).as_quat().reshape(poses[..., 3:].shape)
    return out


def check_clearance(names, poses, occupancy, radius):
    """Fraction of frames whose pelvis disc touches an occupied cell (splats 6 cm-1.5 m above floor)
    or whose pelvis is not over observed floor (unobserved space would otherwise look free)."""
    from scipy.ndimage import binary_dilation
    grid = np.load(occupancy)
    obstacle, res, (x0, y0) = grid['obst'] >= 3, float(grid['res']), grid['origin']
    floor = binary_dilation(grid['floor'] > 0, iterations=3)
    offsets = np.stack(np.meshgrid(*[np.arange(-radius, radius + res, res)] * 2), -1).reshape(-1, 2)
    offsets = offsets[np.linalg.norm(offsets, axis=1) <= radius]
    hits = []
    for xy in poses[:, names.index('pelvis'), :2]:
        cells = np.floor((xy + offsets - (x0, y0)) / res).astype(int)
        inside = (cells >= 0).all(1) & (cells[:, 0] < obstacle.shape[1]) & (cells[:, 1] < obstacle.shape[0])
        centre = np.floor((xy - (x0, y0)) / res).astype(int)
        on_floor = inside.all() and floor[centre[1], centre[0]]
        hits.append(bool(obstacle[cells[inside, 1], cells[inside, 0]].any()) or not on_floor)
    return float(np.mean(hits))


def add_robot(stage, mjcf, names, poses):
    """Animate the production G1 visuals (anodized-aluminium MDL, smooth normals) with recorded body poses."""
    import mujoco
    if str(REPO / 'src') not in sys.path:
        sys.path.insert(0, str(REPO / 'src'))
    from humanoid_newton.rendering.mjcf_visuals import attach_mjcf_visuals
    UsdGeom.Xform.Define(stage, '/World/G1')
    attach_mjcf_visuals(stage, '/World/G1', mujoco.MjModel.from_xml_path(str(mjcf)))
    for b, name in enumerate(names):
        prim = stage.GetPrimAtPath(f'/World/G1/{name}')
        if not prim:
            continue
        op = UsdGeom.Xformable(prim).AddTransformOp()
        for t, pose in enumerate(poses[:, b]):
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
            matrix[:3, 3] = pose[:3]
            op.Set(Gf.Matrix4d(*matrix.T.reshape(-1).tolist()), Usd.TimeCode(t))


def build_stage(path, args, views, splats, robot, proxy, frames):
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(max(frames - 1, 0))
    stage.SetTimeCodesPerSecond(1)  # ovstage.update_from_usd_time takes seconds; keep one time code per frame
    UsdGeom.Xform.Define(stage, '/World')
    if splats:
        stage.DefinePrim('/World/Background').GetReferences().AddReference(os.path.relpath(args.splats.resolve(), path.parent))
    if robot:
        add_robot(stage, *robot)
    if proxy:
        add_floor_proxy(stage)
    dome = UsdLux.DomeLight.Define(stage, '/World/Dome')
    dome.CreateIntensityAttr(args.dome)
    if args.probe:
        dome.CreateTextureFileAttr(str(args.probe.resolve()))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    products = [add_product(stage, f'/Render/Product{i}', add_camera(stage, f'/Render/Camera{i}', v[:3], v[3:], args.focal),
                            args.resolution, args.spp) for i, v in enumerate(views)]
    stage.GetRootLayer().Save()
    return products


def render_sequence(stage_path, products, frames, steps, log_path, *, until_converged=False,
                    max_steps=256, progress_path=None, read_gpu_transforms=None):
    """Render fixed time codes with a bounded step budget or actual PT convergence.

`samplesPerPixel` is the total-sample stop criterion, not samples per call.
Animated updates can reset accumulation; `FrameOutput.converged` is the oracle.
"""
    from humanoid_newton.rendering.render_vars import render_var
    import ovrtx
    import ovstage
    renderer = ovrtx.Renderer(ovrtx.RendererConfig(log_file_path=str(log_path),
                                                read_gpu_transforms=read_gpu_transforms))
    native = ovstage.Stage('humanoid.gs_episode')
    try:
        renderer.attach_ovstage(native)
        ovstage.population.open_usd(native, str(stage_path), ordinal=1, time_code=0.)
        native.advance_write_floor(1, ovstage.Scope.ALL).wait()
        ordinal = 1
        for frame in range(frames):
            budget = max_steps if until_converged else steps
            convergence = {}
            progress = {}
            for substep in range(budget):
                ordinal += 1
                if not until_converged or substep == 0:
                    ovstage.population.update_from_usd_time(native, ordinal, float(frame))
                native.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
                results = renderer.step(set(products), .1, ordinal=ordinal)
                images = {}
                for name, result in results.items():
                    for out in result.frames:
                        convergence[str(name)] = bool(out.converged)
                        progress[str(name)] = int(out.progression)
                        mapped = render_var(out, 'LdrColor').map(device=ovrtx.Device.CPU)
                        view = np.from_dlpack(mapped)
                        images[str(name)] = view.copy()[..., :3].astype(np.float32)
                        del view
                        mapped.unmap()
                        del mapped
                del results
                if until_converged and len(convergence) == len(products) and all(convergence.values()):
                    break
            if until_converged and (len(convergence) != len(products) or not all(convergence.values())):
                raise RuntimeError(f'Frame {frame} did not converge within {budget} steps: {progress}')
            if progress_path is not None:
                with Path(progress_path).open('a') as stream:
                    stream.write(json.dumps({'frame': frame, 'renderer_steps': substep + 1,
                        'progression': progress, 'converged': convergence}) + '\n')
            yield [images[str(p)] for p in products]
    finally:
        renderer.detach_ovstage()
        native.destroy()
        renderer.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('splats', type=Path)
    parser.add_argument('episode', type=Path)
    parser.add_argument('output', type=Path, help='.mp4 video; a contact sheet PNG is written next to it')
    parser.add_argument('--frames', type=int, nargs=2, default=[0, 100], help='episode frame range [first, last)')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--place', type=float, nargs=2, default=[0., 0.], help='start pelvis floor position (m)')
    parser.add_argument('--path-yaw', type=float, default=90., help='direction of the start-to-end displacement (deg)')
    parser.add_argument('--occupancy', type=Path, help='occupancy .npz; refuses trajectories through furniture')
    parser.add_argument('--clearance', type=float, default=.25)
    parser.add_argument('--views', type=float, nargs='+', required=True, help='eye/target sextuples')
    parser.add_argument('--focal', type=float, default=16.)
    parser.add_argument('--resolution', type=int, nargs=2, default=[960, 640])
    parser.add_argument('--spp', type=int, default=64)
    parser.add_argument('--steps', type=int, default=6, help='renderer steps accumulated per frame')
    parser.add_argument('--dome', type=float, default=1000.)
    parser.add_argument('--probe', type=Path)
    parser.add_argument('--probe-at', type=float, nargs=3)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()

    names, poses = load_trajectory(args.episode, *args.frames, args.stride)
    poses = place_trajectory(names, poses, args.place, args.path_yaw)
    pelvis = poses[:, names.index('pelvis'), :2]
    print(f'{len(poses)} frames, pelvis x {pelvis[:, 0].min():.2f}..{pelvis[:, 0].max():.2f}, '
          f'y {pelvis[:, 1].min():.2f}..{pelvis[:, 1].max():.2f}', flush=True)
    if args.occupancy:
        blocked = check_clearance(names, poses, args.occupancy, args.clearance)
        print(f'frames with pelvis disc ({args.clearance} m) on furniture: {blocked:.1%}', flush=True)
        if blocked > 0 and not args.check_only:
            raise SystemExit('trajectory crosses occupied cells; adjust --place/--path-yaw')
    if args.check_only:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)  # the H.264 writer refuses to overwrite
    stem = args.output.with_suffix('')
    if args.probe_at:
        probe_args = argparse.Namespace(splats=args.splats, frames=32)
        args.probe = make_probe(probe_args, args.probe_at, args.probe or Path(f'{stem}_probe.png'))
    views = np.asarray(args.views).reshape(-1, 6)
    robot = (G1_MJCF, names, poses)
    count = len(poses)
    static = {}
    for name, flags in {'N': (True, None, False), 'C': (False, None, True)}.items():
        path = Path(f'{stem}.{name}.usda')
        static[name] = next(render_sequence(path, build_stage(path, args, views, *flags, 1), 1, 16, Path(f'{stem}.{name}.log')))
    path_a, path_b = Path(f'{stem}.A.usda'), Path(f'{stem}.B.usda')
    # One renderer at a time: cache the robot passes (A colour, B floor-proxy luminance) as uint8.
    seq_a = [[v.astype(np.uint8) for v in f] for f in
             render_sequence(path_a, build_stage(path_a, args, views, True, robot, False, count), count, args.steps, Path(f'{stem}.A.log'))]
    print('pass A done', flush=True)
    seq_b = [[v.mean(axis=2, keepdims=True).astype(np.uint8) for v in f] for f in
             render_sequence(path_b, build_stage(path_b, args, views, False, robot, True, count), count, args.steps, Path(f'{stem}.B.log'))]
    print('pass B done', flush=True)

    sys.path.insert(0, str(REPO / 'whole_body_controller'))
    from gear_sonic.utils.video import H264Writer
    writer, sheet = None, []
    fps = 10 / args.stride
    for index, (a_views, b_views) in enumerate(zip(seq_a, seq_b)):
        tiles = []
        for a, b, n, c in zip(a_views, b_views, static['N'], static['C']):
            a, b = a.astype(np.float32), b.astype(np.float32)
            mesh = np.abs(a - n).max(axis=2, keepdims=True) > 6
            shadow = np.clip((b + 1) / (c.mean(axis=2, keepdims=True) + 1), 0, 1)
            tiles.append(np.where(mesh, a, n * shadow))
        frame = np.clip(np.concatenate(tiles, axis=1), 0, 255).astype(np.uint8)
        if writer is None:
            writer = H264Writer(args.output, fps, frame.shape[1], frame.shape[0])
        writer.write(frame)
        if index % max(1, int(2 * fps)) == 0:
            sheet.append(frame)
        if index % 20 == 0:
            print(f'frame {index}/{count}', flush=True)
    writer.release()
    columns = 4
    sheet += [np.zeros_like(sheet[0])] * (-len(sheet) % columns)
    rows = [np.concatenate(sheet[r:r + columns], axis=1) for r in range(0, len(sheet), columns)]
    Image.fromarray(np.concatenate(rows, axis=0)).resize(
        (rows[0].shape[1] // 2, len(rows) * rows[0].shape[0] // 2)).save(f'{stem}_sheet.png')
    print(args.output, f'{stem}_sheet.png')


if __name__ == '__main__':
    main()
