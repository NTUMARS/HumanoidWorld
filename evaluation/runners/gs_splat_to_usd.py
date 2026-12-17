"""Wrap a 3D Gaussian Splatting capture as a Z-up, metre-scale USD ParticleField3DGaussianSplat.

Prototype for real-capture backgrounds: OVRTX renders the splat natively next to our mesh robot
and assets. The floor is found by RANSAC on opaque splats and mapped to z=0; metric scale is a
manual input for uncalibrated captures. Navigation datasets can supply known axes,
floor origin and metric units instead; preserve these rather than re-fitting them.

    .venv_sim/bin/python evaluation/runners/gs_splat_to_usd.py room-7k.splat room.usdc --scale 1.0
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SH_C0 = 0.28209479177387814


def load_splat(path):
    """antimatter15 .splat: pos f32x3, linear scale f32x3, RGBA u8 (sigmoid opacity), quat u8 (w,x,y,z)."""
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, 32)
    pos = raw[:, :12].copy().view(np.float32)
    scale = raw[:, 12:24].copy().view(np.float32)
    rgba = raw[:, 24:28].astype(np.float32) / 255
    wxyz = (raw[:, 28:32].astype(np.float32) - 128) / 128
    quat = wxyz[:, [1, 2, 3, 0]]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    sh_dc = (rgba[:, :3] - .5) / SH_C0
    return pos, scale, quat, rgba[:, 3], sh_dc[:, None, :]


def load_ply(path):
    """Original 3DGS point_cloud.ply: log scales, logit opacity, rot (w,x,y,z), f_dc + f_rest (channel-major)."""
    with open(path, 'rb') as f:
        header = []
        while (line := f.readline().decode().strip()) != 'end_header':
            header.append(line.split())
        assert ['format', 'binary_little_endian', '1.0'] in header, 'expects binary little-endian 3DGS ply'
        count = next(int(h[2]) for h in header if h[:2] == ['element', 'vertex'])
        names = [h[2] for h in header if h[0] == 'property']
        assert all(h[1] == 'float' for h in header if h[0] == 'property'), 'expects float properties'
        v = np.fromfile(f, dtype=[(n, '<f4') for n in names], count=count)
    g = lambda *names: np.stack([np.asarray(v[n], np.float32) for n in names], axis=1)
    pos = g('x', 'y', 'z')
    scale = np.exp(g('scale_0', 'scale_1', 'scale_2'))
    quat = g('rot_1', 'rot_2', 'rot_3', 'rot_0')
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    opacity = 1 / (1 + np.exp(-np.asarray(v['opacity'], np.float32)))
    rest = sorted((n for n in v.dtype.names if n.startswith('f_rest_')), key=lambda n: int(n[7:]))
    dc = g('f_dc_0', 'f_dc_1', 'f_dc_2')[:, None, :]
    if rest:
        coeffs = g(*rest).reshape(len(pos), 3, -1).transpose(0, 2, 1)  # (N, K-1, rgb)
        dc = np.concatenate([dc, coeffs], axis=1)
    return pos, scale, quat, opacity, dc


def capture_up(cameras_json):
    """Mean camera up (-y in COLMAP) of a hand-held capture from the 3DGS cameras.json (camera-to-world rotations)."""
    up = np.mean([-np.asarray(c['rotation'])[:, 1] for c in json.loads(Path(cameras_json).read_text())], axis=0)
    return up / np.linalg.norm(up)


def floor_plane(pos, opacity, up=None, max_tilt_deg=15., iterations=4000, tolerance=.02, seed=0):
    """Largest plane among opaque splats, optionally within max_tilt of an up prior; refit by least squares."""
    points = pos[opacity > .6]
    # With an up prior the floor is among the lowest splats; sample hypotheses there.
    pool = points if up is None else points[points @ up < np.percentile(points @ up, 15)]
    rng = np.random.default_rng(seed)
    best = (0, None, None)
    for _ in range(iterations):
        a, b, c = pool[rng.choice(len(pool), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if up is not None and abs(normal @ up) < np.cos(np.radians(max_tilt_deg)):
            continue
        inliers = np.count_nonzero(np.abs((points - a) @ normal) < tolerance)
        if inliers > best[0]:
            best = (inliers, normal, a)
    count, normal, origin = best
    support = points[np.abs((points - origin) @ normal) < tolerance]
    origin = support.mean(axis=0)
    normal = np.linalg.svd(support - origin, full_matrices=False)[2][2]
    if (up is not None and normal @ up < 0) or (up is None and np.median((points - origin) @ normal) < 0):
        normal = -normal
    return normal, origin, count


def align(pos, normal, origin):
    """Rotation and offset taking the floor to z=0 with +z along the floor normal."""
    reference = np.array([1., 0., 0.]) if abs(normal[0]) < .99 else np.array([0., 1., 0.])
    x = reference - (reference @ normal) * normal
    x /= np.linalg.norm(x)
    rot = Rotation.from_matrix(np.stack([x, np.cross(normal, x), normal]))
    floor_center = np.median(pos[np.abs((pos - origin) @ normal) < .02], axis=0)
    return rot, floor_center


def write_usd(output, pos, scale, quat, opacity, sh, transform, metadata):
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    # USD dictionaries cannot contain Python None (e.g. an omitted crop/camera prior).
    stage.SetMetadata('customLayerData', {k: v for k, v in metadata.items() if v is not None})
    root = UsdGeom.Xform.Define(stage, '/GaussianScene')
    stage.SetDefaultPrim(root.GetPrim())
    prim = stage.DefinePrim('/GaussianScene/Splats', 'ParticleField3DGaussianSplat')
    # Splats stay in the capture frame; alignment lives on the transform so SH view dependence stays valid.
    UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*transform.T.reshape(-1).tolist()))
    prim.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(pos))
    prim.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(
        Vt.QuatfArray([Gf.Quatf(float(w), float(x), float(y), float(z)) for x, y, z, w in quat]))
    prim.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray.FromNumpy(scale))
    prim.CreateAttribute('opacities', Sdf.ValueTypeNames.FloatArray).Set(Vt.FloatArray.FromNumpy(opacity))
    prim.CreateAttribute('radiance:sphericalHarmonicsCoefficients', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(sh.reshape(-1, 3))))
    prim.CreateAttribute('radiance:sphericalHarmonicsDegree', Sdf.ValueTypeNames.Int, variability=Sdf.VariabilityUniform).Set(
        int(round(np.sqrt(sh.shape[1]))) - 1)
    prim.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray([Gf.Vec3f(*pos.min(0).tolist()), Gf.Vec3f(*pos.max(0).tolist())]))
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--scale', type=float, default=1., help='metres per reconstruction unit')
    parser.add_argument('--min-opacity', type=float, default=.02)
    parser.add_argument('--cameras', type=Path, help='3DGS cameras.json; its mean camera up constrains the floor fit')
    parser.add_argument('--up', type=float, nargs=3, help='known capture up vector, e.g. 0 1 0 for Habitat')
    parser.add_argument('--floor-origin', type=float, nargs=3,
                        help='known point on the floor in capture units; requires --up and skips RANSAC/recentering')
    parser.add_argument('--crop', type=float, nargs=6, metavar=('X0', 'Y0', 'Z0', 'X1', 'Y1', 'Z1'),
                        help='keep splats inside this aligned box (m); drops floaters outside the room')
    parser.add_argument('--max-splats', type=int, help='keep the most important splats (opacity x footprint)')
    parser.add_argument('--sh-degree', type=int, help='truncate spherical harmonics to this degree')
    args = parser.parse_args()
    if not np.isfinite(args.scale) or args.scale <= 0:
        parser.error('--scale must be finite and positive')
    if args.floor_origin is not None and args.up is None:
        parser.error('--floor-origin requires --up')
    if args.up is not None and (not np.isfinite(args.up).all() or np.linalg.norm(args.up) < 1e-9):
        parser.error('--up must be a finite nonzero vector')
    if args.floor_origin is not None and not np.isfinite(args.floor_origin).all():
        parser.error('--floor-origin must be finite')

    pos, scale, quat, opacity, sh = (load_ply if args.source.suffix == '.ply' else load_splat)(args.source)
    source_count = len(pos)
    keep = opacity >= args.min_opacity
    pos, scale, quat, opacity, sh = pos[keep], scale[keep], quat[keep], opacity[keep], sh[keep]
    up = np.asarray(args.up, dtype=float) if args.up is not None else (capture_up(args.cameras) if args.cameras else None)
    if up is not None:
        up /= np.linalg.norm(up)
    if args.floor_origin is None:
        normal, origin, inliers = floor_plane(pos, opacity, up)
        rot, center = align(pos, normal, origin)
    else:
        normal, center = up, np.asarray(args.floor_origin, dtype=float)
        # Preserve the supplied origin so navmesh/trajectory coordinates use the same transform.
        rot, _ = align(np.asarray([center]), normal, center)
        inliers = int(np.count_nonzero(np.abs((pos - center) @ normal) < .02))
    transform = np.eye(4)
    transform[:3, :3] = args.scale * rot.as_matrix()
    transform[:3, 3] = -args.scale * rot.apply(center)
    scene = (transform[:3, :3] @ pos.T).T + transform[:3, 3]
    keep = np.ones(len(pos), bool)
    if args.crop:
        keep &= np.all((scene >= args.crop[:3]) & (scene <= args.crop[3:]), axis=1)
    if args.max_splats and keep.sum() > args.max_splats:
        importance = opacity * np.sort(scale, axis=1)[:, 1:].prod(axis=1)  # opacity x largest cross-section
        keep &= importance >= np.sort(importance[keep])[-args.max_splats]
    if args.sh_degree is not None:
        sh = sh[:, :(args.sh_degree + 1) ** 2]
    pos, scale, quat, opacity, sh = pos[keep], scale[keep], quat[keep], opacity[keep], sh[keep]
    metadata = {'source': str(args.source.resolve()), 'metres_per_unit': args.scale, 'splats': int(len(pos)),
                'source_splats': int(source_count), 'crop_m': args.crop, 'sh_degree': int(round(np.sqrt(sh.shape[1]))) - 1,
                'floor_normal_capture': normal.tolist(), 'floor_inliers': int(inliers),
                'floor_alignment': 'known_origin' if args.floor_origin is not None else 'ransac',
                'camera_up_capture': None if up is None else up.tolist(),
                'capture_to_scene_rotation_xyzw': rot.as_quat().tolist(), 'capture_floor_center': center.tolist()}
    write_usd(args.output, pos.astype(np.float32), scale.astype(np.float32), quat.astype(np.float32),
              opacity.astype(np.float32), sh.astype(np.float32), transform, metadata)
    print(json.dumps(metadata, indent=1))
    scene = (transform[:3, :3] @ pos.T).T + transform[:3, 3]
    print('scene bounds (m), 1-99 pct', np.percentile(scene, 1, axis=0).round(2), np.percentile(scene, 99, axis=0).round(2))


if __name__ == '__main__':
    main()
