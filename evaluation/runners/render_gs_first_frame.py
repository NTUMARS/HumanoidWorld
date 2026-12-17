"""First-frame OVRTX render of a Gaussian-splat background with our mesh robot and assets.

Visual-only composition check (no physics): the splat USD from gs_splat_to_usd.py is referenced
as the background, the G1 visual USD and an existing asset are placed on the z=0 floor, and a
row of camera views is written as one PNG.

Splats are pre-lit. Native RTX can receive mesh shadows, but their appearance depends on the
trained field. This prototype also offers an experimental differential floor-shadow method:
A = splats + meshes, N = splats only, B = grey floor proxy + meshes, C = floor proxy only.
Mesh pixels (A != N) come from A; elsewhere the background is N scaled by the floor shadow ratio B/C.

    .venv_sim/bin/python evaluation/runners/render_gs_first_frame.py room.usdc out.png --robot -0.3 -1 --asset 0.15 -1
"""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

G1_USD = Path(__file__).resolve().parents[2] / 'whole_body_controller/gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.usd'
BIN_USD = Path(__file__).resolve().parents[2] / 'assets/articulated/junpeng/garbage_bin/visual/garbage_bin.usda'


def place_on_floor(stage, path, asset, xy, yaw=0.):
    """Reference an asset and put its bounding-box bottom centre on the floor at xy."""
    prim = stage.DefinePrim(path, 'Xform')
    child = stage.DefinePrim(path + '/Asset')
    child.GetReferences().AddReference(str(asset))  # keeps the asset's own xformOps
    box = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(child).ComputeAlignedRange()
    low, high = box.GetMin(), box.GetMax()
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp(opSuffix='place').Set(Gf.Vec3d(xy[0], xy[1], 0))
    xform.AddRotateZOp().Set(yaw)
    xform.AddTranslateOp(opSuffix='center').Set(Gf.Vec3d(-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))


def add_floor_proxy(stage, size=20.):
    mesh = UsdGeom.Mesh.Define(stage, '/World/FloorProxy')
    h = size / 2
    mesh.CreatePointsAttr([(-h, -h, .001), (h, -h, .001), (h, h, .001), (-h, h, .001)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, '/World/FloorProxyMaterial')
    shader = UsdShade.Shader.Define(stage, '/World/FloorProxyMaterial/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.5))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def add_camera(stage, path, eye, target, focal, up=(0, 0, 1), vertical_aperture=24.):
    camera = UsdGeom.Camera.Define(stage, path)
    camera.AddTransformOp().Set(Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse())
    camera.CreateFocalLengthAttr(focal)
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(vertical_aperture)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 1000))
    return camera


def add_product(stage, path, camera, resolution, spp, mode='PathTracing', tonemap=None, var_name='LdrColor'):
    product = stage.DefinePrim(path, 'RenderProduct')
    product.CreateAttribute('resolution', Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(*resolution))
    product.CreateRelationship('camera').SetTargets([camera.GetPath()])
    var = stage.DefinePrim(f'{path}/{var_name}', 'RenderVar')  # 'HdrColor' gives linear radiance before tonemapping
    var.CreateAttribute('sourceName', Sdf.ValueTypeNames.String).Set(var_name)
    product.CreateRelationship('orderedVars').SetTargets([var.GetPath()])
    product.CreateAttribute('omni:rtx:rendermode', Sdf.ValueTypeNames.Token).Set(mode)
    product.CreateAttribute('omni:rtx:pt:samplesPerPixel', Sdf.ValueTypeNames.UInt).Set(spp)
    if tonemap:  # e.g. 'reinhard', as authored in AgiBot/NuRec scene render settings (tonemap op 2)
        product.CreateAttribute('omni:rtx:post:tonemap:operator', Sdf.ValueTypeNames.Token).Set(tonemap)
    if mode in ('RealTimePathTracing', 'Real-Time Path-Tracing'):
        # Project splat profile (valid mode token, RTPT samples per step, no frame generation); spp above is PT only.
        from humanoid_newton.rendering.splat_render import apply_splat_render_profile
        apply_splat_render_profile(stage, [product.GetPath()])
    return product.GetPath()


def build_stage(stage_path, args, splats, meshes, proxy):
    if stage_path.exists():
        stage_path.unlink()
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.Xform.Define(stage, '/World')
    if splats:
        stage.DefinePrim('/World/Background').GetReferences().AddReference(
            os.path.relpath(args.splats.resolve(), stage_path.parent))
    if meshes and args.robot:
        place_on_floor(stage, '/World/G1', G1_USD, args.robot, args.robot_yaw)
    if meshes and args.asset:
        place_on_floor(stage, '/World/GarbageBin', BIN_USD, args.asset, args.asset_yaw)
    if proxy:
        add_floor_proxy(stage)
    dome = UsdLux.DomeLight.Define(stage, '/World/Dome')
    dome.CreateIntensityAttr(args.dome)
    if args.probe:
        dome.CreateTextureFileAttr(str(args.probe.resolve()))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    views = np.asarray(args.views).reshape(-1, 6)
    products = [add_product(stage, f'/Render/Product{i}', add_camera(stage, f'/Render/Camera{i}', v[:3], v[3:], args.focal),
                            args.resolution, args.frames, args.mode, args.tonemap) for i, v in enumerate(views)]
    stage.GetRootLayer().Save()
    return products


CUBE = {'px': ((1, 0, 0), (0, 0, 1)), 'nx': ((-1, 0, 0), (0, 0, 1)), 'py': ((0, 1, 0), (0, 0, 1)),
        'ny': ((0, -1, 0), (0, 0, 1)), 'pz': ((0, 0, 1), (0, -1, 0)), 'nz': ((0, 0, -1), (0, 1, 0))}


def make_probe(args, centre, output, face=256, height=512):
    """Light probe of the splat scene: six 90-degree faces resampled to a Z-up lat-long image."""
    stage_path = output.with_suffix('.usda')
    if stage_path.exists():
        stage_path.unlink()
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.DefinePrim('/World/Background').GetReferences().AddReference(os.path.relpath(args.splats.resolve(), stage_path.parent))
    centre = np.asarray(centre, float)
    products = [add_product(stage, f'/Probe/{n}', add_camera(stage, f'/Probe/Camera_{n}', centre, centre + np.asarray(d), 18., up, 36.),
                            (face, face), args.frames) for n, (d, up) in CUBE.items()]
    stage.GetRootLayer().Save()
    faces = dict(zip(CUBE, render(stage_path, products, args.frames, output.with_suffix('.log'))))
    lon = (np.arange(2 * height) + .5) / (2 * height) * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + .5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)
    dirs = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    probe = np.zeros(dirs.shape, np.float32)
    best = np.full(lat.shape, -np.inf)
    for name, (d, up) in CUBE.items():
        d, up = np.asarray(d, float), np.asarray(up, float)
        right = np.cross(d, up)
        depth = dirs @ d
        use = (depth > 0) & (depth > best)
        u = (dirs @ right) / np.maximum(depth, 1e-6)
        v = (dirs @ up) / np.maximum(depth, 1e-6)
        col = np.clip(((u + 1) / 2 * face).astype(int), 0, face - 1)
        row = np.clip(((1 - v) / 2 * face).astype(int), 0, face - 1)
        probe[use] = faces[name][row[use], col[use]]
        best = np.where(use, depth, best)
    # The capture rarely sees the ceiling: fill unobserved (black) upper directions with the wall colour.
    luminance = probe.mean(axis=2)
    upper = lat > np.radians(15)
    seen = upper & (luminance > 40)
    probe[upper & ~seen] = np.median(probe[seen], axis=0) if seen.any() else probe[upper & ~seen]
    Image.fromarray(np.clip(probe, 0, 255).astype(np.uint8)).save(output)
    return output


def render(stage_path, products, frames, log_path, var_name='LdrColor', average=False):
    from humanoid_newton.rendering.render_vars import render_var
    import ovrtx
    import ovstage
    renderer = ovrtx.Renderer(ovrtx.RendererConfig(log_file_path=str(log_path)))
    native = ovstage.Stage('humanoid.gs_first_frame')
    images = {}
    try:
        renderer.attach_ovstage(native)
        ovstage.population.open_usd(native, str(stage_path), ordinal=1, time_code=0.)
        native.advance_write_floor(1, ovstage.Scope.ALL).wait()
        import time
        times = []
        for index in range(frames):
            start = time.perf_counter()
            ordinal = index + 2
            ovstage.population.update_from_usd_time(native, ordinal, 0.)
            native.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
            results = renderer.step(set(products), .1, ordinal=ordinal)
            for name, result in results.items():
                for frame in result.frames:
                    mapped = render_var(frame, var_name).map(device=ovrtx.Device.CPU)
                    view = np.from_dlpack(mapped)
                    image = view.copy()[..., :3].astype(np.float32)
                    if average:  # HdrColor is per-step and not denoised: average the steps ourselves
                        image = (images.get(str(name), 0) * index + image) / (index + 1)
                    images[str(name)] = image
                    del view
                    mapped.unmap()
                    del mapped
            del results
            times.append(time.perf_counter() - start)
        if frames > 2:
            print(f'{stage_path.name}: {len(products)} view(s), median step {1e3 * np.median(times[2:]):.1f} ms', flush=True)
    finally:
        renderer.detach_ovstage()
        native.destroy()
        renderer.destroy()
    return [images[str(p)] for p in products]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('splats', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--robot', type=float, nargs=2, help='G1 floor position (m)')
    parser.add_argument('--robot-yaw', type=float, default=0.)
    parser.add_argument('--asset', type=float, nargs=2, help='garbage bin floor position (m)')
    parser.add_argument('--asset-yaw', type=float, default=0.)
    parser.add_argument('--views', type=float, nargs='+', default=[2.5, 0, 1.2, 0, 0, .6],
                        help='camera eye/target sextuples: ex ey ez tx ty tz ...')
    parser.add_argument('--focal', type=float, default=18.)
    parser.add_argument('--resolution', type=int, nargs=2, default=[960, 640])
    parser.add_argument('--frames', type=int, default=32)
    parser.add_argument('--dome', type=float, default=1000., help='dome light for mesh objects and floor shadows')
    parser.add_argument('--no-shadows', action='store_true')
    # Defaults follow the AgiBot/NuRec scene render settings: offline PathTracing samples splats
    # stochastically and leaves dark blotches/white speckle on flat surfaces at practical sample counts.
    parser.add_argument('--mode', default='RealTimePathTracing', choices=('PathTracing', 'RealTimePathTracing', 'Real-Time Path-Tracing', 'Minimal'))
    parser.add_argument('--tonemap', default='reinhard', choices=('reinhard', 'modifiedReinhard', 'acesApproximation', 'iray', 'hableUc2', 'none'))
    parser.add_argument('--probe', type=Path, help='lat-long dome texture; with --probe-at it is rendered from the splats')
    parser.add_argument('--probe-at', type=float, nargs=3, help='light probe centre (m)')
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.probe_at:
        args.probe = make_probe(args, args.probe_at, args.probe or args.output.with_name(args.output.stem + '_probe.png'))
    stem = args.output.with_suffix('')
    passes = {'A': (True, True, False)} if args.no_shadows else {
        'A': (True, True, False), 'N': (True, False, False), 'B': (False, True, True), 'C': (False, False, True)}
    images = {}
    for name, flags in passes.items():
        stage_path = Path(f'{stem}.{name}.usda')
        products = build_stage(stage_path, args, *flags)
        images[name] = render(stage_path, products, args.frames, Path(f'{stem}.{name}.log'))
    final = []
    for i, a in enumerate(images['A']):
        if args.no_shadows:
            final.append(a)
            continue
        n, b, c = images['N'][i], images['B'][i], images['C'][i]
        mesh = np.abs(a - n).max(axis=2, keepdims=True) > 6
        shadow = np.clip((b.mean(axis=2, keepdims=True) + 1) / (c.mean(axis=2, keepdims=True) + 1), 0, 1)
        final.append(np.where(mesh, a, n * shadow))
    Image.fromarray(np.clip(np.concatenate(final, axis=1), 0, 255).astype(np.uint8)).save(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
