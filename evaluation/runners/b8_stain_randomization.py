"""Seeded irregular B8 smears and canonical scene previews; no physics steps.

Preparation freezes ordinary effects configs usable by b8_wipe_replay.py's
--effects-config option. It does not select a robot trajectory or erase stains.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Usd, UsdGeom

from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block
from humanoid_newton.rendering.episode_render import to_uint8
from humanoid_newton.rendering.splat_render import frame_sequence, render_frames
from humanoid_newton.runtime.project_catalog import REPO_ROOT
from b8_randomization_regions import digest, prepare as prepare_scene
from b8_wipe_replay import add_stain_display
from virtual_table_wipe import SurfaceStain


def sample_stain(base, profile, seed):
    """Resolve one connected, irregular smear without mutating inputs or global RNG."""
    if profile['pattern_type'] != 'irregular_smear':
        raise ValueError('Only irregular_smear is supported')
    cfg = copy.deepcopy(base)
    rng = np.random.default_rng(seed)
    offsets = np.asarray(profile['center_offsets_table_xy_m'])
    offset = rng.uniform(offsets[:, 0], offsets[:, 1])
    width, height = [rng.uniform(*profile[k]) for k in ('width_m', 'height_m')]
    yaw = float(rng.uniform(*profile['yaw_deg']))
    count = int(rng.integers(profile['blob_count'][0], profile['blob_count'][1]+1))
    theta = np.radians(yaw)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    centers = np.c_[np.linspace(-.32, .32, count)*width,
                    rng.uniform(-.08, .08, count)*height] @ rotation.T
    radii = np.c_[rng.uniform(.25, .32, count)*width, rng.uniform(.40, .48, count)*height]
    angles = np.full(count, yaw)
    # Conservative outer envelope includes the existing wavy edge (<= 1.1322 radii).
    extents = 1.14*np.sqrt((radii[:, :1]*rotation[:, 0])**2+(radii[:, 1:]*rotation[:, 1])**2)
    lower, upper = (centers-extents).min(0), (centers+extents).max(0)
    middle = (lower+upper)/2
    scale = min(width/(upper[0]-lower[0]), height/(upper[1]-lower[1]))
    centers = (centers-middle)*scale
    radii *= scale
    cfg['patch_center_in_table_m'] = (np.asarray(base['patch_center_in_table_m'])+offset).tolist()
    cfg['stain_blobs'] = np.c_[centers, radii].tolist()
    cfg['stain_blob_yaw_deg'] = angles.tolist()
    cfg['stain_edge_phase_rad'] = rng.uniform(-np.pi, np.pi, count).tolist()
    cfg['stain_randomization'] = dict(seed=int(seed), pattern_type=profile['pattern_type'],
        center_offset_table_xy_m=offset.tolist(), yaw_deg=yaw,
        conservative_size_xy_m=((upper-lower)*scale).tolist(), blob_count=count)
    if np.any((upper-lower)*scale >= np.asarray(cfg['table_size_m'])):
        raise ValueError('Stain would be clipped by the mask canvas')
    return cfg


def prepare(profile_path, output):
    profile = json.loads(profile_path.read_text())
    base_path = REPO_ROOT/profile['base_effects']
    base = json.loads(base_path.read_text())
    scene_path = REPO_ROOT/profile['scene_profile']
    scene_profile = json.loads(scene_path.read_text())
    frame_path = REPO_ROOT/scene_profile['source_run']/'tracking_manifest.json'
    frame = json.loads(frame_path.read_text())['visual_effects']
    top, rotation = np.array(frame['table_center_world_m']), np.array(frame['table_rotation_world'])
    output.mkdir(parents=True, exist_ok=False)
    prepare_scene(scene_path, output/'scene')
    report = dict(physics_steps=0, robot_or_object_sampling_enabled=False,
                  adaptive_wipe_trajectory=False, variants=[], source_sha256={})
    sources = [profile_path, base_path, scene_path, frame_path, Path(__file__),
               Path(__file__).with_name('b8_wipe_replay.py'), Path(__file__).with_name('virtual_table_wipe.py')]
    for seed in profile['preview_seeds']:
        cfg = sample_stain(base, profile, seed)
        surface = SurfaceStain(cfg)
        yy, xx = np.nonzero(surface.initial > 0)
        xy = np.c_[surface.x[yy, xx], surface.y[yy, xx]]+cfg['patch_center_in_table_m']
        margin = float(np.min(np.array(frame['table_half_extents_m'])[:2]-np.max(abs(xy), axis=0)))
        if margin <= 0:
            raise ValueError('Stain extends outside the table')
        cfg_path = output/f'effects_seed_{seed}.json'
        cfg_path.write_text(json.dumps(cfg, indent=2)+'\n')
        stage_path = output/f'seed_{seed}.usda'
        stage = Usd.Stage.CreateNew(str(stage_path))
        stage.GetRootLayer().subLayerPaths = [str((output/'scene/regions_top.usda').resolve())]
        # The annotation namespace was an untyped grouping prim. Make it imageable
        # before hiding it, otherwise inherited visibility ignores the parent.
        regions = UsdGeom.Xform.Define(stage, '/World/RandomizationRegions')
        regions.MakeInvisible()
        assert all(UsdGeom.Imageable(p).ComputeVisibility(16) == 'invisible'
                   for p in Usd.PrimRange(regions.GetPrim()) if p.IsA(UsdGeom.Gprim))
        stride = cfg['mask_display_stride']
        y, x = np.mgrid[stride//2:surface.initial.shape[0]:stride, stride//2:surface.initial.shape[1]:stride]
        active = surface.initial[y, x] > 0
        y, x = y[active], x[active]
        add_stain_display(stage, cfg, surface, top, rotation, y, x, stride,
                          [surface.initial[y, x]], frame_sequence(1))
        # A world overview camera, not a robot-mounted camera or a model change.
        camera = UsdGeom.Camera(stage.GetPrimAtPath('/Render/Cameras/top'))
        focus = top+np.r_[base['patch_center_in_table_m'], 0.]@rotation.T
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(focus+[0, 0, 1.3])),
                                       Gf.Vec3d(*focus), Gf.Vec3d(0, 1, 0)).GetInverse()
        camera.ClearXformOpOrder(); camera.AddTransformOp().Set(matrix)
        camera.CreateHorizontalApertureAttr(.60*10)
        camera.CreateVerticalApertureAttr(.45*10)
        stage.GetRootLayer().Save()
        report['variants'].append(dict(seed=seed, stage=stage_path.name, effects=cfg_path.name,
            sampled=cfg['stain_randomization'], visible_table_edge_margin_m=margin))
        sources += [cfg_path, stage_path]
    scene_receipt = json.loads((output/'scene/regions.json').read_text())
    report['source_sha256'] = {**scene_receipt['source_sha256'], **scene_receipt['stage_sha256'],
                               **{str(p.resolve()): digest(p) for p in sources}}
    (output/'profile.json').write_text(json.dumps(profile, indent=2)+'\n')
    (output/'receipt.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['variants'], indent=2))


def render(output):
    if real_robot_block('b8-random-stain-preview'):
        return EXIT_REAL_ROBOT
    receipt = json.loads((output/'receipt.json').read_text())
    for path, sha in receipt['source_sha256'].items():
        if digest(path) != sha:
            raise ValueError(f'Prepared source changed: {path}')
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font = ImageFont.truetype(font_path, 25)
    sheet = Image.new('RGB', (1600, 1370), (244, 247, 250))
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 12), 'B8 stain randomization: irregular blotches', font=font, fill=(20, 38, 55))
    draw.text((20, 52), 'Centre relative to current region: lateral ±4 cm, fore/aft ±2 cm; shape, area and orientation vary independently', font=font, fill=(38, 54, 69))
    for i, variant in enumerate(receipt['variants']):
        for frames in render_frames(output/variant['stage'], ['/Render/top'], 1,
                                    output/f'seed_{variant["seed"]}_render.log'):
            rgb = to_uint8(frames[0])
            picture = Image.fromarray(rgb)
            picture.save(output/f'seed_{variant["seed"]}.png')
        x, y = (i%2)*800, 100+(i//2)*620
        sheet.paste(picture.resize((800, 600)), (x, y))
        draw.rectangle((x, y, x+800, y+55), fill=(244, 247, 250))
        offset = np.array(variant['sampled']['center_offset_table_xy_m'])*100
        label = f'Seed {variant["seed"]}  |  centre offset ({offset[0]:+.1f}, {offset[1]:+.1f}) cm'
        draw.text((x+15, y+10), label, font=font, fill=(20, 38, 55))
        print(f'Rendered seed {variant["seed"]}', flush=True)
    draw.text((20, 1340), 'Appearance randomization only; contact-driven wiping reused, no new robot trajectory run.', font=font, fill=(38, 54, 69))
    sheet.save(output/'stain_variants.png')
    checks = {p: digest(p) == sha for p, sha in receipt['source_sha256'].items()}
    assert all(checks.values())
    (output/'render_checks.json').write_text(json.dumps(dict(source_checks=checks,
        render_profile='shared RTPT16', warmup_frames_per_variant=16,
        renderer_steps_per_frame=1, physics_steps=0), indent=2)+'\n')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'render'])
    parser.add_argument('--profile', type=Path, default=Path('configs/examples/b8_stain_randomization.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.profile.resolve(), args.output.resolve())
        return 0
    return render(args.output.resolve())


if __name__ == '__main__':
    raise SystemExit(main())
