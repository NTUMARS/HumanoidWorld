"""Display adapter of the registered 75 cm desk for task b4's robot views (configs/tasks/b4.yaml adapter_usd).

The registered desk's wood was fitted to the scanned twin desk under the scene's lights (build_usd.py). Through b4's
camera look (assets/robots/g1/camera_look/auto_exposure.json tasks.b4) its top reads RGB (112, 87, 74) in the chest
view where the 29 real pillow demos show (163, 144, 125) (real episode 12, first chest frame; the wall beside it reads
the same in both, 145 and 153). K_LINEAR are the linear albedo factors that bring the rendered top to the real colour
under that look (solved on the raw render of the same frame, 2026-11-12). The adapter references the registered desk
(geometry, colliders and mass unchanged) and replaces the veneer texture and the edge colour only.

    PXR_WORK_THREAD_LIMIT=1 .venv_sim/bin/python assets/objects/project/eai_b3_desk_75cm_001/build_b4_view.py
"""
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd

import build_usd as B

K_LINEAR = tuple(round(.93*k*g*h, 3) for k, g, h in zip((1.927, 2.013, 3.481), (1.05, 1.31, 1.25),
                                                        (1., .692, .756)))  # three rounds: (1.444, 1.526, 2.167) rendered (142, 121, 102), (1.653, 1.690, 2.898) (152, 133, 115)
# x 0.93 (2026-11-13): b4's lights 1.8 times brighter (configs/tasks/b4.yaml lighting v3) put the desk top at 1.08 of the
# bedspread's white squares for the real 1.03 (raw renders, evaluation/runners/task_data/b4/20261111_real_vs_sim/proxy_test/lightk)
# green x 0.84 (2026-11-13): under b4's region-anchored look the chest view read the desk top (148, 146, 123) for the
# real (146, 135, 123) (evaluation/runners/task_data/b4/tools/fit_region_look.py); 0.84 = (135/146)^2.2 in linear light. Once the
# look kept yellows (hue_scale, for the cushion's cream) it read (150, 146, 92): red x 0.94; then (161, 131, 107) under the hue-table look (the desk's hue is the cushion's cream, kept in full): per
# channel factors that moved it the wrong way: the glossy veneer mirrored the lights (VENEER below). Matte, the factors
# were searched on the raw frame under the look (desk pixels scaled in linear light): (1.05, 1.008, 1.25), reading
# (146, 130, 122) for the real (146, 135, 123); rendered (140, 118, 116), green x 1.3 more
# green x 0.692, blue x 0.756 (2026-11-14): the chest look's per-channel knots took the top's red, so it read yellow
# (147, 145, 136), hue 54 deg, saturation 0.07, against the real (166, 145, 126), 30 deg, 0.24 (owner: fix the desk;
# top's interior: real x 480-580 y 248-282, sim y 240-270 of the 640x480 chest start). More red does not render: the
# renderer holds the albedo at 1 (the red already is for most texels): a texture reader scale of 1.17 raised the
# rendered red 4 %, 1.49 no more (evaluation/runners/task_data/b4/20261111_real_vs_sim/look_fit_v3/ep12_raw15, ep12_raw16). So green and
# blue go down to the real hue and saturation (rendered green 0.8 and blue 0.8 in linear light, the albedo factors from
# the measured response, exponent 0.62 / 0.73), and the chest look lifts the desk's luminance back (auto_exposure.json
# tasks.b4 chest chroma.hue_luma, its second table: chroma above 12, the cushion at 10 is not lifted).
# The veneer's planks differ in tone; at the chest camera's distance the real top reads nearly even (luminance std
# 2.3 over the top's interior, chroma std 1.1) and the coloured texture showed pink and yellow-green plank stripes
# (std 5.0 / 2.4): CONTRAST draws every texel towards the texture's mean colour in linear light.
CONTRAST = .45
TEXTURE = 'textures/desk_wood_b4_view.png'
ADAPTER = 'eai_b3_desk_75cm_b4_view.usda'
# The veneer is matte in the registered desk itself (build_usd.py VENEER, 2026-11-13): its glossy BSDF had mirrored
# b4's brighter lights at the chest camera's grazing view. This adapter keeps only what depends on b4's lights: the
# texture and edge factors K_LINEAR (a mesh under the task's lights against the room's baked splats)


def main():
    # from the registered matched texture (the package texture times build_usd's gain and contrast), times K_LINEAR
    matched = B.lin(np.asarray(Image.open(B.ASSET_DIR/'textures/desk_wood_scan_matched.png').convert('RGB')).astype(float))
    linear = matched*np.asarray(K_LINEAR)
    mean = linear.reshape(-1, 3).mean(0)
    out = B.srgb(mean + CONTRAST*(linear - mean))
    Image.fromarray(out.round().astype(np.uint8)).save(B.ASSET_DIR/TEXTURE)
    source = Usd.Stage.Open(str(B.ASSET_DIR/'eai_b3_desk_75cm_001.usda'))
    stage = Usd.Stage.CreateNew(str(B.ASSET_DIR/ADAPTER))
    stage.SetMetadata('metersPerUnit', 1.)
    stage.SetMetadata('upAxis', 'Z')
    desk = stage.OverridePrim('/Desk')
    desk.GetReferences().AddReference('./eai_b3_desk_75cm_001.usda')
    stage.SetDefaultPrim(desk)
    edge = tuple(float(v) for v in np.asarray(B.EDGE_DIFFUSE)*np.asarray(K_LINEAR))
    changed = []
    for prim in source.Traverse():
        file_attr, diffuse = prim.GetAttribute('inputs:file'), prim.GetAttribute('inputs:diffuseColor')
        if file_attr and file_attr.Get() and 'desk_wood_scan_matched' in str(file_attr.Get().path):
            stage.OverridePrim(prim.GetPath()).CreateAttribute('inputs:file', Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath('./' + TEXTURE))
            changed.append(str(prim.GetPath()))
        elif diffuse and diffuse.Get() is not None and np.allclose(diffuse.Get(), B.EDGE_DIFFUSE, atol=1e-4):
            stage.OverridePrim(prim.GetPath()).CreateAttribute('inputs:diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*edge))
            changed.append(str(prim.GetPath()))
    stage.GetRootLayer().Save()
    print('texture mean sRGB', out.reshape(-1, 3).mean(0).round(1), '| edge', np.round(edge, 3), '| overrides', len(changed))
    for path in changed:
        print(' ', path)


if __name__ == '__main__':
    main()
