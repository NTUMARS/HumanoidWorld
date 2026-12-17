"""Build A3/A7's carpet overlay layer from the carpet_v1 background (visual_carpet_v1_usd).

The carpet_v1 file is the shared EAI background (visual_usd, the sofa_north50 field) with one change: the floor's
Gaussian splats (86,356 of 1,793,330) darkened to a carpet grey, as the A3/A7 training data were rendered (b4/b10).
Every other attribute is identical (checked below). This script writes only that change as an over of
the splats' colour on the stage path of the background, /World/envs/env_0/gaussian_background, so A3/A7 load the
same background as every other EAI task plus this layer (training_render.render_metadata).

    python -m evaluation.task_suites.build_carpet_overlay   # from the repo root
"""
import pathlib

import numpy as np
from pxr import Sdf, Usd

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'assets/bundles/user/eai_room_fridge_001'
BASE = BUNDLE / 'room_without_fridge_cabinets_glass_doors_lower_or_side_doors_sofa_north50.usdc'
CARPET = BUNDLE / 'room_without_fridge_cabinets_glass_doors_lower_or_side_doors_sofa_north50_carpet_v1.usdc'
OUT = BUNDLE / 'a3a7_carpet_floor_overlay_v1.usdc'
STAGE_PATH = '/World/envs/env_0/gaussian_background'
SPLATS, COLOUR = 'Splats', 'radiance:sphericalHarmonicsCoefficients'


def _differences(base, carpet):
    """Every attribute that differs between the two backgrounds (prim path, name)."""
    a, b = Usd.Stage.Open(str(base)), Usd.Stage.Open(str(carpet))
    pa = {str(p.GetPath()) for p in a.Traverse()}
    assert pa == {str(p.GetPath()) for p in b.Traverse()}, 'the two backgrounds have different prims'
    out = []
    for path in sorted(pa):
        x, y = a.GetPrimAtPath(path), b.GetPrimAtPath(path)
        names = {t.GetName() for t in x.GetAttributes()} | {t.GetName() for t in y.GetAttributes()}
        for name in sorted(names):
            u, v = x.GetAttribute(name), y.GetAttribute(name)
            u, v = (u.Get() if u else None), (v.Get() if v else None)
            if u is None or v is None:
                if (u is None) != (v is None):
                    out.append((path, name))
                continue
            try:
                same = np.array_equal(np.asarray(u), np.asarray(v))
            except Exception:
                same = u == v
            if not same:
                out.append((path, name))
    return out, b


def main():
    diffs, carpet = _differences(BASE, CARPET)
    default = carpet.GetDefaultPrim().GetPath()
    assert diffs == [(str(default.AppendChild(SPLATS)), COLOUR)], f'unexpected differences: {diffs}'
    value = carpet.GetPrimAtPath(default.AppendChild(SPLATS)).GetAttribute(COLOUR)
    out = Sdf.Layer.CreateNew(str(OUT))
    parent = Sdf.Path(STAGE_PATH)
    for path in [Sdf.Path(p) for p in parent.GetPrefixes()] + [parent.AppendChild(SPLATS)]:
        Sdf.CreatePrimInLayer(out, path).specifier = Sdf.SpecifierOver
    spec = Sdf.AttributeSpec(out.GetPrimAtPath(parent.AppendChild(SPLATS)), COLOUR, value.GetTypeName())
    spec.default = value.Get()
    out.Save()
    print('wrote', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
