"""Build A29's marble countertop overlay layer from room_with_marble_countertops.usdc.

room_with_marble_countertops.usdc is the default EAI background (visual_usd, the sofa_north50 field) referenced under
/GaussianScene plus two opinions: the kitchen counters' reflection splats hidden (Splats opacities) and two black
marble slabs (MarbleCountertops). This script moves those two opinions onto the stage path of the background,
/World/envs/env_0/gaussian_background, so A29 loads the same background as every other EAI task and adds the slabs
through display_conditions.overlay_layers (same environment asset, A29 only loads a marble countertop).

    python evaluation/a29_drawer/tools/build_marble_overlay.py   # from the repo root
"""
import pathlib
from pxr import Sdf, Usd  # noqa: F401  (importing Usd registers the usdc file format)

ROOT = pathlib.Path(__file__).resolve().parents[3]
BUNDLE = ROOT / 'assets/bundles/user/eai_room_fridge_001'
SRC, OUT = BUNDLE / 'room_with_marble_countertops.usdc', BUNDLE / 'a29_marble_countertops_overlay_v1.usdc'
STAGE_PATH = '/World/envs/env_0/gaussian_background'


def main():
    src = Sdf.Layer.FindOrOpen(str(SRC))
    root = src.GetPrimAtPath('/GaussianScene')
    assert root and {c.name for c in root.nameChildren} == {'Splats', 'MarbleCountertops'}, 'unexpected source layout'
    assert not root.attributes and not root.relationships, 'the source root carries its own opinions'
    out = Sdf.Layer.CreateNew(str(OUT))
    parent = Sdf.Path(STAGE_PATH)
    for path in [Sdf.Path(p) for p in parent.GetPrefixes()]:
        Sdf.CreatePrimInLayer(out, path).specifier = Sdf.SpecifierOver
    for child in ('Splats', 'MarbleCountertops'):
        dst = parent.AppendChild(child)
        assert Sdf.CopySpec(src, root.path.AppendChild(child), out, dst), child
    # material bindings and other targets inside the slabs now point under the stage path
    for prim in [out.GetPrimAtPath(parent.AppendChild('MarbleCountertops'))]:
        stack = [prim]
        while stack:
            spec = stack.pop(); stack.extend(spec.nameChildren)
            for rel in spec.relationships:
                for t in rel.targetPathList.GetAddedOrExplicitItems():
                    assert str(t).startswith(STAGE_PATH), f'unmapped target {t} on {rel.path}'
    out.Save()
    print('wrote', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
