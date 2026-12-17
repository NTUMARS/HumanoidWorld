"""Build A26's room picture on 008fixed (every 008 use takes task-scenes 008fixed.usd).

A26's published background (assets/bundles/user/a26_room008/background.usda, from the A26 runtime archive) references
the raw task-scenes 008 capture and hides the splats of the original wall switch: its opacity overrides on two of the
capture's chunks set 931 splats to zero (the switch is rendered by its own fixture). 008fixed.usd holds every one of
those 931 splats at the identical position (same frame, same units), so this tool writes the same edit onto 008fixed:

    background_008fixed.usdc  /Room -> 008fixed.usd</World>, the background's own room transform, and the 008fixed
                              splats at the positions of the hidden raw splats set to the background's opacity (0)
    background_008fixed.json  the counts, the matching distances and the SHA-256 of every input and of the output

Run from the repository root after `python -m evaluation.collection_install --task A26` (the background and its raw
source link) with 008fixed.usd installed (the 008 rooms' asset group):

    .venv_sim/bin/python -m evaluation.a26.build_room008fixed
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / 'assets/bundles/user/a26_room008'
BACKGROUND = BUNDLE / 'background.usda'
RAW = BUNDLE / 'source/assets/gaussian/default.usda'
FIXED = REPO / 'assets/bundles/user/office_break_bar_001/008_fixed/008fixed.usd'
LOCK = REPO / 'evaluation/assets/kosmo_assets.lock.json'  # pins the 008fixed.usd every 008 room uses
OUT = BUNDLE / 'background_008fixed.usdc'
FIXED_PRIM = '/World/Gaussians/gaussians'
EXACT_M = 1e-5


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def hidden_raw_splats():
    """(positions, new opacities) of the raw splats background.usda changes, per chunk."""
    from pxr import Sdf, Usd
    layer = Sdf.Layer.FindOrOpen(str(BACKGROUND))
    room = layer.GetPrimAtPath('/Room')
    raw = Usd.Stage.Open(str(RAW))
    positions, values, report = [], [], {}
    for chunk in layer.GetPrimAtPath('/Room/Gaussians').nameChildren:
        spec = layer.GetAttributeAtPath(f'/Room/Gaussians/{chunk.name}.opacities')
        if spec is None:
            continue
        new = np.asarray(spec.default, np.float32)
        prim = raw.GetPrimAtPath(f'/World/Gaussians/{chunk.name}')
        old = np.asarray(prim.GetAttribute('opacities').Get(), np.float32)
        if new.shape != old.shape:
            raise ValueError(f'{chunk.name}: the override has {len(new)} opacities, the capture {len(old)}')
        changed = np.flatnonzero(np.abs(new - old) > 1e-6)
        positions.append(np.asarray(prim.GetAttribute('positions').Get(), np.float64)[changed])
        values.append(new[changed])
        report[chunk.name] = dict(splats=int(len(old)), changed=int(len(changed)), to_zero=int((new[changed] < 1e-6).sum()))
    return np.concatenate(positions), np.concatenate(values), report, room


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from pxr import Sdf, Usd, Vt
    from scipy.spatial import cKDTree
    pinned = json.loads(LOCK.read_text())['files'][str(FIXED.relative_to(REPO))]['sha256']
    if sha256(FIXED) != pinned:
        raise SystemExit(f'{FIXED} is not the 008fixed.usd of the 008 rooms (SHA-256 {pinned})')
    positions, values, chunks, _ = hidden_raw_splats()
    fixed_stage = Usd.Stage.Open(str(FIXED))  # keep the stage alive while its prim is read
    fixed = fixed_stage.GetPrimAtPath(FIXED_PRIM)
    fixed_positions = np.asarray(fixed.GetAttribute('positions').Get(), np.float64)
    opacities = np.array(fixed.GetAttribute('opacities').Get(), np.float32)  # a writable copy
    distance, index = cKDTree(fixed_positions).query(positions)
    if distance.max() > EXACT_M or len(set(index.tolist())) != len(index):
        raise SystemExit(f'the hidden splats do not map one to one onto 008fixed (max distance {distance.max():.2e} m)')
    opacities[index] = values

    OUT.unlink(missing_ok=True)
    out = Sdf.Layer.CreateNew(str(OUT))
    src = Sdf.Layer.FindOrOpen(str(BACKGROUND))
    room = src.GetPrimAtPath('/Room')  # from the layer held here (a spec outlives no layer)
    for key in ('defaultPrim', 'metersPerUnit', 'upAxis'):
        out.pseudoRoot.SetInfo(key, src.pseudoRoot.GetInfo(key))
    stage = Usd.Stage.Open(out)
    prim = stage.DefinePrim('/Room', 'Xform')
    prim.GetReferences().AddReference(str(Path('../office_break_bar_001/008_fixed/008fixed.usd')), '/World')
    for name in ('xformOp:transform', 'xformOpOrder'):
        spec = room.properties[name]
        attr = prim.CreateAttribute(name, spec.typeName, False, spec.variability)
        attr.Set(spec.default)
    stage.OverridePrim('/Room/Gaussians/gaussians').CreateAttribute(
        'opacities', Sdf.ValueTypeNames.FloatArray).Set(Vt.FloatArray.FromNumpy(opacities))
    out.Save()
    report = dict(output=str(OUT.relative_to(REPO)), output_sha256=sha256(OUT), fixed=str(FIXED.relative_to(REPO)),
                  fixed_sha256=sha256(FIXED), background=str(BACKGROUND.relative_to(REPO)),
                  background_sha256=sha256(BACKGROUND), raw_chunks=chunks, splats_set=int(len(index)),
                  max_match_distance_m=float(distance.max()), fixed_splats=int(len(opacities)))
    (BUNDLE / 'background_008fixed.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
