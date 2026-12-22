"""kosmo_build_a8.py: build the a8 E (cross scene) backgrounds from the Kosmo captures the asset library installs
(assets/external/kosmo, scripts/g1.sh --download).

    .venv_sim/bin/python evaluation/runners/task_data/a8/tools/generalization/kosmo_build_a8.py            # all placed scenes
    .venv_sim/bin/python evaluation/runners/task_data/a8/tools/generalization/kosmo_build_a8.py --scenes 16_040_sofa_showroom

For each environment with a placement in placements_kosmo_a8.json (next to this file; chosen by eye from the candidate
images of kosmo_candidates_a8.py): read environments/<ENV>/scene.usdc and gaussian.usdz (Kosmo revision
REVISION) from --kosmo-dir, crop the Gaussian capture round the a8 table (CROP_XY_M about the placement's anchor, CROP_Z above
the floor, opacity MIN_OPACITY or more, at most MAX_SPLATS: the most opaque; all per-splat attributes kept) and write

    <OUT>/<ENV>/scene.usdc      /World/Background (the capture's Z-up transform) /Gaussians/chunk_NNNN

OUT defaults to <repo>/cache/kosmo_a8 (git-ignored), the default of a8_generalization.KOSMO_DIR (A8_KOSMO_DIR
overrides both). The crop's splat count is checked against the placement's ``crop`` record, so a build that keeps
another number of splats than the evaluated scenes fails. ``--record`` writes the count into placements_kosmo_a8.json
instead of checking it (maintainers, after changing a placement).

Needs usd-core (pxr) and numpy (the simulator environment has them); CPU only.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[6]
REVISION = 'dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6'  # of the Kosmo captures
PLACEMENTS = Path(__file__).with_name('placements_kosmo_a8.json')
CROP_XY_M, CROP_Z = 7.0, (-0.3, 3.5)
MAX_SPLATS = 3_000_000  # the live renderer shares a 24 GB GPU with the simulator and the policy
MIN_OPACITY = 0.02
CHUNK = 200_000


def load(env):
    """The capture's chunks, its Z-up transform (row vectors: world = [p, 1] @ M) and the floor (FloorCollider top)."""
    from pxr import Usd, UsdGeom
    scene = Usd.Stage.Open(str(env/'scene.usdc'), load=Usd.Stage.LoadNone)
    cache = UsdGeom.XformCache()
    to_z_up = np.array(cache.GetLocalToWorldTransform(scene.GetPrimAtPath('/World/Background')))
    floor = scene.GetPrimAtPath('/World/FloorCollider')
    h = (floor.GetAttribute('size').Get() or 2.0)/2
    corners = np.array([[sx*h, sy*h, sz*h, 1.] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    floor_z = float((corners @ np.array(cache.GetLocalToWorldTransform(floor)))[:, 2].max())
    src = Usd.Stage.Open(str(env/'gaussian.usdz'))
    chunks = [p for p in src.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat']
    return dict(stage=src, to_z_up=to_z_up, floor_z=floor_z, chunks=chunks)


def _attrs(prim):
    """The authored per-splat arrays and the other authored attributes of a ParticleField prim."""
    n = len(prim.GetAttribute('positions').Get())
    per, other = {}, {}
    for a in prim.GetAttributes():
        if not a.HasAuthoredValue() or a.GetName() == 'extent':
            continue
        v = a.Get()
        try:
            length = len(v)
        except TypeError:
            length = None
        if length == n and a.GetTypeName().isArray:
            per[a.GetName()] = (a.GetTypeName(), np.asarray(v))
        else:
            other[a.GetName()] = (a.GetTypeName(), v)
    return per, other


def keep_test(data, centre, floor_z):
    """Radius, height band and opacity, the opacity floor raised so that at most MAX_SPLATS pass."""
    m = data['to_z_up']

    def geometric(p, o):
        w = np.c_[np.asarray(p, np.float64), np.ones(len(p))] @ m
        return ((np.hypot(w[:, 0] - centre[0], w[:, 1] - centre[1]) < CROP_XY_M)
                & (w[:, 2] - floor_z > CROP_Z[0]) & (w[:, 2] - floor_z < CROP_Z[1]) & (np.asarray(o) >= MIN_OPACITY))
    ops = []
    for prim in data['chunks']:
        p = np.asarray(prim.GetAttribute('positions').Get())
        o = np.asarray(prim.GetAttribute('opacities').Get())
        ops.append(o[geometric(p, o)])
    ops = np.concatenate(ops)
    floor = (MIN_OPACITY if len(ops) <= MAX_SPLATS
             else float(np.partition(ops, len(ops) - MAX_SPLATS)[len(ops) - MAX_SPLATS]))
    return lambda p, o: geometric(p, o) & (np.asarray(o) >= floor)


def write_crop(out, data, keep_fn):
    """Write the kept splats; returns their count."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    stage = Usd.Stage.CreateNew(str(out))
    stage.SetMetadata('upAxis', 'Z')
    stage.SetMetadata('metersPerUnit', 1.0)
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, '/World/Background').AddTransformOp().Set(
        Gf.Matrix4d(*data['to_z_up'].ravel().tolist()))
    UsdGeom.Xform.Define(stage, '/World/Background/Gaussians')
    total, count, k = 0, 0, 0
    buffers, other = {}, {}

    def flush():
        nonlocal k, buffers
        if not buffers:
            return
        prim = stage.DefinePrim(f'/World/Background/Gaussians/chunk_{k:04d}', 'ParticleField3DGaussianSplat')
        for name, (tname, arrs) in buffers.items():
            arr = np.concatenate(arrs)
            cls = tname.type.pythonClass
            prim.CreateAttribute(name, tname).Set(cls.FromNumpy(arr) if hasattr(cls, 'FromNumpy') else arr)
        for name, (tname, v) in other.items():
            prim.CreateAttribute(name, tname).Set(v)
        p = np.concatenate(buffers['positions'][1])
        prim.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
            Vt.Vec3fArray([Gf.Vec3f(*p.min(0).tolist()), Gf.Vec3f(*p.max(0).tolist())]))
        k += 1
        buffers = {}
    for prim in data['chunks']:
        per, other = _attrs(prim)
        keep = keep_fn(per['positions'][1], per['opacities'][1])
        if not keep.any():
            continue
        for name, (tname, arr) in per.items():
            buffers.setdefault(name, (tname, []))[1].append(arr[keep])
        count += int(keep.sum())
        total += int(keep.sum())
        if count >= CHUNK:
            flush()
            count = 0
    flush()
    stage.GetRootLayer().Save()
    return total


def build(name, place, out, kosmo):
    env = kosmo/'environments'/name
    for f in ('scene.usdc', 'gaussian.usdz'):
        if not (env/f).is_file():
            raise SystemExit(f'{env/f} is missing: install the asset library (scripts/g1.sh --download)')
    data = load(env)
    if place.get('floor_z') is None:
        place['floor_z'] = round(data['floor_z'], 4)
    if abs(data['floor_z'] - place['floor_z']) > 1e-3:
        raise SystemExit(f'{name}: floor {data["floor_z"]:.4f} differs from the placement ({place["floor_z"]})')
    (out/name).mkdir(parents=True, exist_ok=True)
    tmp = out/name/'scene.tmp.usdc'
    kept = write_crop(tmp, data, keep_test(data, place['anchor_xy'], place['floor_z']))
    del data
    tmp.replace(out/name/'scene.usdc')
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=REPO/'cache/kosmo_a8')
    p.add_argument('--kosmo-dir', type=Path, default=REPO/'assets/external/kosmo',
                   help='the Kosmo captures (environments/<ENV>/), as the asset library installs them')
    p.add_argument('--scenes', nargs='*', help='environment names (default: every placed one)')
    p.add_argument('--record', action='store_true', help='write the crop count into the placements')
    args = p.parse_args()
    table = json.loads(PLACEMENTS.read_text(encoding='utf-8'))
    names = args.scenes or [n for n, v in table['scenes'].items() if v]
    failed = []
    for name in names:
        place = table['scenes'][name]
        if not place:
            raise SystemExit(f'{name} has no placement (left out of E)')
        kept = build(name, place, args.out, args.kosmo_dir)
        if args.record:
            place['crop'] = dict(kept=kept)
            PLACEMENTS.write_text(json.dumps(table, indent=1) + '\n', encoding='utf-8')
            status = 'recorded'
        else:
            want = place.get('crop', {})
            status = 'ok' if kept == want.get('kept') else 'DIFFERS'
            if status != 'ok':
                failed.append(name)
        print(json.dumps(dict(scene=name, kept=kept, check=status)), flush=True)
    if failed:
        sys.exit(f'crops differ from the evaluated scenes: {failed}')


if __name__ == '__main__':
    main()
