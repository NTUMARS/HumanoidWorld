"""b7 generalization C (object geometry): the task garment scaled by `scale` about its branch centre (the point the
package hangs on its hook), physics and display alike, built from a scaled copy of the package's garment USD so that the
package's own loader (newton_clothes.Garment) derives every rest quantity (edge lengths, areas, frames, the scan
binding, the section fit) from the scaled source:
- /Garment/SimulationMesh points, cloth:gaussianRestMeshPoints, cloth:topBendingReferencePoints: b + s (p - b)
- the scan Gaussians: source:rawFloat32Records positions (scan frame, local = raw - sourceOrigin) and `positions` the
  same way, their log scales + ln s (`scales` x s); cloth:bindingLocalCoordinates' normal offset x s
- cloth:sectionHeights b_z + s (z - b_z), cloth:sectionBlendWidthM x s
- the settled hang (settled_garments.npz positions / initial, package frame) of that garment: about its hook point
  (Garment.branch_center, unchanged by the scaling)
The other garment stays as it is. Mass: the runner passes garment_mass_kg (the measured mass x s^2, b7_gen_eval.py).
Cached under HB_B7GEN_CACHE (default <system temp dir>/b7gen_garments); install() points ekrar_scene.ROOT, eai_cloth_runtime.SETTLED
and eai_cloth_runtime.load_cloths' `settled` at the scaled copies (in the runner and in the camera child)."""
import tempfile
import math
import os
from pathlib import Path
import shutil

import numpy as np

CACHE = Path(os.environ.get('HB_B7GEN_CACHE', Path(tempfile.gettempdir()) / 'b7gen_garments'))


def _scaled_usd(src, dst, s):
    from pxr import Usd, Vt
    source = Usd.Stage.Open(str(src))  # held: the layer of a released stage is gone
    source.GetRootLayer().Export(str(dst))
    stage = Usd.Stage.Open(str(dst))
    root = stage.GetDefaultPrim()
    b = np.asarray(root.GetAttribute('cloth:branchCenter').Get(), float)
    origin = np.asarray(root.GetAttribute('cloth:sourceOrigin').Get(), float)
    about = lambda p: b + s*(np.asarray(p, float) - b)
    mesh = stage.GetPrimAtPath('/Garment/SimulationMesh')
    a = mesh.GetAttribute('points')
    a.Set(Vt.Vec3fArray.FromNumpy(about(a.Get()).astype(np.float32)))
    bend = root.GetAttribute('cloth:topBendingReferencePoints')
    if bend.HasAuthoredValue():
        bend.Set(Vt.Vec3fArray.FromNumpy(about(bend.Get()).astype(np.float32)))
    g = stage.GetPrimAtPath('/Garment/ScanFrame/Gaussians')
    rest = g.GetAttribute('cloth:gaussianRestMeshPoints')
    if rest.HasAuthoredValue():
        rest.Set(Vt.Vec3fArray.FromNumpy(about(rest.Get()).astype(np.float32)))
    raw = np.asarray(g.GetAttribute('source:rawFloat32Records').Get(), np.float64).reshape(-1, 17)
    raw[:, :3] = origin + about(raw[:, :3] - origin)
    raw[:, 10:13] += math.log(s)
    g.GetAttribute('source:rawFloat32Records').Set(Vt.FloatArray.FromNumpy(raw.astype(np.float32).ravel()))
    pos = np.asarray(g.GetAttribute('positions').Get(), float)
    g.GetAttribute('positions').Set(Vt.Vec3fArray.FromNumpy((origin + about(pos - origin)).astype(np.float32)))
    g.GetAttribute('scales').Set(Vt.Vec3fArray.FromNumpy((np.asarray(g.GetAttribute('scales').Get(), float)*s).astype(np.float32)))
    loc = np.asarray(g.GetAttribute('cloth:bindingLocalCoordinates').Get(), float)
    loc[:, 2] *= s
    g.GetAttribute('cloth:bindingLocalCoordinates').Set(Vt.Vec3fArray.FromNumpy(loc.astype(np.float32)))
    z = np.asarray(g.GetAttribute('cloth:sectionHeights').Get(), float)
    g.GetAttribute('cloth:sectionHeights').Set(Vt.FloatArray.FromNumpy((b[2] + s*(z - b[2])).astype(np.float32)))
    w = g.GetAttribute('cloth:sectionBlendWidthM')
    w.Set(float(w.Get())*s)
    for prim in (mesh, g):
        ext = prim.GetAttribute('extent')
        if ext and ext.HasAuthoredValue():
            e = np.asarray(ext.Get(), float)
            ext.Set(Vt.Vec3fArray.FromNumpy(np.stack([about(e[0]), about(e[1])]).astype(np.float32)))
    stage.GetRootLayer().Save()


def build(name, scale):
    """(scaled package ROOT, scaled settled npz) for garment `name`; built once per (name, scale)."""
    import eai_cloth_runtime as ecr
    es, nc = ecr._package()
    out = CACHE/f'{name}_x{scale:g}'
    root, settled = out/'root', out/'settled_garments.npz'
    if (out/'.done').is_file():
        return root, settled
    import fcntl
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE/f'{name}_x{scale:g}.lock', 'w') as lock:  # concurrent rollouts build it once
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (out/'.done').is_file():
            _build(name, scale, out, root, settled, es, nc, ecr)
    return root, settled


def _build(name, scale, out, root, settled, es, nc, ecr):
    src_root = Path(nc.ROOT)
    shutil.rmtree(out, ignore_errors=True)
    (root/name).mkdir(parents=True)
    for other in nc.NAMES:
        if other != name:
            (root/other).symlink_to(src_root/other, target_is_directory=True)
    for f in (src_root/name).iterdir():
        if f.name != f'{name}.usd':
            (root/name/f.name).symlink_to(f)
    _scaled_usd(src_root/name/f'{name}.usd', root/name/f'{name}.usd', float(scale))
    garments = es.EkrarScene().make_garments(None)  # the package's own (unscaled) placement
    names = [g.name for g in garments]
    k = names.index(name)
    start = sum(len(g.v) for g in garments[:k])
    rows = slice(start, start + len(garments[k].v))
    centre = np.asarray(garments[k].branch_center, float)
    with np.load(ecr.SETTLED) as data:
        arrays = {key: np.array(data[key]) for key in data.files}
    for key in ('positions', 'initial'):
        if key in arrays:
            arrays[key][rows] = centre + float(scale)*(arrays[key][rows] - centre)
    np.savez(settled, **arrays)
    (out/'.done').write_text(f'{name} x{scale:g} about its branch centre {centre.tolist()}\n')
    return root, settled


def install(scale, display=False, name=None):
    """Point the package and the cloth runtime at the scaled copies of `name` (default: the runner's task garment)."""
    import eai_cloth_runtime as ecr
    if name is None:
        import b7_policy_eval as b7
        name = b7.GARMENT
    root, settled = build(name, scale)
    es, _ = ecr._package()
    es.ROOT = root
    ecr.SETTLED = settled
    load_cloths = ecr.load_cloths

    def load(definition, *, settled=None, **kw):
        return load_cloths(definition, settled=ecr.SETTLED, **kw)
    if not display:
        ecr.load_cloths = load
    return dict(garment=name, scale=scale, package_root=str(root), settled=str(settled))
