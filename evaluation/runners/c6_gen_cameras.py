"""The live head/chest renderer of the c6 generalization suite: b6_gen_cameras.py (A3 floor, A7 camera pitch) with two
additions for A3's floor overlay: the home's own floor splats under it are made transparent (``clear_floor``), they would
show through it in patches, and it casts no shadow: the home's only light is a dome that also lights from below, and the
overlay, as large as the home, took that light from the walls and doors (the chest view's mean went from 145 to 83).
The home's physics and lights stay. b6_gen_cameras.py is not changed.
"""
import multiprocessing as mp

import numpy as np

import b6_gen_cameras as b6

ENV = '/World/envs/env_0'
B6_EDIT_STAGE = b6.edit_stage  # b6's own edit, kept before _worker points b6 at this module's


def clear_floor(stage, root, below_m, region_xy):
    """The splats under ``root`` centred below ``below_m`` inside the region made transparent (this stage's layer only;
    the scene asset is untouched). Returns their number."""
    from pxr import Usd, UsdGeom
    (x0, x1), (y0, y1) = region_xy
    cache, cleared = UsdGeom.XformCache(), 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.GetTypeName() != 'ParticleField3DGaussianSplat':
            continue
        points = np.asarray(prim.GetAttribute('positions').Get(), float)
        world = np.c_[points, np.ones(len(points))] @ np.asarray(cache.GetLocalToWorldTransform(prim), float)
        low = ((world[:, 2] < below_m) & (world[:, 0] > x0) & (world[:, 0] < x1) & (world[:, 1] > y0) & (world[:, 1] < y1))
        if low.any():
            attribute = prim.GetAttribute('opacities')
            values = attribute.Get()
            opacities = np.array(values, np.float32)
            opacities[low] = 0.
            attribute.Set(type(values).FromNumpy(opacities))
            cleared += int(low.sum())
    return cleared


def edit_stage(path, gen):
    """b6's edits, then c6's on the saved stage at ``path``."""
    record = B6_EDIT_STAGE(path, gen or {})
    floor = (gen or {}).get('floor') or {}
    if floor:
        from pxr import Sdf, Usd, UsdGeom
        stage = Usd.Stage.Open(str(path))
        overlay = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath('/GeneralizationFloor/plane'))
        overlay.CreatePrimvar('doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(True)
        record['floor_casts_shadow'] = False
        if floor.get('clear_below_m'):
            record['floor_splats_cleared'] = clear_floor(stage, f'{ENV}/gaussian_background', floor['clear_below_m'],
                                                         floor['region_xy'])
        stage.GetRootLayer().Save()
    return record


def _worker(directory, init, frames, results):
    """b6_gen_cameras._worker with this module's stage edit (b6's _worker looks ``edit_stage`` up in its module)."""
    b6.edit_stage = edit_stage
    b6._worker(directory, init, frames, results)


class LiveCameraProcess(b6.LiveCameraProcess):
    """b6_gen_cameras.LiveCameraProcess whose child applies ``GEN`` (set by c6_gen_eval.py) with c6's floor edit."""
    GEN = {}

    def __init__(self, directory, init, timeout_s=900.):
        context = mp.get_context('spawn')
        self.frames, self.results = context.Queue(), context.Queue()
        self.process = context.Process(target=_worker, args=(str(directory), dict(init, gen=self.GEN), self.frames,
                                                             self.results), daemon=True)
        self.process.start()
        self.done, self.render_seconds = {}, []
        kind, _, payload = self._get(timeout_s)
        if kind != 'ready':
            raise RuntimeError(f'live camera renderer failed to start:\n{payload}')
        self.applied = payload
