"""The live head/chest renderer of the A1 generalization suite: b6_gen_cameras.py (light_scale, floor, camera_pitch_deg)
with A1's E cross-scene swap for the kosmo_assets environments. As b1_gen_cameras.py, it keeps the objects
the case names (``scene['keep']``: A1's desk, microwave and bread) and hides the room's Gaussians and every other layout
object; it then adds the environment's full Gaussian capture (``scene['usd']``, ``scene['prim']``) under one holder:
the capture's own Z-up transform (``capture_to_z_up``, a 4x4 row-vector matrix from the environment's scene.usdc),
then the A1 placement (``yaw_deg`` about z, ``translate_m`` with the floor lowered to z 0;
a1_generalization.render_options, evaluation/task_suites/a1/kosmo_placements.json).
"""
import multiprocessing as mp

import b6_gen_cameras as b6

ENV = '/World/envs/env_0'
B6_EDIT_STAGE = b6.edit_stage  # b6's own edit (light, floor), kept before _worker points b6 at this module's


def edit_stage(path, gen):
    """b6's edits without the scene, then A1's scene swap on the saved stage at ``path``."""
    gen = dict(gen or {})
    scene = gen.pop('scene', None)
    record = B6_EDIT_STAGE(path, gen)
    if scene:
        from pxr import Gf, Usd, UsdGeom
        stage = Usd.Stage.Open(str(path))
        keep = tuple(scene['keep'])
        objects = stage.GetPrimAtPath(f'{ENV}/objects')
        hidden = [f'{ENV}/gaussian_background'] + [
            str(p.GetPath()) for p in (objects.GetChildren() if objects else []) if p.GetName() not in keep]
        for prim_path in hidden:
            prim = stage.GetPrimAtPath(prim_path)
            if prim and prim.IsValid():
                UsdGeom.Imageable(prim).MakeInvisible()
        holder = UsdGeom.Xform.Define(stage, '/GeneralizationScene')
        holder.AddTranslateOp().Set(Gf.Vec3d(*map(float, scene['translate_m'])))
        holder.AddRotateZOp().Set(float(scene['yaw_deg']))
        holder.AddTransformOp(opSuffix='capture').Set(Gf.Matrix4d(scene['capture_to_z_up']))
        stage.DefinePrim('/GeneralizationScene/Gaussians').GetReferences().AddReference(scene['usd'], scene['prim'])
        stage.GetRootLayer().Save()
        record['scene'] = dict(scene, hidden=hidden)
    return record


def _worker(directory, init, frames, results):
    """b6_gen_cameras._worker with this module's stage edit (b6's _worker looks ``edit_stage`` up in its module)."""
    b6.edit_stage = edit_stage
    b6._worker(directory, init, frames, results)


class LiveCameraProcess(b6.LiveCameraProcess):
    """b6_gen_cameras.LiveCameraProcess whose child applies ``GEN`` (set by a1_gen_eval.py) with A1's scene swap."""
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
