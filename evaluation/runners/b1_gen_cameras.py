"""The live head/chest renderer of the b1 generalization suite: b6_gen_cameras.py (light_scale, floor, camera_pitch_deg)
with b1's own E cross-scene swap. b6's swap keeps only b6's objects; this one keeps the objects the case names
(``scene['keep']``: b1's desk, microwave and rice ball, b1_generalization.render_options) and hides the room's
Gaussians and every other layout object, then adds the Kosmo scene's Gaussians at the b1 placement. b6_gen_cameras.py
is not changed: its stage edit runs for the other conditions, this module's for the scene (in the spawned child).
"""
import multiprocessing as mp

import b6_gen_cameras as b6

ENV = '/World/envs/env_0'
B6_EDIT_STAGE = b6.edit_stage  # b6's own edit (light, floor), kept before _worker points b6 at this module's


def edit_stage(path, gen):
    """b6's edits without the scene, then b1's scene swap on the saved stage at ``path``."""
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
        source = Usd.Stage.Open(scene['usd'], load=Usd.Stage.LoadNone)
        if not source or not source.GetPrimAtPath(scene['prim']):
            raise ValueError(f"Missing Kosmo Gaussians for {scene['scene_id']}")
        holder = UsdGeom.Xform.Define(stage, '/GeneralizationScene')
        holder.AddTranslateOp().Set(tuple(scene['translate_m']))
        holder.AddRotateZOp().Set(float(scene['yaw_deg']))
        if 'capture_to_z_up' in scene:  # b1 / a1 / a4 / a9 placements: the capture's Z-up transform, recorded
            capture = Gf.Matrix4d(scene['capture_to_z_up'])
        else:  # a30's cropped scenes (scene_a30.usdc): the transform sits on the referenced prim's parent
            capture = UsdGeom.XformCache().GetLocalToWorldTransform(source.GetPrimAtPath(scene['prim']).GetParent())
        holder.AddTransformOp(opSuffix='capture').Set(capture)
        stage.DefinePrim('/GeneralizationScene/Gaussians').GetReferences().AddReference(scene['usd'], scene['prim'])
        stage.GetRootLayer().Save()
        record['scene'] = dict(scene, hidden=hidden)
    return record


def _worker(directory, init, frames, results):
    """b6_gen_cameras._worker with this module's stage edit (b6's _worker looks ``edit_stage`` up in its module)."""
    b6.edit_stage = edit_stage
    b6._worker(directory, init, frames, results)


class LiveCameraProcess(b6.LiveCameraProcess):
    """b6_gen_cameras.LiveCameraProcess whose child applies ``GEN`` (set by b1_gen_eval.py) with b1's scene swap."""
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
