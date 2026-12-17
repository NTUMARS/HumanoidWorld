"""The live head/chest renderer of the a9 generalization suite: b6_gen_cameras.py (floor, camera_pitch_deg) with a9's
E cross-scene swap for the kosmo_assets environments (the method is A1's a1_gen_cameras.py). It hides the room's Gaussians and every layout object of the room
(``<env>/objects``: refrigerator, cabinets, doors), keeps the task's pedal bin (``<env>/garbage_bin``, not under
objects) and the robot, and adds the environment's full Gaussian capture (``scene['usd']``, ``scene['prim']``) under
one holder: the capture's own Z-up transform (``capture_to_z_up``, a 4x4 row-vector matrix from the environment's
scene.usdc), then the a9 placement (``yaw_deg`` about z, ``translate_m`` with the capture's floor lowered to z 0;
a9_generalization.render_options, evaluation/task_suites/a9/kosmo_placements.json). The room's physics and
lights stay: E is a visual swap. b6_gen_cameras.py is not changed.

C (``bin_scale``): the renderer child composes its stage from the recorded scene definition through the same loader
as the physics (episode_render.compose_scene -> engine.scene_objects.add_mjcf_instance), so the scaled bin is
installed in the child too (evaluation/runners/task_data/a9/tools/generalization/scaled_bin.py), before the stage is built.
"""
import importlib.util
import multiprocessing as mp
from pathlib import Path

import b6_gen_cameras as b6

ENV = '/World/envs/env_0'
SCALED_BIN = Path(__file__).resolve().parents[2]/'evaluation/runners/task_data/a9/tools/generalization/scaled_bin.py'


def install_scaled_bin(scale):
    """The scene loader of this process takes the bin scaled by ``scale`` (physics file and display)."""
    spec = importlib.util.spec_from_file_location('a9_gen_tool_scaled_bin', SCALED_BIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.install(float(scale))
B6_EDIT_STAGE = b6.edit_stage  # b6's own edit (floor), kept before _worker points b6 at this module's


def edit_stage(path, gen):
    """b6's edits without the scene, then a9's scene swap on the saved stage at ``path``."""
    gen = dict(gen or {})
    scene = gen.pop('scene', None)
    bin_scale = gen.pop('bin_scale', None)
    record = B6_EDIT_STAGE(path, gen)
    if bin_scale:
        record['bin_scale'] = bin_scale
    if scene:
        from pxr import Gf, Usd, UsdGeom
        stage = Usd.Stage.Open(str(path))
        keep = tuple(scene.get('keep', ()))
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
    scale = (init.get('gen') or {}).get('bin_scale')
    if scale:
        install_scaled_bin(scale)
    b6.edit_stage = edit_stage
    b6._worker(directory, init, frames, results)


class LiveCameraProcess(b6.LiveCameraProcess):
    """b6_gen_cameras.LiveCameraProcess whose child applies ``GEN`` (set by a9_gen_eval.py) with a9's scene swap."""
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
