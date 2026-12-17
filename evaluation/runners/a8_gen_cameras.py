"""The live head/chest renderer of the a8 generalization suite: b1_gen_cameras.py (b6's light_scale, floor and
camera_pitch_deg; the E scene swap keeping the objects the case names) plus a8's visual-only table for E.

In the 079 dining room the table the microwave stands on is part of the room's Gaussians (its top cleaned to a white
board, table_patch.usda, a sublayer of the background), so E's swap, which hides the room's Gaussians, would leave the
microwave floating. ``gen['e_table']`` adds a table under it on the policy views only (no collider: the physics stays
the 079 room, whose table collision carries the microwave). It is built from USD cubes, dependency-free (the project
B3 desk's source package is not on every node): the dining table's footprint (x -1.925..-1.115, y -2.522..-1.218), a
white 3 cm top at 0.772 m and four light-wood legs (``E_TABLE``).
"""
import multiprocessing as mp

import b1_gen_cameras as b1
import b6_gen_cameras as b6

ENV = '/World/envs/env_0'
E_TABLE = dict(x=(-1.925, -1.115), y=(-2.522, -1.218), top_z=.772, top_t=.03, leg=.05, inset=.06,
               top_rgb=(.86, .86, .84), leg_rgb=(.55, .40, .26))
B1_EDIT_STAGE = b1.edit_stage


def edit_stage(path, gen):
    """b1's edits (b6's light / floor, the E scene swap), then the E table on the saved stage at ``path``."""
    gen = dict(gen or {})
    table = gen.pop('e_table', None)
    record = B1_EDIT_STAGE(path, gen)
    if table:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
        spec = dict(E_TABLE) if table is True else dict(table)
        stage = Usd.Stage.Open(str(path))
        UsdGeom.Xform.Define(stage, '/GeneralizationTable')

        def material(name, rgb):
            m = UsdShade.Material.Define(stage, f'/GeneralizationTable/{name}')
            sh = UsdShade.Shader.Define(stage, f'/GeneralizationTable/{name}/Shader')
            sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.6)
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
            return m

        def box(name, lo, hi, mat):
            cube = UsdGeom.Cube.Define(stage, f'/GeneralizationTable/{name}')
            cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(*[(a + b)/2 for a, b in zip(lo, hi)]))
            cube.AddScaleOp().Set(Gf.Vec3f(*[b - a for a, b in zip(lo, hi)]))
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

        top, leg = material('TopMat', spec['top_rgb']), material('LegMat', spec['leg_rgb'])
        (x0, x1), (y0, y1), z, t, w, d = spec['x'], spec['y'], spec['top_z'], spec['top_t'], spec['leg'], spec['inset']
        box('Top', (x0, y0, z - t), (x1, y1, z), top)
        for k, (lx, ly) in enumerate(((x0 + d, y0 + d), (x1 - d - w, y0 + d), (x0 + d, y1 - d - w),
                                      (x1 - d - w, y1 - d - w))):
            box(f'Leg{k}', (lx, ly, 0.), (lx + w, ly + w, z - t), leg)
        stage.GetRootLayer().Save()
        record['e_table'] = spec
    return record


def _worker(directory, init, frames, results):
    """b6_gen_cameras._worker with this module's stage edit (b6's _worker looks ``edit_stage`` up in its module)."""
    b6.edit_stage = edit_stage
    b6._worker(directory, init, frames, results)


class LiveCameraProcess(b6.LiveCameraProcess):
    """b6_gen_cameras.LiveCameraProcess whose child applies ``GEN`` (set by a8_gen_eval.py) with b1's scene swap and
    a8's E table."""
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
