"""The live head/chest renderer of rigid_live_cameras.py with the b6 generalization suite's render-stage conditions
(b6_generalization.render_options): ``light_scale`` (every UsdLux light's intensity), ``floor`` (a textured plane over
the walking area, just above the room's floor) and ``camera_pitch_deg`` (each view's mount turned about its own x
axis; + tilts the view down). The renderer is a spawned child, so the conditions travel in its init dict and are
applied there: the stage file build_stage writes is edited before OVRTX opens it, and the camera mounts after.
"""
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import numpy as np

import rigid_live_cameras as base

FLOOR_Z_M = .010  # above the splat floor's Gaussians (4 mm stayed under them); collision floor at 0


def edit_stage(path, gen):
    """Apply light_scale and floor to the USD stage file at ``path`` (saved in place)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
    stage = Usd.Stage.Open(str(path))
    record = {}
    if gen.get('light_scale') is not None:
        scaled = 0
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI) or prim.GetTypeName().endswith('Light'):
                attr = prim.GetAttribute('inputs:intensity') or prim.GetAttribute('intensity')
                if attr and attr.HasValue():
                    attr.Set(float(attr.Get())*float(gen['light_scale']))
                    scaled += 1
        record['lights_scaled'] = scaled
    if gen.get('floor'):
        f = gen['floor']
        (x0, x1), (y0, y1) = f['region_xy']
        texture = str(Path(base.__file__).resolve().parents[2]/f['texture'])
        mesh = UsdGeom.Mesh.Define(stage, '/GeneralizationFloor/plane')
        pts = np.array([[x0, y0, FLOOR_Z_M], [x1, y0, FLOOR_Z_M], [x1, y1, FLOOR_Z_M], [x0, y1, FLOOR_Z_M]], np.float32)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.tile(np.float32([0, 0, 1]), (4, 1))))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateDoubleSidedAttr(False)
        st = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)/float(f['tile_m'])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(st))
        material = UsdShade.Material.Define(stage, '/GeneralizationFloor/material')
        shader = UsdShade.Shader.Define(stage, '/GeneralizationFloor/material/surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        reader = UsdShade.Shader.Define(stage, '/GeneralizationFloor/material/st')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        tex = UsdShade.Shader.Define(stage, '/GeneralizationFloor/material/diffuse')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(texture)
        tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.6)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        record['floor'] = dict(texture=f['texture'], region_xy=f['region_xy'], z_m=FLOOR_Z_M)
    if gen.get('scene'):  # E: the new scene's Gaussians in place of the room's
        sc = gen['scene']
        env = '/World/envs/env_0'
        hidden = [f'{env}/gaussian_background']
        objects = stage.GetPrimAtPath(f'{env}/objects')
        keep = ('waste_can_001', 'three_tier_cart_001')
        hidden += [str(p.GetPath()) for p in (objects.GetChildren() if objects else []) if p.GetName() not in keep]
        for path in hidden:
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        src = Usd.Stage.Open(sc['usd'], load=Usd.Stage.LoadNone)
        if not src or not src.GetPrimAtPath(sc['prim']):
            raise ValueError(f"Missing E scene Gaussians {sc['prim']} in {sc['usd']}")
        if 'capture_to_z_up' in sc:  # kosmo_assets capture (b6_generalization.kosmo_scene): the placement's frame
            parent = Gf.Matrix4d(sc['capture_to_z_up'])
        else:
            parent = UsdGeom.XformCache().GetLocalToWorldTransform(src.GetPrimAtPath(sc['prim']).GetParent())
        holder = UsdGeom.Xform.Define(stage, '/GeneralizationScene')
        holder.AddTranslateOp().Set(tuple(sc['translate_m']))
        holder.AddRotateZOp().Set(float(sc['yaw_deg']))
        holder.AddTransformOp(opSuffix='source').Set(parent)
        gauss = stage.DefinePrim('/GeneralizationScene/Gaussians')
        gauss.GetReferences().AddReference(sc['usd'], sc['prim'])
        record['scene'] = dict(sc, hidden=hidden)
    stage.GetRootLayer().Save()
    return record


def _rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


def _worker(directory, init, frames, results):
    try:
        init = dict(init)
        gen = init.pop('gen', None) or {}
        from humanoid_newton.rendering import episode_render
        original = episode_render.build_stage
        applied = {}

        def build_stage(path, *a, **k):
            built = original(path, *a, **k)
            applied.update(edit_stage(path, gen))
            return built
        episode_render.build_stage = build_stage
        cameras = base.LiveCameras(directory, **init)
        pitch = gen.get('camera_pitch_deg') or {}
        for i, view in enumerate(base.VIEWS):
            if view in pitch:  # the USD camera looks down -z with +y up: a turn of -pitch about +x tilts it down
                cameras.camera_local[i] = cameras.camera_local[i] @ _rot_x(-float(pitch[view]))
        applied['camera_pitch_deg'] = pitch
        results.put(('ready', None, applied))
        while True:
            frame = frames.get()
            if frame is None:
                break
            started = time.perf_counter()
            images = cameras.render(frame)
            results.put(('frame', frame['index'], dict(images=images, seconds=time.perf_counter() - started)))
        cameras.close()
    except BaseException:
        results.put(('error', None, traceback.format_exc()))


class LiveCameraProcess(base.LiveCameraProcess):
    """rigid_live_cameras.LiveCameraProcess whose child applies ``GEN`` (set by b6_gen_eval.py before it starts)."""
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
