"""The live head/chest renderer of eai_robot_camera_live.py (LiveRobotCameras, a spawned child) with the b7
generalization suite's render-stage conditions (b7_generalization.py): the cameras' scene config edited as the physics
scene (B2 the stand and hamper moved, A2 distractors: b7_generalization.edit_layout on the config build_project_scene
gets), the built stage edited before the renderer opens it (A3 a textured floor plane, E the room's Gaussians and its
fixtures hidden and a kosmo_assets environment's Gaussians shown, the task's props kept), the camera mounts pitched (A7, about each
camera's own x axis: + tilts the view down) and the garments scaled (C, b7_gen_garments). The conditions travel in the
child's init dict (``GEN``, set by b7_gen_eval.py before the process starts).
"""
import multiprocessing as mp
import time
import traceback

import numpy as np

import eai_robot_camera_live as base

FLOOR_Z_M = .010  # b6_gen_cameras: above the splat floor's Gaussians, the collision floor at 0


def edit_stage(stage, render):
    """A3 floor and E scene on the built (in-memory) stage; returns a record."""
    from pathlib import Path
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    record = {}
    if render.get('floor'):
        f = render['floor']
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
    if render.get('scene'):
        sc = render['scene']
        env = '/World/envs/env_0'
        hidden = [f'{env}/gaussian_background', f'{env}/garbage_bin']
        objects = stage.GetPrimAtPath(f'{env}/objects')
        hidden += [str(p.GetPath()) for p in (objects.GetChildren() if objects else []) if p.GetName() not in sc['keep']]
        for path in hidden:
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                UsdGeom.Imageable(prim).MakeInvisible()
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
    return record


def install_child(gen):
    """Patches in the renderer child; returns the record dict they fill."""
    applied = {}
    case, render = gen.get('case'), gen.get('render') or {}
    from humanoid_newton.runtime import project_catalog
    import b7_generalization as g7
    original = project_catalog.build_project_scene

    def build(scene, config, *a, **k):
        if case:
            applied['layout'] = g7.edit_layout(config, case)
        out = original(scene, config, *a, **k)
        applied.update(edit_stage(scene.stage, render))
        return out
    project_catalog.build_project_scene = build
    pitch = render.get('camera_pitch_deg')
    if pitch:
        from scipy.spatial.transform import Rotation
        poses = base.camera_poses
        turn = Rotation.from_euler('x', -float(pitch), degrees=True)  # USD camera: -z forward, +y up

        def camera_poses(torso_pose):
            out = np.array(poses(torso_pose), float)
            for i in range(len(out)):
                out[i, 3:7] = (Rotation.from_quat(out[i, 3:7])*turn).as_quat()
            return out
        base.camera_poses = camera_poses
        applied['camera_pitch_deg'] = pitch
    if gen.get('garment_scale'):
        import b7_gen_garments
        applied['garment_scale'] = b7_gen_garments.install(gen['garment_scale'], display=True, name=gen['garment_name'])
    return applied


def _worker(directory, init, frames, results):
    try:
        import json
        from pathlib import Path
        init = dict(init)
        gen = init.pop('gen', None) or {}
        applied = install_child(gen)
        review = gen.get('review_views') or {}  # previews only: fixed world cameras, saved as JPEG every 15th frame
        if review:
            init['views'] = review
        cameras = base.LiveRobotCameras(directory, **init)
        Path(directory, 'generalization_applied.json').write_text(json.dumps(applied, indent=1, default=str))
        results.put(('ready', None, applied))
        while True:
            frame = frames.get()
            if frame is None:
                break
            started = time.perf_counter()
            images = cameras.render(frame)
            if review and frame['index'] % 15 == 0:
                from PIL import Image
                for name in review:
                    Image.fromarray(np.asarray(images[name])[..., :3].astype(np.uint8)).save(
                        Path(directory, f'review_{name}_{frame["index"]:04d}.jpg'), quality=90)
                images = {k: v for k, v in images.items() if k not in review}
            results.put(('frame', frame['index'], dict(images=images, seconds=time.perf_counter()-started)))
        cameras.close()
    except BaseException:
        results.put(('error', None, traceback.format_exc()))


class RobotCameraProcess(base.RobotCameraProcess):
    """eai_robot_camera_live.RobotCameraProcess whose child applies ``GEN``."""
    GEN = {}

    def __init__(self, directory, init, timeout_s=600.):
        context = mp.get_context('spawn')
        self.frames, self.results = context.Queue(), context.Queue()
        self.process = context.Process(target=_worker, args=(str(directory), dict(init, gen=self.GEN), self.frames,
                                                             self.results), daemon=True)
        self.process.start()
        self.done, self.pending, self.render_seconds = {}, set(), []
        kind, _, payload = self._get(timeout_s)
        if kind != 'ready':
            raise RuntimeError(f'live camera renderer failed to start:\n{payload}')
        self.applied = payload
