"""The live head/chest renderer of the a4 generalization suite: garment_live_cameras.GarmentLiveCameras (the room, the
rack, the robot and the garment drawn from its live particles) with the suite's render-stage conditions
(a4_generalization.render_options). The renderer is a spawned child, so the conditions travel in its init dict
(``first['gen']``) and are applied there, on the stage file before OVRTX opens it and on the camera mounts:

- ``floor`` (A3): a textured quad over the room's open floor. b6_gen_cameras.py's overlay with the quad's corners
  given (the room stands at -9.1 deg to the world axes), the texture laid along the walls, and two changes this room
  needed (single-frame probes, tools/generalization/render_probe.py):
  - the quad does not cast shadows (primvars:doNotCastShadows). The dome light also reaches the scene from below, and
    a quad under the room cut that light off: the walls came out 36 % darker (the chest view's wall 133 -> 84 of
    255; the same quad 0.5 m under the floor: 94; without shadows: 133, as the plain render);
  - 4 cm above the floor (b6: 1 cm): the scan's white tiles and black mats show through a lower quad as patches
    (many at 1 cm, some at 2.5 and 3 cm, a faint few at 4 and 5 cm).
- ``camera_pitch_deg`` (A7): each view's mount turned about its own x axis (+ tilts the view down), as b6's.
- ``scene`` (E): a9_gen_cameras.py's swap for the kosmo_assets environments. The room's Gaussians and every layout
  object but ``keep`` (the rack; the room's washer is hidden) are made invisible, and the environment's full capture
  is added under one holder: the capture's own Z-up transform, then a4's placement (yaw about z, translation with the
  capture's floor at z 0). The garment (/World/Garments), the robot, the room's physics and lights stay.

C needs nothing here: the garment is drawn from the particles the simulation sends.
"""
import json
from pathlib import Path

import numpy as np

import rigid_live_cameras as base
from garment_live_cameras import GarmentLiveCameras

ENV = '/World/envs/env_0'
FLOOR_Z_M = .040  # above the scan's floor Gaussians (the module docstring); the collision floor is at 0
REPO = Path(__file__).resolve().parents[2]


def edit_stage(stage, gen):
    """Apply ``floor`` and ``scene`` to the open USD stage; returns the record of what was applied."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    record = {}
    if gen.get('floor'):
        f = gen['floor']
        corners = np.asarray(f['corners_xy'], np.float32)
        mesh = UsdGeom.Mesh.Define(stage, '/GeneralizationFloor/plane')
        z = float(f.get('z_m', FLOOR_Z_M))
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.c_[corners, np.full(4, z, np.float32)]))
        if f.get('cast_shadows') is not True:  # the default: no shadows (the module docstring)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(True)
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.tile(np.float32([0, 0, 1]), (4, 1))))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateDoubleSidedAttr(False)
        st = np.asarray(f['st_m'], np.float32)/float(f['tile_m'])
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
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(REPO/f['texture']))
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
        record['floor'] = dict(texture=f['texture'], corners_xy=f['corners_xy'], z_m=z,
                               casts_shadows=f.get('cast_shadows') is True)
    if gen.get('scene'):
        scene = gen['scene']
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
        record['scene'] = dict(scene, hidden=hidden)
    return record


def _rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


class GenGarmentCameras(GarmentLiveCameras):
    """GarmentLiveCameras with the conditions of ``first['gen']``; what was applied is written beside the stage
    (generalization_applied.json), which the runner reads into its report."""

    def setup_stage(self, stage, first):
        super().setup_stage(stage, first)
        gen = dict(first.get('gen') or {})
        applied = edit_stage(stage, gen)
        stage.GetRootLayer().Save()
        pitch = gen.get('camera_pitch_deg') or {}
        for i, view in enumerate(self.views):
            if view in pitch:  # the USD camera looks down -z with +y up: a turn of -pitch about +x tilts it down
                self.camera_local[i] = self.camera_local[i] @ _rot_x(-float(pitch[view]))
        if pitch:
            applied['camera_pitch_deg'] = pitch
        (self.directory/'generalization_applied.json').write_text(json.dumps(applied, indent=1))


class LiveCameraProcess(base.LiveCameraProcess):
    """rigid_live_cameras.LiveCameraProcess whose child is GenGarmentCameras with ``GEN`` (set by a4_gen_eval.py
    before the runner starts its cameras)."""
    GEN = {}

    def __init__(self, directory, init, timeout_s=900., *, camera_class=None, hybrid=None):
        init = dict(init, first=dict(init['first'], gen=self.GEN))
        super().__init__(directory, init, timeout_s, camera_class=GenGarmentCameras, hybrid=False)
        applied = Path(directory)/'generalization_applied.json'
        self.applied = json.loads(applied.read_text()) if applied.is_file() else {}
