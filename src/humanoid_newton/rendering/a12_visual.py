"""A12 sensor-side variations. Author in the live USD only, before OVRTX opens it."""

import os
from pathlib import Path

import numpy as np

from .display_conditions import ROOT, _apply_floor_overlay


def rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def apply(stage, spec, report):
    from pxr import Gf, Usd, UsdGeom, Vt
    from humanoid_newton.runtime.project_catalog import asset_file

    condition = spec['condition']
    if condition == 'lighting':
        stage.GetPrimAtPath(ROOT + '/light').GetAttribute('inputs:intensity').Set(spec['dome_intensity'])
    elif condition == 'distractors':
        size, deg = spec['scale'], spec['yaw_deg']
        pos = np.r_[np.asarray(spec['room_xy_m']) @ rot(31), spec['z_m']]
        box = UsdGeom.Xform.Define(stage, ROOT + '/a10_display_distractors/scan_box')
        model = UsdGeom.Xform.Define(stage, box.GetPath().AppendChild('Model'))
        src = asset_file(spec['asset_id'], 'visual_usd')
        rel = os.path.relpath(src, Path(stage.GetRootLayer().realPath).parent)
        model.GetPrim().GetReferences().AddReference(rel)
        box.AddTranslateOp().Set(Gf.Vec3d(*pos))
        box.AddRotateZOp().Set(deg)
        box.AddScaleOp().Set(Gf.Vec3f(size))
        model.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, spec['flip_height_m']))
        model.AddRotateXOp().Set(180.0)
        report['box_world_m'] = pos.tolist()
    elif condition == 'floor_texture':
        x0, x1, y0, y1 = spec['room_bounds']
        center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0]) @ rot(31)
        _apply_floor_overlay(
            stage,
            dict(
                texture=spec['texture'],
                size_m=[x1 - x0, y1 - y0],
                yaw_deg=-31.0,
                center_xy_m=center,
                z_m=spec['z_m'],
                tint=spec['tint'],
                roughness=0.6,
            ),
            None,
            report,
        )
        mesh = stage.GetPrimAtPath(ROOT + '/a10_display_floor/overlay')
        u, v = spec['uv_repeat']
        mesh.GetAttribute('primvars:st').Set([Gf.Vec2f(*st) for st in [(0, 0), (u, 0), (u, v), (0, v)]])
    else:
        raise ValueError(condition)

    chunks = 0
    # The scan is Y-down. Modify its baked radiance or hide duplicate floor splats.
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROOT + '/gaussian_background')):
        if not prim.GetTypeName().startswith('Particle'):
            continue
        chunks += 1
        if condition != 'lighting':
            pts = np.array(prim.GetAttribute('positions').Get())
            if condition == 'floor_texture':
                x, y = (pts[:, [0, 2]] @ rot(-31)).T
                mask = (x > x0) & (x < x1) & (y > y0) & (y < y1) & (pts[:, 1] > 0.417)
                mask |= (x > -0.39) & (x < 0.68) & (y > -0.85) & (y < 0.39) & (pts[:, 1] > -0.45)
                if mask.any():
                    attr = prim.GetAttribute('opacities')
                    alpha = np.array(attr.Get())
                    alpha[mask] = 0.0
                    attr.Set(Vt.FloatArray.FromNumpy(alpha))
                continue
            local = (pts[:, [0, 2]] - pos[:2]) @ rot(deg)
            dist = np.linalg.norm(np.maximum(abs(local) - np.array([0.215, 0.163]) * size, 0), axis=1)
            mask = (dist < 0.41) & (pts[:, 1] > 0.475)
            if not mask.any():
                continue
            r = dist[mask]
            gain = (1.0 - 0.36 * np.exp(-r / 0.045) - 0.095 * np.exp(-r / 0.18))[:, None]
        else:
            mask = slice(None)
            gain = np.array(spec['background_gain'])
        sh = prim.GetAttribute('radiance:sphericalHarmonicsCoefficients')
        colors = np.array(sh.Get())
        colors[mask] = (colors[mask] + 0.5 / 0.282095) * gain - 0.5 / 0.282095
        sh.Set(Vt.Vec3fArray.FromNumpy(colors))
    if chunks == 0:
        raise RuntimeError('A12 scan background missing')
    report['scan_chunks'] = chunks
