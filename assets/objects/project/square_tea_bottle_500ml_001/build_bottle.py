"""Author the unbranded 500 mL square green-tea bottle as a Newton rigid body (USD).

Shape and colour from the user's front/back photos and measurements (2026-10-17): total height with cap 204 mm,
body 64 x 64 mm, cap diameter 40 mm. Labels and brand marks are deliberately omitted.

- Visual: one closed liquid volume (OmniGlass, IOR 1.34, not thin-walled) following the bottle's outer profile up to
  the fill line, plus an opaque white cap. The PET wall is not modelled separately: a separate shell would add two
  more refractive surfaces per view ray, beyond the RTPT profile's transmission bounce budget (black regions).
- Liquid colour: the photos' 62 mm shoulder band (median of clean samples against the white background) reads
  (0.74, 0.52, 0.15) in sRGB, i.e. linear transmittance (0.507, 0.234, 0.020). Rendered through the project RTPT
  profile against a white emissive backdrop (linear HdrColor), OmniGlass's attenuation scales about with the square of
  `glass_color`; the colour below reproduces the linear target (preview: debug/outputs/tea_bottle_preview_*).
- Collision (owner request 2026-10-29: two primitives instead of a convex hull): a 64 x 64 x 135 mm box for the square
  body and a 21 mm capsule over the shoulder, neck and cap (135-204 mm), guide purpose; mass 0.523 kg.

    PYTHONPATH=src .venv_sim/bin/python assets/objects/project/square_tea_bottle_500ml_001/build_bottle.py
"""
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
NAME = 'square_tea_bottle_500ml_001'
# (z, half width, corner radius) in mm; round where the radius equals the half width. Widths from the photo
# silhouettes normalised to the 64 mm body; the 10 mm body corner radius is an estimate.
LIQUID = [(0., 19., 10.), (2., 27., 10.), (5., 30., 10.), (12., 31.5, 10.), (40., 32., 10.), (128., 32., 10.),
          (131., 31., 13.), (135., 29., 18.), (139., 25.5, 25.5), (144., 22., 22.), (147., 21., 21.),
          (176., 21., 21.), (178., 19.5, 19.5), (183., 19., 19.)]
CAP = [(183., 17.5, 17.5), (186., 17.5, 17.5), (186.5, 20., 20.), (203., 20., 20.), (204., 18.5, 18.5)]
LIQUID_COLOR, LIQUID_DEPTH_M, LIQUID_IOR = (.753, .498, .122), .062, 1.34
CAP_COLOR = (.88, .88, .86)
MASS_KG = .523  # 500 mL tea + about 21 g PET bottle and 2 g cap
BODY_TOP_M = .135  # the square body ends where the shoulder narrows (half width 29 mm at 135 mm)
NECK_RADIUS_M = .021  # neck 21 mm, cap 20 mm


def ring_radius(theta, half, corner):
    """Distance from the axis to a rounded-square boundary along direction theta (bisection)."""
    d = np.array([np.cos(theta), np.sin(theta)])
    inner = half - corner
    lo, hi = 0., 2.*half
    for _ in range(50):
        r = .5*(lo+hi)
        q = np.maximum(np.abs(r*d)-inner, 0.)
        lo, hi = (r, hi) if np.linalg.norm(q) < corner else (lo, r)
    return .5*(lo+hi)


def lathe(profile, segments):
    """Closed mesh (points, faces) through rounded-square rings, with flat end caps."""
    thetas = np.linspace(0., 2.*np.pi, segments, endpoint=False)
    rings = [np.array([[ring_radius(t, w, c)*np.cos(t), ring_radius(t, w, c)*np.sin(t), z] for t in thetas])/1000.
             for z, w, c in profile]
    points = np.vstack(rings + [[[0., 0., profile[0][0]/1000.]], [[0., 0., profile[-1][0]/1000.]]])
    faces, n = [], segments
    for i in range(len(rings)-1):
        for k in range(n):
            a, b = i*n+k, i*n+(k+1) % n
            faces.append((a, b, b+n, a+n))
    bottom, top = len(rings)*n, len(rings)*n+1
    faces += [(bottom, (k+1) % n, k) for k in range(n)]
    last = (len(rings)-1)*n
    faces += [(top, last+k, last+(k+1) % n) for k in range(n)]
    return points, faces


def vertex_normals(points, faces):
    normals = np.zeros_like(points)
    for f in faces:
        p = points[list(f)]
        normals[list(f)] += np.cross(p[1]-p[0], p[2]-p[0])
    return normals/np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def define_mesh(stage, path, points, faces, smooth=True):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if smooth:
        mesh.CreateNormalsAttr([Gf.Vec3f(*v) for v in vertex_normals(points, faces)])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    return mesh


def material(stage, path, color, roughness, opacity=1.):
    look = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    if opacity < 1.:
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return look


def liquid_material(stage, path):
    look = material(stage, path, LIQUID_COLOR, 0., .6)  # preview fallback for non-RTX viewers
    mdl = UsdShade.Shader.Define(stage, path+'/mdl')
    mdl.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'), 'mdl')
    mdl.SetSourceAssetSubIdentifier('OmniGlass', 'mdl')
    mdl.CreateInput('glass_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*LIQUID_COLOR))
    mdl.CreateInput('depth', Sdf.ValueTypeNames.Float).Set(LIQUID_DEPTH_M)
    mdl.CreateInput('glass_ior', Sdf.ValueTypeNames.Float).Set(LIQUID_IOR)
    mdl.CreateInput('frosting_roughness', Sdf.ValueTypeNames.Float).Set(0.)
    mdl.CreateInput('thin_walled', Sdf.ValueTypeNames.Bool).Set(False)
    look.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(), 'out')
    return look


def build():
    path = HERE/f'{NAME}.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, f'/{NAME}')
    stage.SetDefaultPrim(root.GetPrim())
    liquid_look = liquid_material(stage, f'/{NAME}/materials/tea')
    cap_look = material(stage, f'/{NAME}/materials/cap', CAP_COLOR, .35)
    liquid = define_mesh(stage, f'/{NAME}/visual/liquid', *lathe(LIQUID, 96))
    UsdShade.MaterialBindingAPI.Apply(liquid.GetPrim()).Bind(liquid_look)
    # RTPT shadow rays stop at refractive geometry unless this is set (see assets/GAUSSIAN_SCENES.md section 8).
    liquid.GetPrim().CreateAttribute('primvars:enableFastRefractionShadow', Sdf.ValueTypeNames.Bool).Set(True)
    cap = define_mesh(stage, f'/{NAME}/visual/cap', *lathe(CAP, 48))
    UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(cap_look)
    body = UsdGeom.Cube.Define(stage, f'/{NAME}/physics/collision_body')
    body.CreateSizeAttr(1.)
    body.AddTranslateOp().Set(Gf.Vec3d(0., 0., BODY_TOP_M/2))
    body.AddScaleOp().Set(Gf.Vec3f(.064, .064, BODY_TOP_M))
    top_m = CAP[-1][0]/1000.
    neck = UsdGeom.Capsule.Define(stage, f'/{NAME}/physics/collision_neck')
    neck.CreateAxisAttr(UsdGeom.Tokens.z)
    neck.CreateRadiusAttr(NECK_RADIUS_M)
    neck.CreateHeightAttr(top_m - BODY_TOP_M - 2*NECK_RADIUS_M)  # cylinder part; the caps reach 135 and 204 mm
    neck.AddTranslateOp().Set(Gf.Vec3d(0., 0., (BODY_TOP_M + top_m)/2))
    for shape in (body, neck):
        shape.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(MASS_KG)
    size = np.array([.064, .064, .183])  # the liquid fills to 183 mm and carries nearly all the mass
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., .088))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(MASS_KG*(size[[1, 0, 0]]**2+size[[2, 2, 1]]**2)/12)))
    stage.GetRootLayer().Save()
    report = {'usd': str(path.relative_to(HERE.parents[3])), 'height_m': CAP[-1][0]/1000., 'body_width_m': .064,
              'fill_height_m': LIQUID[-1][0]/1000., 'liquid_volume_m3': None,
              'collision': {'body_box_m': [.064, .064, BODY_TOP_M], 'neck_capsule_radius_m': NECK_RADIUS_M,
                            'neck_capsule_z_m': [BODY_TOP_M, top_m]},
              'mass_kg': MASS_KG}
    pts, faces = lathe(LIQUID, 96)
    tri = [(f[0], f[i], f[i+1]) for f in faces for i in range(1, len(f)-1)]
    report['liquid_volume_m3'] = float(abs(sum(np.dot(pts[a], np.cross(pts[b], pts[c])) for a, b, c in tri))/6.)
    (HERE/'build_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    build()
