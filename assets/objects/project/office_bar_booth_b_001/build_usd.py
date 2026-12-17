"""Build the office break bar's booth B furniture (scene office_break_bar_001): the marble-top pedestal table and the
two upholstered bench seats, as clean visual meshes that replace their blurred Gaussian splats.

Visual only: no rigid body, no colliders. The scene's scan collision boxes stay the physics (table top 0.751 m, seats
0.435 m), so the tray task's tuned contact is unchanged; the meshes are fitted to those surfaces.

Frame: the table's own frame (origin on the floor under the table's centre, +X along its long axis towards the
window, +Y across). Measured on the scan's collision mesh (2026-11-25, office_break_bar_001): table top x -0.66..0.67,
y -0.35..0.35, collision top 0.751 m; seats y +-0.40..+-0.95, x -0.67..1.09, top 0.435 m; the backs at |y| ~0.95-1.01
(kept as splats). Placed by the task layout at (1.878, 0.928) yaw 33.4 deg.

Appearance from the scan's views: a white marble top with grey veins (ambientCG Marble012, CC0), a white metal column
and square foot, olive green fabric seats (Poly Haven rough_linen, CC0, tinted) on a tan laminate plinth.

Retired 2026-11-26 (owner: the drawn furniture does not match the scan around it): booth B now shows a copy of its
neighbour booth C's Gaussians (evaluation/runners/task_data/tray_carry/tools/bar_booth_splat_cleanup.py). RETIRED keeps the asset (the
production-1 recordings of tray_carry_bar list it as a fixed object) with its meshes authored invisible.

    .venv_sim/bin/python assets/objects/project/office_bar_booth_b_001/build_usd.py
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
OUTPUT = ASSET_DIR/'office_bar_booth_b.usdc'
RETIRED = True  # meshes invisible: booth B is shown by booth C's copied Gaussians

TOP = dict(x=(-0.66, 0.67), y=(-0.35, 0.35), z=(0.723, 0.751))
COLUMN = dict(r=0.035, z=(0.015, 0.723))
FOOT = dict(half=0.21, z=(0., 0.015))
SEAT_X = (-0.67, 1.09)
SEAT_Y = (0.40, 0.95)
PLINTH_TOP, SEAT_TOP = 0.345, 0.435
PLINTH_INSET = 0.03  # the plinth sits back from the cushion's front edge

TEXTURES = {  # key: (source, file in textures/)
    'marble_diff': (ROOT/'assets/materials/ambientcg/Marble012/Marble012_1K-JPG_Color.jpg', 'marble012_color_1k.jpg'),
    'marble_rough': (ROOT/'assets/materials/ambientcg/Marble012/Marble012_1K-JPG_Roughness.jpg', 'marble012_roughness_1k.jpg'),
    'linen_diff': (ROOT/'assets/materials/polyhaven/rough_linen/rough_linen_diff_1k.jpg', 'rough_linen_diff_1k.jpg'),
    'linen_rough': (ROOT/'assets/materials/polyhaven/rough_linen/rough_linen_rough_1k.jpg', 'rough_linen_rough_1k.jpg'),
}
LOOKS = {  # name: (diffuse texture key or None, tint/colour, roughness texture key or constant, metallic, metres per tile)
    # albedos held low: the scene's dome light (intensity 1000) lights meshes far above the splats' baked radiance;
    # matched by eye to the scanned olive back panels and tan frame in the booth camera (first preview: neon seats)
    'marble': ('marble_diff', (0.78, 0.78, 0.80), 'marble_rough', 0., 0.9),
    'white_metal': (None, (0.62, 0.62, 0.61), 0.35, 0.6, 1.),
    'olive_fabric': ('linen_diff', (0.36, 0.42, 0.12), 'linen_rough', 0., 0.35),
    'tan_laminate': (None, (0.50, 0.38, 0.28), 0.55, 0., 1.),
}


def box(lo, hi, tile):
    """Closed box: (points, face vertex counts, indices, faceVarying uvs) with planar uvs in metres/tile."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
         [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]]
    faces = [(4, 5, 6, 7, 'z'), (0, 3, 2, 1, 'z'), (0, 1, 5, 4, 'y'), (2, 3, 7, 6, 'y'), (1, 2, 6, 5, 'x'),
             (3, 0, 4, 7, 'x')]
    pts, idx, uvs = np.array(c), [], []
    for a, b, cc, d, axis in faces:
        for k in (a, b, cc, d):
            p = pts[k]
            u, v = {'z': (p[0], p[1]), 'y': (p[0], p[2]), 'x': (p[1], p[2])}[axis]
            uvs.append((u/tile, v/tile))
        idx += [a, b, cc, d]
    return pts, [4]*6, idx, np.array(uvs)


def cylinder(r, z0, z1, tile, n=32):
    a = np.linspace(0, 2*np.pi, n, endpoint=False)
    ring = np.c_[r*np.cos(a), r*np.sin(a)]
    pts = np.vstack([np.c_[ring, np.full(n, z0)], np.c_[ring, np.full(n, z1)], [[0, 0, z0], [0, 0, z1]]])
    counts, idx, uvs = [], [], []
    for i in range(n):
        j = (i + 1) % n
        counts.append(4); idx += [i, j, n + j, n + i]
        uvs += [(i/n*2*np.pi*r/tile, z0/tile), (j/n*2*np.pi*r/tile, z0/tile), (j/n*2*np.pi*r/tile, z1/tile),
                (i/n*2*np.pi*r/tile, z1/tile)]
        counts.append(3); idx += [n + i, n + j, 2*n + 1]; uvs += [(0, 0)]*3
        counts.append(3); idx += [j, i, 2*n]; uvs += [(0, 0)]*3
    return pts, counts, idx, np.array(uvs)


def parts():
    out = {'top': ('marble', box((TOP['x'][0], TOP['y'][0], TOP['z'][0]), (TOP['x'][1], TOP['y'][1], TOP['z'][1]),
                                 LOOKS['marble'][4])),
           'column': ('white_metal', cylinder(COLUMN['r'], *COLUMN['z'], 1.)),
           'foot': ('white_metal', box((-FOOT['half'], -FOOT['half'], FOOT['z'][0]), (FOOT['half'], FOOT['half'],
                                                                                         FOOT['z'][1]), 1.))}
    for side, s in (('left', 1.), ('right', -1.)):
        y_in, y_out = s*SEAT_Y[0], s*SEAT_Y[1]
        lo_y, hi_y = min(y_in, y_out), max(y_in, y_out)
        p_lo_y = lo_y + (PLINTH_INSET if s > 0 else 0.)
        p_hi_y = hi_y - (PLINTH_INSET if s < 0 else 0.)
        out[f'plinth_{side}'] = ('tan_laminate', box((SEAT_X[0] + PLINTH_INSET, p_lo_y, 0.), (SEAT_X[1], p_hi_y,
                                                                                            PLINTH_TOP), 1.))
        out[f'cushion_{side}'] = ('olive_fabric', box((SEAT_X[0], lo_y, PLINTH_TOP), (SEAT_X[1], hi_y, SEAT_TOP),
                                                      LOOKS['olive_fabric'][4]))
    return out


def fingerprint(path):
    return dict(path=Path(path).resolve().relative_to(ROOT).as_posix(),
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def build(output=OUTPUT):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    tex_dir = ASSET_DIR/'textures'
    tex_dir.mkdir(exist_ok=True)
    for src, name in TEXTURES.values():
        if src.is_file():
            shutil.copyfile(src, tex_dir/name)
        elif not (tex_dir/name).is_file():
            raise FileNotFoundError(src)
    output = Path(output)
    if output.exists():
        output.unlink()
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/BoothB')
    stage.SetDefaultPrim(root.GetPrim())
    # the loader takes one rigid body per prop; as a task fixed object it is welded to the world. No colliders.
    from pxr import UsdPhysics
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(20.)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., .4))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(2., 2., 2.))
    looks = {}
    for name, (diff, colour, rough, metallic, _) in LOOKS.items():
        look = UsdShade.Material.Define(stage, f'/BoothB/Looks/{name}')
        surf = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('surface'))
        surf.CreateIdAttr('UsdPreviewSurface')
        surf.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(metallic))
        reader = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('uv'))
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)

        def texture(key, space, scale, out):
            tex = UsdShade.Shader.Define(stage, look.GetPath().AppendChild(key))
            tex.CreateIdAttr('UsdUVTexture')
            tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f'textures/{TEXTURES[key][1]}'))
            tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(space)
            for w in ('wrapS', 'wrapT'):
                tex.CreateInput(w, Sdf.ValueTypeNames.Token).Set('repeat')
            tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
            tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
            tex.CreateOutput(out, Sdf.ValueTypeNames.Float if out == 'r' else Sdf.ValueTypeNames.Float3)
            return tex

        if diff:
            t = texture(diff, 'sRGB', (*colour, 1.), 'rgb')
            surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(), 'rgb')
        else:
            surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
        if isinstance(rough, str):
            t = texture(rough, 'raw', (1., 1., 1., 1.), 'r')
            surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(t.ConnectableAPI(), 'r')
        else:
            surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(rough))
        look.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), 'surface')
        looks[name] = look
    report = {}
    for name, (look, (pts, counts, idx, uvs)) in parts().items():
        mesh = UsdGeom.Mesh.Define(stage, f'/BoothB/visual/{name}')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in idx]))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())]))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                UsdGeom.Tokens.faceVarying).Set(
            Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uvs, np.float32)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks[look])
        report[name] = dict(look=look, bounds=[pts.min(0).round(4).tolist(), pts.max(0).round(4).tolist()])
    if RETIRED:
        UsdGeom.Imageable(stage.GetPrimAtPath('/BoothB/visual')).MakeInvisible()
    stage.GetRootLayer().Save()
    report = dict(output=fingerprint(output), parts=report,
                  textures={k: fingerprint(ASSET_DIR/'textures'/v[1]) for k, v in TEXTURES.items()})
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    print(json.dumps(build(), indent=1)[:1500])
