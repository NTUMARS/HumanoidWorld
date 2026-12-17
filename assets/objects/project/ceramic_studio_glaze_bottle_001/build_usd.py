"""Author the Ceramic Studio glaze bottle and its screw cap as two Newton rigid bodies (USD).

H2 + Sharpa bottle-cap task (owner request 2026-11-04): the robot lifts the bottle with a left fist (power) grasp and
unscrews the cap with the right hand's five fingers. Both
parts are procedural. Owner decisions 2026-11-04: an opaque body (no transparent PET) and a cap that is clearly
distinguishable from it.

Shape: a 350 mL wide-mouth HDPE studio bottle (glaze or slip container) sized to the Sharpa hand (fingers about 105 mm
from the MCP joint, palm 62 mm wide): body 66 mm across and 100 mm straight, shoulder to a 44 mm neck with a support
ring, a 43 mm threaded finish, and a 48 mm ribbed cap (the right claw radius validated on the 48 mm bulb glass).
Colours: deep teal matte body with a cream label band (the band shows the bottle's own rotation), orange cap with a
white tick on its top (shows the cap's turn in the video).

Physics:

* bottle: three convex colliders (foot and lower bulge, grip waist, upper bulge with shoulder and support ring) ending
  1 mm below the seated cap, so the seated cap never overlaps them; the finish under the cap has no collider. 0.2 kg
  (partly filled), centre of mass low in the body.
* cap: one 24-sided prism (circumscribed), 15 g with a shell inertia. The thread itself is the task-owned virtual
  screw coupling (``humanoid_newton.engine.screw_coupling``, part = cap, receptacle = bottle), not geometry.
* Contact as the bulb glass (rubber pad on smooth plastic): friction 1.0, condim 4 with torsional friction, solref
  0.004 s, solimp 0.99/0.999, priority 1 (contact model of 2026-11-03).

Frames: bottle origin = bottom centre, +Z up the axis; cap origin = bottom centre of the skirt, +Z up the axis. The
seated cap origin is ``CAP_SEAT_MM`` above the bottle origin.

Variants (``VARIANTS``) share the foot, the grip waist, the shoulder, the finish and the cap, and differ in the straight
upper body: ``001`` (350 mL, 2026-11-04) and ``002`` (500 mL, the left fist grips further below the
cap). The fist cannot sit lower on the bottle (its pinky is 8 mm above the tabletop), so 002 adds 40 mm between the grip
waist and the shoulder: the fist's index finger (100 mm up the bottle) is 52 mm below the cap instead of 12 mm, room
for the right hand's fingertips under the skirt. 002 carries its label on the upper body, above the fist. The thread
turns of each variant are recorded here; the task config's screw coupling owns them.

Looks (``LOOKS``, display only): ``teal`` is the original colouring above (bottles 001/002, cap 001). ``sage`` (owner
2026-11-08: the teal/orange bottle looked out of place in Ceramic Studio) is bottle ``003`` = 002's geometry and physics
with a sage-green body and a printed label texture, and cap ``002`` = cap 001 in charcoal. A look changes materials, the
label band's UVs and its texture only, so recorded runs re-render with it (physics prims identical).

    PYTHONPATH=src .venv_sim/bin/python assets/objects/project/ceramic_studio_glaze_bottle_001/build_usd.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CAP_DIR = HERE.parent / 'ceramic_studio_glaze_bottle_cap_001'
CAP_OUTPUT = CAP_DIR / 'glaze_bottle_cap.usda'

# Bottle profile (z, radius) in mm: rounded foot, straight body, shoulder, support ring, finish to the mouth. The cap
# radius sets the neck: five Sharpa fingertips (about 18 mm wide) could not share a 48 mm cap's skirt (cap claw scan,
# 2026-11-04), so the finish is sized from ``CAP_RADIUS_MM``.
BODY_RADIUS_MM = 33.
BODY_TOP_MM = 100.
CAP_RADIUS_MM, CAP_HEIGHT_MM, CAP_RIBS = 30., 20., 60
FINISH_RADIUS_MM = CAP_RADIUS_MM - 2.5
NECK_RADIUS_MM = FINISH_RADIUS_MM + .5
RING_RADIUS_MM = CAP_RADIUS_MM - .5
SHOULDER_TOP_MM = 114.
RING_Z_MM = (114.5, 117.)
MOUTH_MM = 134.

# upper_extra_mm: straight body added between the grip waist and the shoulder; thread_turns: turns from seated to free
# (the task's screw coupling owns the thread); label: band on the grip waist or on the upper body; hollow (visual only,
# the open bottle shows an empty mouth): a blow-moulded shell with an open finish, a rounded lip and
# the external thread. The colliders, mass and inertia are the same either way. look: the ``LOOKS`` entry (colours and
# label print, display only); cap: the ``CAPS`` entry the bottle pairs with.
VARIANTS = {
    '001': dict(upper_extra_mm=0., thread_turns=1., label='waist', nominal_ml=350, look='teal', cap='001'),
    # 002 thread: 0.15 turn since 2026-11-05 late night (two finger cycles; was half a turn). Metadata only: the task
    # config's screw coupling owns the thread and no mesh depends on it.
    '002': dict(upper_extra_mm=40., thread_turns=.15, label='upper', nominal_ml=500, hollow=True, look='teal', cap='001'),
    # 003 (the teal/orange bottle looked out of place in Ceramic Studio): 002's geometry and physics
    # with the sage look; only materials, the label UVs and its print texture differ.
    '003': dict(upper_extra_mm=40., thread_turns=.15, label='upper', nominal_ml=500, hollow=True, look='sage', cap='002'),
}
VARIANT = '001'
# Caps (``ceramic_studio_glaze_bottle_cap_<name>``): one geometry, a look each.
CAPS = {'001': 'teal', '002': 'sage'}


# Moulded grip waist (2026-11-04): the fist sits in a 61 mm waist between 66 mm bulges, so a downward push on the cap
# bears on the index finger instead of sliding the bottle through a friction-only grip (probes 09-15: 1-2 cm slips).
WAIST_RADIUS_MM = 30.5
LOWER_BULGE_MM = (4., 14.)
WAIST_Z_MM = (20., 88.)
UPPER_BULGE_MM = (94., BODY_TOP_MM)


def shoulder_profile():
    return [(BODY_TOP_MM + 3. * k, BODY_RADIUS_MM - (BODY_RADIUS_MM - NECK_RADIUS_MM) * (1. - np.cos(np.pi * k / 4.67)) / 2.)
            for k in (1, 2, 3, 4)]


def taper(z0, r0, z1, r1, steps=4):
    """Smooth (cosine) radius transition between two rings, end points excluded."""
    return [(z0 + (z1 - z0) * k / steps, r0 + (r1 - r0) * (1. - np.cos(np.pi * k / steps)) / 2.) for k in range(1, steps)]


def body_profile():
    """(z, r) of the bottle surface: foot, lower bulge, grip waist, upper bulge, shoulder (100-114 mm), neck."""
    R, W = BODY_RADIUS_MM, WAIST_RADIUS_MM
    return ([(0., R - 4.), (.6, R - 2.), (2., R - .5), (LOWER_BULGE_MM[0], R), (LOWER_BULGE_MM[1], R)]
            + taper(LOWER_BULGE_MM[1], R, WAIST_Z_MM[0], W) + [(WAIST_Z_MM[0], W), (WAIST_Z_MM[1], W)]
            + taper(WAIST_Z_MM[1], W, UPPER_BULGE_MM[0], R) + [(UPPER_BULGE_MM[0], R), (BODY_TOP_MM, R)]
            + shoulder_profile()
            + [(SHOULDER_TOP_MM, NECK_RADIUS_MM), (RING_Z_MM[0], NECK_RADIUS_MM), (RING_Z_MM[0] + .3, RING_RADIUS_MM),
               (RING_Z_MM[1] - .3, RING_RADIUS_MM), (RING_Z_MM[1], NECK_RADIUS_MM), (RING_Z_MM[1] + .5, FINISH_RADIUS_MM),
               (MOUTH_MM - .8, FINISH_RADIUS_MM), (MOUTH_MM, FINISH_RADIUS_MM - 1.), (MOUTH_MM, FINISH_RADIUS_MM - 3.5)])


LABEL_Z_MM = (30., 78.)
LABEL_RADIUS_MM = WAIST_RADIUS_MM + .4
# Cap: ribbed skirt, seated with its skirt bottom 1.5 mm above the support ring.
CAP_SEAT_MM = 118.5
CAP_TOP_THICKNESS_MM = 2.
COLLIDER_TOP_MM = CAP_SEAT_MM - 1.  # the bottle collider ends 1 mm below the seated cap
THREAD_TURNS, THREAD_LEAD_MM = 1., 3.5

# Visual shells (an unscrewed bottle shows an empty mouth, the cap is hollow). Visual meshes only:
# the convex colliders, masses and inertias above are unchanged, so the simulation is the same.
WALL_MM, BOTTOM_WALL_MM = 1.4, 2.2           # blow-moulded HDPE body
FINISH_BORE_MM = FINISH_RADIUS_MM - 2.2      # inner bore of the finish (2.2 mm wall)
CAP_WALL_MM, CAP_PLATE_MM, LINER_MM = 1.2, 2.5, 2.0
CAP_INNER_RADIUS_MM = CAP_RADIUS_MM - CAP_WALL_MM
# Two-start thread, each start 200 deg (drawn for the half-turn thread; the task thread is 0.15 turn since 2026-11-05
# late night, hidden under the cap while it is on), the coupling's lead per turn. Ridge
# centres above the cap seat: the bottle's 6.0 mm, the cap's 1.6 mm lower (it sits under the bottle's ridge).
THREAD_STARTS, THREAD_SPAN_DEG = 2, 200.
BOTTLE_THREAD_Z_MM, CAP_THREAD_Z_MM = 6.0, 4.4
LINER_COLOR = (.95, .94, .90)


def bottle_dir(name: str) -> Path:
    return HERE.parent / f'ceramic_studio_glaze_bottle_{name}'


def set_variant(name: str):
    """Set the module geometry to bottle variant ``name`` (the 001 values above shifted by its upper body)."""
    global VARIANT, BODY_TOP_MM, SHOULDER_TOP_MM, RING_Z_MM, MOUTH_MM, UPPER_BULGE_MM, LABEL_Z_MM, LABEL_RADIUS_MM
    global CAP_SEAT_MM, COLLIDER_TOP_MM, THREAD_TURNS
    variant, VARIANT = VARIANTS[name], name
    extra = variant['upper_extra_mm']
    BODY_TOP_MM, SHOULDER_TOP_MM, MOUTH_MM = 100. + extra, 114. + extra, 134. + extra
    RING_Z_MM = (114.5 + extra, 117. + extra)
    UPPER_BULGE_MM = (94., BODY_TOP_MM)
    if variant['label'] == 'waist':
        LABEL_Z_MM, LABEL_RADIUS_MM = (30., 78.), WAIST_RADIUS_MM + .4
    else:
        LABEL_Z_MM, LABEL_RADIUS_MM = (UPPER_BULGE_MM[0] + 6., BODY_TOP_MM - 6.), BODY_RADIUS_MM + .4
    CAP_SEAT_MM = 118.5 + extra
    COLLIDER_TOP_MM = CAP_SEAT_MM - 1.
    THREAD_TURNS = variant['thread_turns']

BODY_COLOR, BODY_ROUGHNESS = (.055, .27, .29), .55       # deep teal, satin HDPE
LABEL_COLOR = (.90, .86, .76)                             # cream label band
CAP_COLOR, CAP_ROUGHNESS = (.93, .38, .07), .45           # orange polypropylene
TICK_COLOR = (.97, .97, .95)


def srgb(hex_rgb: str) -> tuple:
    """sRGB hex -> linear RGB (UsdPreviewSurface constant colours are linear)."""
    c = np.array([int(hex_rgb[i:i + 2], 16) for i in (1, 3, 5)], float) / 255.
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return tuple(round(float(v), 4) for v in c)


# Looks (display only). teal: the original colours (bottles 001/002, cap 001). sage (picked from four
# candidates rendered on recorded episodes in Ceramic Studio, evaluation/runners/task_data/h2_unscrew_bottle_cap/look_previews_20261108):
# sage-green satin body, charcoal cap with a pale tick, a printed cream label (texture on the label band; fictitious
# studio-supply print). ``print`` holds the label's paper/ink colours (sRGB) and text.
LOOKS = {
    'teal': dict(body=(BODY_COLOR, BODY_ROUGHNESS), label=(LABEL_COLOR, .7), cap=(CAP_COLOR, CAP_ROUGHNESS),
                 tick=TICK_COLOR),
    'sage': dict(body=(srgb('#6f7f63'), .45), label=(srgb('#ece4d2'), .8), cap=(srgb('#2a2a28'), .6),
                 tick=srgb('#d8d2c4'),
                 print=dict(paper='#ece4d2', ink='#2f3a2c', accent='#a65a3a', brand='CERAMIC STUDIO SUPPLY',
                            name='Celadon', sub='STONEWARE GLAZE  ·  CONE 6', volume='500 mL  ·  17 fl oz')),
}
LABEL_TEXTURE = 'label.png'
LABEL_WIDTH_PX = 2400
LABEL_ARC_DEG = (20., 340.)          # the band's arc, open 40 deg at +X (see build_bottle)
LABEL_PANELS_DEG = (90., 270.)       # printed panels face +Y (the robot's head camera) and -Y (the third-person camera)
LABEL_FONTS = dict(serif='/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf',
                   serif_italic='/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf',
                   sans_bold='/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf',
                   sans='/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf')


def label_print(look: dict, output: Path) -> dict:
    """Write the label texture of ``look`` (u along the band's arc, v up the band) to ``output``."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    spec = look['print']
    arc_mm = np.radians(LABEL_ARC_DEG[1] - LABEL_ARC_DEG[0]) * LABEL_RADIUS_MM
    w = LABEL_WIDTH_PX
    h = int(round(w * (LABEL_Z_MM[1] - LABEL_Z_MM[0]) / arc_mm))

    def font(name, size):
        return ImageFont.truetype(LABEL_FONTS[name], size)

    def centered(draw, cx, y, text, f, fill, spacing=0):
        if not spacing:
            draw.text((cx - draw.textlength(text, font=f) / 2, y), text, font=f, fill=fill)
            return
        widths = [draw.textlength(ch, font=f) for ch in text]
        x = cx - (sum(widths) + spacing * (len(text) - 1)) / 2
        for ch, cw in zip(text, widths):
            draw.text((x, y), ch, font=f, fill=fill)
            x += cw + spacing

    # Paper with a faint blurred grain.
    grain = (np.random.default_rng(7).normal(0., 6., (h, w)) + 128.).clip(0, 255).astype(np.uint8)
    grain = np.asarray(Image.fromarray(grain).filter(ImageFilter.GaussianBlur(1.2)), np.float32) - 128.
    paper = np.asarray(Image.new('RGB', (w, h), spec['paper']), np.float32) + grain[..., None] * .6
    image = Image.fromarray(paper.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    ink, accent = spec['ink'], spec['accent']
    for y in (22, h - 28):                                   # accent rules along the band's edges
        draw.rectangle((0, y, w, y + 5), fill=accent)
    long_name = len(spec['name']) >= 9
    for az in LABEL_PANELS_DEG:
        cx = (az - LABEL_ARC_DEG[0]) / (LABEL_ARC_DEG[1] - LABEL_ARC_DEG[0]) * w
        centered(draw, cx, 52, spec['brand'], font('sans_bold', 34), ink, spacing=7)
        draw.line((cx - 330, 108, cx + 330, 108), fill=ink, width=2)
        centered(draw, cx, 132 if long_name else 118, spec['name'], font('serif', 104 if long_name else 128), ink)
        draw.line((cx - 330, 300, cx + 330, 300), fill=ink, width=2)
        centered(draw, cx, 316, spec['sub'], font('sans', 32), ink, spacing=4)
        centered(draw, cx, 360, spec['volume'], font('serif_italic', 30), accent)
    for cx in (.5 * w, 0., w):                               # fine-print blocks between the panels
        for row in range(7):
            draw.line((cx - 160, 80 + row * 30, cx - 160 + 320 - (row % 3) * 40, 80 + row * 30), fill=ink, width=5)
    bars, x = np.random.default_rng(3), .5 * w - 120          # barcode on the side
    for k in range(60):
        bw = int(bars.integers(2, 7))
        if k % 2 == 0:
            draw.rectangle((x, 300, x + bw, 380), fill=ink)
        x += bw + 2
    image.save(output)
    return dict(fingerprint(output), resolution_px=[w, h], fonts=sorted(LABEL_FONTS.values()))

BOTTLE_MASS_KG = .2
BOTTLE_COM_M = (0., 0., .045)
CAP_MASS_KG = .015
FRICTION = 1.
TORSIONAL_FRICTION_M = .01
CONDIM = 4
SOLREF = (.004, 1.)
SOLIMP = (.99, .999, .001, .5, 2.)
PRIORITY = 1


def fingerprint(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size)


def lathe(profile_mm, segments: int, radius_scale=None, caps: bool = True):
    """Surface of revolution (points m, quad/tri faces) through ``profile_mm`` [(z, r)], capped at both ends unless
    ``caps`` is false (a profile that starts and ends on the axis is closed by itself). ``radius_scale(theta)``
    modulates the radius (cap ribs)."""
    thetas = np.linspace(0., 2. * np.pi, segments, endpoint=False)
    scale = np.ones(segments) if radius_scale is None else np.array([radius_scale(t) for t in thetas])
    rings = [np.c_[r * scale * np.cos(thetas), r * scale * np.sin(thetas), np.full(segments, z)] / 1000.
             for z, r in profile_mm]
    points = np.vstack(rings + [[[0., 0., profile_mm[0][0] / 1000.]], [[0., 0., profile_mm[-1][0] / 1000.]]])
    n, faces = segments, []
    for i in range(len(rings) - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            faces.append((a, b, b + n, a + n))
    if not caps:
        return points[:len(rings) * n], faces
    bottom, top, last = len(rings) * n, len(rings) * n + 1, (len(rings) - 1) * n
    faces += [(bottom, (k + 1) % n, k) for k in range(n)]
    faces += [(top, last + k, last + (k + 1) % n) for k in range(n)]
    return points, faces


def helical_ridge(r_base, r_crest, z0, theta0_deg, span_deg, half_base=.75, half_crest=.3, runout_deg=25.):
    """Thread ridge (points m, quad faces) along a right-hand helix of ``THREAD_LEAD_MM`` per turn: a trapezoid
    section from the wall (``r_base``, inside it) to the crest (``r_crest``, outward or inward), mm, fading into the wall
    over ``runout_deg`` at both ends."""
    span = np.radians(span_deg)
    th = np.radians(theta0_deg) + np.linspace(0., span, max(8, int(span * 24.)) + 1)
    u = th - th[0]
    fade = np.clip(np.minimum(u, span - u) / np.radians(runout_deg), 0., 1.)
    fade = fade * fade * (3. - 2. * fade)
    points = []
    for t, f, du in zip(th, fade, u):
        zc = z0 + THREAD_LEAD_MM * du / (2. * np.pi)
        rc, hc = r_base + (r_crest - r_base) * f, half_base + (half_crest - half_base) * f
        points += [(r * np.cos(t), r * np.sin(t), z) for r, z in ((r_base, zc - half_base), (rc, zc - hc), (rc, zc + hc),
                                                                     (r_base, zc + half_base))]
    points = np.asarray(points) / 1000.
    faces = [(4 * i + j, 4 * i + j + 1, 4 * i + j + 5, 4 * i + j + 4) for i in range(len(th) - 1) for j in range(3)]
    # Outward-facing: the crest face of the middle section points away from the wall.
    i = (len(th) - 1) // 2
    a, b, c = points[4 * i + 1], points[4 * i + 2], points[4 * i + 6]
    radial = np.r_[np.cos(th[i]), np.sin(th[i]), 0.] * np.sign(r_crest - r_base)
    if np.cross(b - a, c - a) @ radial < 0.:
        faces = [f[::-1] for f in faces]
    return points, faces


def merge_meshes(parts):
    """One (points, faces) from several."""
    points, faces, offset = [], [], 0
    for pts, fcs in parts:
        points.append(np.asarray(pts))
        faces += [tuple(int(k) + offset for k in f) for f in fcs]
        offset += len(pts)
    return np.vstack(points), faces


def thread_starts(r_base, r_crest, z0):
    """The ``THREAD_STARTS`` ridges of one part (start k turned k/THREAD_STARTS of a turn)."""
    return merge_meshes([helical_ridge(r_base, r_crest, z0, 360. * k / THREAD_STARTS, THREAD_SPAN_DEG)
                         for k in range(THREAD_STARTS)])


def hollow_body_path():
    """(z, r) path of the hollow bottle from the bottom centre up the outside, over a rounded lip and down the inside
    (``WALL_MM`` body wall, the finish bore, ``BOTTOM_WALL_MM`` base) to the inner bottom centre."""
    outer = body_profile()[:-2]                               # up to (MOUTH - 0.8, FINISH_RADIUS)
    f, b = FINISH_RADIUS_MM, FINISH_BORE_MM
    lip = [(MOUTH_MM - .3, f - .15), (MOUTH_MM, f - .7), (MOUTH_MM, b + .5), (MOUTH_MM - .3, b + .1), (MOUTH_MM - .8, b)]
    inner = [(SHOULDER_TOP_MM - .5, b)]
    shoulder = [(BODY_TOP_MM, BODY_RADIUS_MM)] + shoulder_profile() + [(SHOULDER_TOP_MM, NECK_RADIUS_MM)]
    inner += [(z - 1., max(r - WALL_MM, b)) for z, r in reversed(shoulder)]
    inner += [(z, r - WALL_MM) for z, r in reversed(body_profile()) if 4. <= z < BODY_TOP_MM - 1.]
    inner += [(3., BODY_RADIUS_MM - WALL_MM - 1.), (BOTTOM_WALL_MM, BODY_RADIUS_MM - WALL_MM - 3.5), (BOTTOM_WALL_MM, 0.)]
    return [(0., 0.)] + outer + lip + inner


def box(center_mm, size_mm):
    """Axis-aligned box mesh (points m, quad faces)."""
    c, h = np.asarray(center_mm, float) / 1000., np.asarray(size_mm, float) / 2000.
    corners = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float) * h + c
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return corners, faces


def define_mesh(stage, path, points, faces, look, smooth=True):
    from pxr import Gf, UsdGeom, UsdShade
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if smooth:
        normals = np.zeros_like(points)
        for f in faces:
            p = points[list(f)]
            normals[list(f)] += np.cross(p[1] - p[0], p[2] - p[0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-12)
        mesh.CreateNormalsAttr([Gf.Vec3f(*map(float, v)) for v in normals])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    return mesh


def visual_material(stage, path, color, roughness):
    from pxr import Gf, Sdf, UsdShade
    look = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return look


def texture_input(stage, look, file: str):
    """Drive ``look``'s diffuse colour by the sRGB texture ``file`` (relative to the layer) over the ``st`` primvar."""
    from pxr import Sdf, UsdShade
    path = str(look.GetPath())
    reader = UsdShade.Shader.Define(stage, path + '/uv')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, path + '/print')
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(file)
    texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('clamp')
    texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('clamp')
    texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    UsdShade.Shader(stage.GetPrimAtPath(path + '/surface')).GetInput('diffuseColor').ConnectToSource(
        texture.ConnectableAPI(), 'rgb')


def physics_material(stage, path):
    from pxr import Sdf, UsdPhysics, UsdShade
    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION)
    api.CreateDynamicFrictionAttr(FRICTION)
    api.CreateRestitutionAttr(0.)
    material.GetPrim().CreateAttribute('newton:torsionalFriction', Sdf.ValueTypeNames.Float).Set(TORSIONAL_FRICTION_M)
    return material


def prism(radius_m, z0_m, z1_m, sides=24):
    """Points of a prism circumscribing the circle of ``radius_m``."""
    angles = np.linspace(0., 2. * np.pi, sides, endpoint=False)
    r = radius_m / np.cos(np.pi / sides)
    ring = np.c_[r * np.cos(angles), r * np.sin(angles)]
    return np.vstack([np.c_[ring, np.full(sides, z0_m)], np.c_[ring, np.full(sides, z1_m)]])


def hull(points):
    """Outward-oriented triangle hull of a point set."""
    from scipy.spatial import ConvexHull
    result = ConvexHull(points)
    faces = result.simplices.copy()
    tri = points[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = np.einsum('ij,ij->i', normals, result.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    used, inverse = np.unique(faces, return_inverse=True)
    return points[used], inverse.reshape(-1, 3).astype(np.int32)


def collider(stage, path, points, material) -> dict:
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
    vertices, faces = hull(np.asarray(points, float))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    prim = mesh.GetPrim()
    prim.CreateAttribute('newton:maxHullVertices', Sdf.ValueTypeNames.Int).Set(len(vertices))
    for name in ('newton:contactGap', 'newton:contactMargin'):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(0.)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose='physics')
    prim.CreateAttribute('mjc:condim', Sdf.ValueTypeNames.Int).Set(CONDIM)
    prim.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*SOLREF))
    prim.CreateAttribute('mjc:solimp', Sdf.ValueTypeNames.FloatArray).Set(list(SOLIMP))
    prim.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int).Set(PRIORITY)
    return dict(path=path, vertices=len(vertices), triangles=len(faces),
                bounds_m=[vertices.min(0).round(5).tolist(), vertices.max(0).round(5).tolist()])


def new_stage(path: Path, root: str):
    from pxr import Usd, UsdGeom
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    stage.SetDefaultPrim(prim)
    return stage, prim


def rigid(prim, mass_kg, com_m, inertia):
    from pxr import Gf, UsdPhysics
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(float(mass_kg))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com_m)))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))


def build_bottle(output: Path) -> dict:
    stage, root = new_stage(output, '/GlazeBottle')
    r, h = BODY_RADIUS_MM / 1000., (MOUTH_MM - 24.) / 1000.
    inertia = (BOTTLE_MASS_KG * (3 * r * r + h * h) / 12.,) * 2 + (BOTTLE_MASS_KG * r * r / 2.,)
    rigid(root, BOTTLE_MASS_KG, BOTTLE_COM_M, inertia)
    look = LOOKS[VARIANTS[VARIANT]['look']]
    body_look = visual_material(stage, '/GlazeBottle/materials/body', *look['body'])
    label_look = visual_material(stage, '/GlazeBottle/materials/label', *look['label'])
    printed = None
    if 'print' in look:
        printed = label_print(look, output.parent / LABEL_TEXTURE)
        texture_input(stage, label_look, './' + LABEL_TEXTURE)
    if VARIANTS[VARIANT].get('hollow'):
        define_mesh(stage, '/GlazeBottle/visual/body', *lathe(hollow_body_path(), 96, caps=False), body_look)
        define_mesh(stage, '/GlazeBottle/visual/finish_thread',
                    *thread_starts(FINISH_RADIUS_MM - .15, FINISH_RADIUS_MM + .9, CAP_SEAT_MM + BOTTLE_THREAD_Z_MM),
                    body_look)
    else:
        define_mesh(stage, '/GlazeBottle/visual/body', *lathe(body_profile(), 96), body_look)
    # Label band 0.4 mm proud of the body, open 40 deg at the back so the bottle's own turn is visible.
    band_r = LABEL_RADIUS_MM
    points, faces = [], []
    arc = np.linspace(np.radians(20.), np.radians(340.), 72)
    for z in LABEL_Z_MM:
        points += [[band_r * np.cos(a) / 1000., band_r * np.sin(a) / 1000., z / 1000.] for a in arc]
    n = len(arc)
    faces = [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)]
    label = define_mesh(stage, '/GlazeBottle/visual/label', np.asarray(points), faces, label_look)
    if printed:
        # u runs along the arc (20 -> 340 deg), v up the band: the print reads left to right from outside.
        from pxr import Gf, Sdf, UsdGeom
        u = np.tile(np.linspace(0., 1., n), len(LABEL_Z_MM))
        v = np.repeat(np.arange(len(LABEL_Z_MM)) / (len(LABEL_Z_MM) - 1.), n)
        UsdGeom.PrimvarsAPI(label).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [Gf.Vec2f(float(a), float(b)) for a, b in zip(u, v)])
    material = physics_material(stage, '/GlazeBottle/physics_materials/hdpe')
    ring_top = COLLIDER_TOP_MM / 1000.
    profile = body_profile()

    def rings(z0, z1):
        return [prism(rr / 1000., z / 1000., z / 1000.) for z, rr in profile if z0 <= z <= z1 and z > 1.]
    # Three convex pieces: the foot and lower bulge tapering into the waist, the waist cylinder, and the upper bulge with
    # the shoulder and the support ring (each profile segment is concave, so each hull follows the surface).
    lower = np.vstack([prism(r, 0., LOWER_BULGE_MM[1] / 1000.)] + rings(LOWER_BULGE_MM[1], WAIST_Z_MM[0]))
    waist = prism(WAIST_RADIUS_MM / 1000., WAIST_Z_MM[0] / 1000., WAIST_Z_MM[1] / 1000.)
    upper = np.vstack(rings(WAIST_Z_MM[1], SHOULDER_TOP_MM)
                      + [prism(max(RING_RADIUS_MM, NECK_RADIUS_MM) / 1000., RING_Z_MM[0] / 1000., ring_top)])
    colliders = [collider(stage, f'/GlazeBottle/collision/{name}', shape, material)
                 for name, shape in (('lower', lower), ('waist', waist), ('upper', upper))]
    stage.GetRootLayer().Save()
    report = dict(output=fingerprint(output), colliders=colliders, mass_kg=BOTTLE_MASS_KG,
                  center_of_mass_m=list(BOTTLE_COM_M), diagonal_inertia_kg_m2=[round(v, 8) for v in inertia],
                  frame='origin at the bottom centre, +Z up the bottle axis')
    if printed:
        report['label_texture'] = printed
    return report


def cap_dir(name: str) -> Path:
    return HERE.parent / f'ceramic_studio_glaze_bottle_cap_{name}'


def build_cap(output: Path = CAP_OUTPUT, look: str = 'teal') -> dict:
    stage, root = new_stage(output, '/GlazeBottleCap')
    r, h = CAP_RADIUS_MM / 1000., CAP_HEIGHT_MM / 1000.
    # Thin-walled shell: about m r^2 about the axis.
    inertia = (CAP_MASS_KG * (r * r / 2. + h * h / 3.),) * 2 + (CAP_MASS_KG * r * r,)
    rigid(root, CAP_MASS_KG, (0., 0., .6 * h), inertia)
    cap_look = visual_material(stage, '/GlazeBottleCap/materials/cap', *LOOKS[look]['cap'])
    tick_look = visual_material(stage, '/GlazeBottleCap/materials/tick', LOOKS[look]['tick'], .5)
    # Hollow shell (2026-11-05 night): from the inner top centre out under the top plate, down the inner skirt wall,
    # round the skirt's bottom rim, up the ribbed outside and over the top to the centre.
    top_in, r_in = CAP_HEIGHT_MM - CAP_PLATE_MM, CAP_INNER_RADIUS_MM
    skirt = [(top_in, 0.), (top_in, r_in - .6), (top_in - .6, r_in), (.8, r_in), (0., r_in + .4),
             (0., CAP_RADIUS_MM - .8), (.6, CAP_RADIUS_MM), (CAP_HEIGHT_MM - 1.5, CAP_RADIUS_MM),
             (CAP_HEIGHT_MM - .4, CAP_RADIUS_MM - .7), (CAP_HEIGHT_MM, CAP_RADIUS_MM - 1.8), (CAP_HEIGHT_MM, 0.)]
    rib_rings = [i for i, (z, r) in enumerate(skirt) if r == CAP_RADIUS_MM]

    def ribs(theta):
        return 1. + .012 * max(0., np.cos(CAP_RIBS * theta)) ** 4

    points, faces = lathe(skirt, 4 * CAP_RIBS, None, caps=False)
    # Ribs only on the straight outer skirt rings, the top edge stays round.
    seg = 4 * CAP_RIBS
    thetas = np.linspace(0., 2. * np.pi, seg, endpoint=False)
    scale = np.array([ribs(t) for t in thetas])
    for ring in rib_rings:
        points[ring * seg:(ring + 1) * seg, :2] *= scale[:, None]
    define_mesh(stage, '/GlazeBottleCap/visual/cap', points, faces, cap_look)
    define_mesh(stage, '/GlazeBottleCap/visual/thread', *thread_starts(r_in + .15, r_in - 1., CAP_THREAD_Z_MM), cap_look)
    liner_look = visual_material(stage, '/GlazeBottleCap/materials/liner', LINER_COLOR, .8)
    define_mesh(stage, '/GlazeBottleCap/visual/liner',
                *lathe([(top_in - LINER_MM, r_in - .15), (top_in - .05, r_in - .15)], 96), liner_look)
    # White tick across the top (radial, 2 mm wide) marks the cap's turn.
    define_mesh(stage, '/GlazeBottleCap/visual/tick',
                *box((CAP_RADIUS_MM * .45, 0., CAP_HEIGHT_MM + .25), (CAP_RADIUS_MM * .8, 2.5, .5)), tick_look,
                smooth=False)
    material = physics_material(stage, '/GlazeBottleCap/physics_materials/cap')
    colliders = [collider(stage, '/GlazeBottleCap/collision/cap', prism(r, .0005, h), material)]
    stage.GetRootLayer().Save()
    return dict(output=fingerprint(output), colliders=colliders, mass_kg=CAP_MASS_KG,
                center_of_mass_m=[0., 0., round(.6 * h, 5)], diagonal_inertia_kg_m2=[round(v, 10) for v in inertia],
                frame='origin at the skirt bottom centre, +Z up the cap axis')


def geometry() -> dict:
    """Registered geometry of the pair (metres), for ``asset.json`` and task code."""
    return dict(
        variant=VARIANT, nominal_ml=VARIANTS[VARIANT]['nominal_ml'],
        bottle=dict(body_radius_m=BODY_RADIUS_MM / 1000., body_straight_z_m=[.004, BODY_TOP_MM / 1000.],
                    grip_waist_radius_m=WAIST_RADIUS_MM / 1000., grip_waist_z_m=[z / 1000. for z in WAIST_Z_MM],
                    bulges_z_m=[[z / 1000. for z in LOWER_BULGE_MM], [z / 1000. for z in UPPER_BULGE_MM]],
                    shoulder_z_m=[BODY_TOP_MM / 1000., SHOULDER_TOP_MM / 1000.], neck_radius_m=NECK_RADIUS_MM / 1000.,
                    support_ring_radius_m=RING_RADIUS_MM / 1000., support_ring_z_m=[z / 1000. for z in RING_Z_MM],
                    finish_radius_m=FINISH_RADIUS_MM / 1000., mouth_height_m=MOUTH_MM / 1000.,
                    collider_top_m=COLLIDER_TOP_MM / 1000., label_z_m=[z / 1000. for z in LABEL_Z_MM],
                    **(dict(visual_shell=dict(wall_m=WALL_MM / 1000., bottom_wall_m=BOTTOM_WALL_MM / 1000.,
                                              finish_bore_radius_m=FINISH_BORE_MM / 1000.,
                                              thread=dict(starts=THREAD_STARTS, span_deg=THREAD_SPAN_DEG,
                                                          lead_m=THREAD_LEAD_MM / 1000.,
                                                          crest_radius_m=(FINISH_RADIUS_MM + .9) / 1000.)))
                       if VARIANTS[VARIANT].get('hollow') else {}),
                    volume_ml=round(np.pi * BODY_RADIUS_MM ** 2 * BODY_TOP_MM / 1000., 1)),
        cap=dict(radius_m=CAP_RADIUS_MM / 1000., height_m=CAP_HEIGHT_MM / 1000., ribs=CAP_RIBS,
                 visual_shell=dict(wall_m=CAP_WALL_MM / 1000., top_plate_m=CAP_PLATE_MM / 1000., liner_m=LINER_MM / 1000.,
                                   inner_radius_m=CAP_INNER_RADIUS_MM / 1000., thread_crest_radius_m=(CAP_INNER_RADIUS_MM - 1.) / 1000.),
                 seated_origin_height_m=CAP_SEAT_MM / 1000.,
                 top_height_seated_m=(CAP_SEAT_MM + CAP_HEIGHT_MM) / 1000.),
        thread=dict(turns_to_seat=THREAD_TURNS, lead_m=THREAD_LEAD_MM / 1000., seat_height_m=CAP_SEAT_MM / 1000.,
                    mouth_height_m=(CAP_SEAT_MM + THREAD_TURNS * THREAD_LEAD_MM) / 1000.,
                    note='cap origin heights above the bottle origin; the unscrewed cap rests at mouth_height_m'))


def look_colours(name: str) -> dict:
    look = LOOKS[name]
    colours = dict(body=look['body'][0], label=look['label'][0], cap=look['cap'][0], tick=look['tick'])
    if name != 'teal':  # the teal reports predate looks; keep them byte-identical
        colours = dict(look=name, **colours, roughness=dict(body=look['body'][1], label=look['label'][1],
                                                             cap=look['cap'][1]),
                       **({'label_print': look['print']} if 'print' in look else {}))
    return colours


def build() -> dict:
    """Every bottle variant (``ceramic_studio_glaze_bottle_<variant>``) and every cap (``..._cap_<name>``)."""
    builder = Path(__file__).resolve().relative_to(ROOT).as_posix()
    caps = {name: build_cap(cap_dir(name) / 'glaze_bottle_cap.usda', look) for name, look in CAPS.items()}
    reports, seats = {}, {name: {} for name in CAPS}
    for name in VARIANTS:
        set_variant(name)
        folder = bottle_dir(name)
        cap = VARIANTS[name]['cap']
        report = dict(builder=builder, bottle=build_bottle(folder / 'glaze_bottle.usda'), cap=caps[cap],
                      geometry=geometry(),
                      contact=dict(friction=FRICTION, torsional_friction_m=TORSIONAL_FRICTION_M, condim=CONDIM,
                                   solref=list(SOLREF), solimp=list(SOLIMP), priority=PRIORITY),
                      colours=look_colours(VARIANTS[name]['look']))
        (folder / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
        reports[name] = report
        seats[cap][f'object:project:ceramic_studio_glaze_bottle_{name}'] = report['geometry']['cap']['seated_origin_height_m']
    for name in CAPS:
        # Cap geometry as seated on its first paired bottle (cap 001: bottle 001, as before).
        set_variant(next(bottle for bottle, variant in VARIANTS.items() if variant['cap'] == name))
        report = dict(builder=builder, cap=caps[name], geometry=geometry()['cap'],
                      seated_origin_height_by_bottle_m=seats[name])
        if CAPS[name] != 'teal':
            report['colours'] = {key: value for key, value in look_colours(CAPS[name]).items()
                                 if key in ('look', 'cap', 'tick', 'roughness')}
        (cap_dir(name) / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    set_variant('001')
    return reports


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--cap-radius-mm', type=float, default=None, help='design study only: override the cap radius')
    options = parser.parse_args()
    if options.cap_radius_mm is not None:
        CAP_RADIUS_MM = options.cap_radius_mm
        FINISH_RADIUS_MM = CAP_RADIUS_MM - 2.5
        NECK_RADIUS_MM = FINISH_RADIUS_MM + .5
        RING_RADIUS_MM = CAP_RADIUS_MM - .5
    print(json.dumps(build(), indent=1))
