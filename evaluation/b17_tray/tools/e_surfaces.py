"""B17 E placements in kosmo rooms: the tray on a surface of the room's own furniture (a counter or a table), the
target another table of the same room; nothing is added but the tray, the mugs and two invisible collision slabs.

    python evaluation/b17_tray/tools/e_surfaces.py OUT.json   # the CANDIDATES below, from assets/scenes/project/*/collision.usda

Per candidate (room, start hint rectangle, target hint rectangle, height windows), on a 2.5 cm grid of the room's
collision boxes:
- a surface = the cells whose box top (boxes starting below 0.6 m) lies within 1.5 cm of the median top in the hint
  window, with nothing over them within 0.45 m; its oriented rectangle is the minimum-area rectangle of the largest
  connected part (1 deg steps);
- the tray: on the start surface's side facing the target, tray_in_m in from that side, long axis along it, centred
  on it; its footprint (0.56 x 0.38 m) must lie on surface cells; the mugs as on the base tray (+-0.09 m along it);
- the robot start: start_m out from the tray on its axis, facing it (B17's 1.5 m); clear of boxes 0.1-1.9 m within
  0.35 m, and a 0.6 m wide corridor from it to the target's nearest side clear of them (ending 0.4 m before it);
- the target: its oriented rectangle shrunk by 3 cm (the success check's table_centre / size / yaw / top);
- slabs: axis-aligned boxes 4 cm thick, top at the surface's median, inside the surface cells (the scanned tops are
  voxel steps), under the tray and over the target, so the tray rests level on both.
"""
import json, math, re, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[3]
G = .025
TRAY = (0.56, 0.38)
CANDIDATES = [
    # room, start hint (x0, x1, y0, y1), start z window, target hint, target z window
    ('kosmo_086_furnished_residence', (-1.35, -0.80, -0.30, 1.70), (.86, .91), (1.90, 3.00, -0.30, 1.15), (.74, .80)),
    ('kosmo_085_residence', (-4.10, -2.90, -2.05, -1.25), (.76, .83), (-1.75, -0.50, -3.60, -2.10), (.73, .79)),
    ('kosmo_089_residence', (-2.00, -0.95, -3.25, -2.50), (.79, .85), (-0.20, 1.25, -2.40, -0.95), (.74, .80)),
    ('kosmo_040_sofa_showroom', (-8.55, -6.65, -5.20, -2.50), (.84, .89), (-5.50, -3.30, -5.60, -4.20), (.73, .79)),
    ('kosmo_044_barbershop', (-4.00, -0.90, -2.50, 0.65), (.81, .86), (-7.90, -5.80, -0.30, 1.75), (.71, .76)),
    ('kosmo_082_furnished_residence', (-3.50, -2.00, -1.80, -0.30), (.75, .80), (-1.55, 0.45, 1.00, 2.50), (.79, .84)),
]


def boxes(scene):
    text = (REPO/f'assets/scenes/project/{scene}/collision.usda').read_text()
    out = []
    for m in re.finditer(r'def Cube "(obstacle_\d+)".*?xformOp:scale = \(([^)]*)\).*?xformOp:translate = \(([^)]*)\)', text, re.S):
        s = np.array([float(v) for v in m.group(2).split(',')]); t = np.array([float(v) for v in m.group(3).split(',')])
        out.append(np.r_[t - s/2, t + s/2])
    return np.array(out)


class Grid:
    def __init__(self, B):
        self.lo = B[:, :2].min(0) - 1.; n = np.ceil((B[:, 3:5].max(0) + 1. - self.lo)/G).astype(int)
        self.top = np.zeros(n); self.over = np.full(n, 9.); self.block = np.zeros(n, bool)
        for b in B:
            i0, j0 = np.floor((b[:2] - self.lo)/G + 1e-6).astype(int); i1, j1 = np.ceil((b[3:5] - self.lo)/G - 1e-6).astype(int)
            if b[2] < .6: self.top[i0:i1, j0:j1] = np.maximum(self.top[i0:i1, j0:j1], b[5])
            else: self.over[i0:i1, j0:j1] = np.minimum(self.over[i0:i1, j0:j1], b[2])
            if b[5] > .1 and b[2] < 1.9: self.block[i0:i1, j0:j1] = True

    def ij(self, xy):
        return np.floor((np.asarray(xy) - self.lo)/G).astype(int)

    def xy(self, ij):
        return (np.asarray(ij) + .5)*G + self.lo

    def at(self, arr, xy):
        i, j = self.ij(xy).T
        ok = (i >= 0) & (i < arr.shape[0]) & (j >= 0) & (j < arr.shape[1])
        return np.where(ok, arr[np.clip(i, 0, arr.shape[0] - 1), np.clip(j, 0, arr.shape[1] - 1)], arr.dtype.type(0))

    def surface(self, rect, zwin):
        x0, x1, y0, y1 = rect
        (i0, j0), (i1, j1) = self.ij((x0, y0)), self.ij((x1, y1))
        win = np.zeros_like(self.block); win[i0:i1 + 1, j0:j1 + 1] = True
        cand = win & (self.top >= zwin[0]) & (self.top <= zwin[1]) & (self.over - self.top > .45)
        if cand.sum() < 20: raise ValueError(f'no surface in {rect} at {zwin}')
        z = float(np.median(self.top[cand]))
        mask = cand & (np.abs(self.top - z) <= .015)
        lab, k = ndimage.label(mask)
        big = 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, k + 1))))
        mask = lab == big
        pts = self.xy(np.argwhere(mask))
        best = None
        for a in range(0, 180):
            u = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]); v = np.array([-u[1], u[0]])
            pu, pv = pts @ u, pts @ v
            area = (np.ptp(pu) + G)*(np.ptp(pv) + G)
            if best is None or area < best[0]:
                best = (area, a, (pu.min() - G/2, pu.max() + G/2), (pv.min() - G/2, pv.max() + G/2))
        _, a, (u0, u1), (v0, v1) = best
        u = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]); v = np.array([-u[1], u[0]])
        centre = u*(u0 + u1)/2 + v*(v0 + v1)/2
        return dict(z=z, mask=mask, yaw=a, u=u, v=v, centre=centre, size=(u1 - u0, v1 - v0), cells=int(mask.sum()),
                    fill=float(mask.sum()*G*G/((u1 - u0)*(v1 - v0))))


def rect_points(centre, yaw_deg, length, width, step=G/2):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    a, b = np.meshgrid(np.arange(-length/2, length/2 + 1e-9, step), np.arange(-width/2, width/2 + 1e-9, step))
    return np.stack([centre[0] + c*a.ravel() - s*b.ravel(), centre[1] + s*a.ravel() + c*b.ravel()], 1)


def slab(g, surf, name, around=None, half=None):
    """The largest axis-aligned box (about `around`, at most `half` half-extents) whose cells are all surface cells."""
    centre = np.asarray(around if around is not None else surf['centre'])
    hx, hy = half or (2., 2.)
    for shrink in np.arange(0, 2., G):
        ex, ey = max(hx - shrink, .05), max(hy - shrink*(hy/hx), .05)
        pts = rect_points(centre, 0, 2*ex, 2*ey)
        if g.at(surf['mask'], pts).all():
            return dict(name=name, position_m=[round(float(centre[0]), 4), round(float(centre[1]), 4), round(surf['z'] - .02, 4)],
                        half_extents_m=[round(ex, 3), round(ey, 3), .02], friction=1.0,
                        reason='B17 E: level top at the scanned surface median (e_surfaces.py)')
    raise ValueError(f'no slab inside {name}')


def place(scene, start_hint, start_z, target_hint, target_z, tray_in_m=.19, start_m=1.5):
    B = boxes(scene); g = Grid(B)
    s, t = g.surface(start_hint, start_z), g.surface(target_hint, target_z)
    best = None
    for k, (axis, half) in enumerate(((s['u'], s['size'][0]/2), (-s['u'], s['size'][0]/2), (s['v'], s['size'][1]/2), (-s['v'], s['size'][1]/2))):
        side_mid = s['centre'] + axis*half
        out = axis  # outward normal of that side
        tray = side_mid - out*tray_in_m
        along = math.degrees(math.atan2(out[0], -out[1]))  # long axis along the side
        foot = rect_points(tray, along, *TRAY)
        on = float(g.at(s['mask'], foot).mean())
        robot = tray + out*start_m
        yaw = math.degrees(math.atan2(-out[1], -out[0]))
        clear = not g.at(g.block, rect_points(robot, 0, .7, .7)).any()
        to_t = t['centre'] - robot; dist = float(np.linalg.norm(to_t))
        n = to_t/dist
        # the corridor: from the start to 0.4 m before the target's centre-facing side (its half diagonal)
        reach = dist - float(np.hypot(*t['size']))/2 - .4
        corridor = [robot + n*d + np.array([-n[1], n[0]])*w for d in np.arange(0, max(reach, 0), .05)
                    for w in np.arange(-.3, .31, .05)]
        path = not (len(corridor) and g.at(g.block, np.array(corridor)).any())
        facing = float(out @ (t['centre'] - s['centre'])/np.linalg.norm(t['centre'] - s['centre']))
        score = (on >= .98, clear, path, facing)
        row = dict(side=k, tray_xy=tray, tray_yaw=along, on=on, robot_xy=robot, robot_yaw=yaw, clear=clear, path=path,
                   facing=round(facing, 2), dist=round(dist, 2))
        if best is None or score > best[0]:
            best = (score, row)
    r = best[1]
    ok = r['on'] >= .98 and r['clear'] and r['path']
    tray_yaw = r['robot_yaw'] + 90.  # as the base: tray yaw = robot yaw + 90
    c, s_ = math.cos(math.radians(tray_yaw)), math.sin(math.radians(tray_yaw))
    tz = round(s['z'] + .001, 4)
    tray_xy = r['tray_xy']
    mug = lambda dx: [round(float(tray_xy[0] + c*dx), 4), round(float(tray_xy[1] + s_*dx), 4), round(tz + .011, 4)]
    layout = dict(
        robot_start=dict(position_xy_m=[round(float(v), 4) for v in r['robot_xy']], yaw_deg=round(r['robot_yaw'] % 360, 2)),
        tray=dict(position_m=[round(float(tray_xy[0]), 4), round(float(tray_xy[1]), 4), tz], yaw_deg=round(tray_yaw % 360, 2)),
        mug_a=dict(position_m=mug(-.09), yaw_deg=round((tray_yaw + 90) % 360, 2)),
        mug_b=dict(position_m=mug(.095), yaw_deg=round((tray_yaw - 90) % 360, 2)),
        table=dict(top_z_m=round(t['z'], 3), centre_xy_m=[round(float(v), 4) for v in t['centre']],
                   size_xy_m=[round(t['size'][0] - .06, 3), round(t['size'][1] - .06, 3)], yaw_deg=round(t['yaw'], 1)),
        slabs=[slab(g, s, 'b17e_start_slab', tray_xy, (.32, .32)), slab(g, t, 'b17e_target_slab')])
    report = dict(start_z=round(s['z'], 3), start_size=[round(v, 2) for v in s['size']], start_fill=round(s['fill'], 2),
                  target_z=round(t['z'], 3), target_size=[round(v, 2) for v in t['size']], target_fill=round(t['fill'], 2),
                  tray_on_surface=round(r['on'], 3), start_clear=r['clear'], path_clear=r['path'],
                  facing=r['facing'], start_to_target_m=r['dist'], ok=ok)
    return layout, report


if __name__ == '__main__':
    out = dict(doc=__doc__, rooms=[])
    for scene, sh, sz, th, tz in CANDIDATES:
        try:
            layout, report = place(scene, sh, sz, th, tz)
        except ValueError as error:
            print(scene, 'FAILED', error, flush=True); continue
        print(scene, json.dumps(report), json.dumps(layout['robot_start']), json.dumps(layout['table']), flush=True)
        out['rooms'].append(dict(scene=scene, report=report, layout=layout))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
