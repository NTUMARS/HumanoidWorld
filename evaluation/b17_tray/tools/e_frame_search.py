"""B17 E placements: the tray on an eai kitchen cabinet and the target an eai desk, both against a wall of a kosmo
room (no furniture in a walkway).

    python evaluation/b17_tray/tools/e_frame_search.py OUT.json kosmo_<id>_... ...

Start: the eai lower cabinet side_2 (0.99 x 0.61 m, top 0.785 m), the tray 0.22 m in from its front, long axis
across the robot's axis; the robot 1.5 m out on that axis facing it (B17's start). Target: the eai 75 cm desk
(1.2 x 0.75 m, top 0.75 m), front facing the room.
On the scene's collision boxes (5 cm grid):
1. start: the cabinet footprint (+3 cm) free of boxes 0.05-1.0 m; within 10 cm behind it, boxes 0.3-1.5 m along
   >= 80 % of its width within 3-30 cm (a wall or furniture face), the frame slid until 3 cm off it; the robot's area f -0.4..1.2, l -0.5..0.5 (L3 +-0.2 m inside) >= 0.10 m from boxes
   0.10-1.9 m; indoors (>= 14 of 16 rays meet a box within 8 m);
2. desk: its footprint (+3 cm) free of boxes 0.05-1.0 m, its back against a face (as 1.), the 0.6 m in front of it
   >= 0.10 m from boxes 0.10-1.9 m; 1.5-4.0 m from the robot start; a 0.6 m wide corridor from the start to 0.5 m in
   front of the desk >= 0.10 m from boxes 0.10-1.9 m.
A start is kept with its best desk (the desk centre closest to B17's: f -1.376, l +-1.41 in the robot frame).
Ranked by clearance; up to 6 per room >= 0.5 m apart.
"""
import json, math, re, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[3]
G = .05
CAB = (1.28, 1.875, -0.495, 0.495)     # f0, f1, l0, l1 in the robot frame
ROBOT = (-0.4, 1.2, -0.5, 0.5)
DESK = (-0.375, 0.375, -0.6, 0.6)      # desk frame: +f its front (out of the wall), l along it
B17_DESK = np.array([-1.376, 1.41])


def load(scene):
    text = (REPO/f'assets/scenes/project/{scene}/collision.usda').read_text()
    B = []
    for m in re.finditer(r'def Cube "(obstacle_\d+)".*?xformOp:scale = \(([^)]*)\).*?xformOp:translate = \(([^)]*)\)', text, re.S):
        s = np.array([float(v) for v in m.group(2).split(',')]); t = np.array([float(v) for v in m.group(3).split(',')])
        B.append(np.r_[t - s/2, t + s/2])
    f = re.search(r'floor_collision.*?xformOp:scale = \(([^)]*)\).*?xformOp:translate = \(([^)]*)\)', text, re.S)
    fs = np.array([float(v) for v in f.group(1).split(',')]); ft = np.array([float(v) for v in f.group(2).split(',')])
    return np.array(B), ft[:2] - fs[:2]/2, ft[:2] + fs[:2]/2


def grid(B, lo, n, z0, z1):
    occ = np.zeros(n, bool)
    for b in B[(B[:, 5] > z0) & (B[:, 2] < z1)]:
        i0, j0 = np.floor((b[:2] - lo)/G).astype(int); i1, j1 = np.ceil((b[3:5] - lo)/G).astype(int)
        occ[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)] = True
    return occ


def pts(f0, f1, l0, l1, step=G/2):
    return np.meshgrid(np.arange(f0, f1 + 1e-9, step), np.arange(l0, l1 + 1e-9, step), indexing='ij')


def sample(arr, lo, xy, yaw, f, l):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    wx = xy[:, 0, None, None] + c*f - s*l; wy = xy[:, 1, None, None] + s*f + c*l
    i = np.floor((wx - lo[0])/G).astype(int); j = np.floor((wy - lo[1])/G).astype(int)
    ok = (i >= 0) & (i < arr.shape[0]) & (j >= 0) & (j < arr.shape[1])
    return np.where(ok, arr[np.clip(i, 0, arr.shape[0] - 1), np.clip(j, 0, arr.shape[1] - 1)], arr.dtype.type(0)), ok


def slide_back(low, wall, lo, xy, yaw, rect, sign):
    """Poses whose box rect is backed (at sign*f beyond its back edge) by boxes 0.3-1.5 m along >= 80 % of its width
    within 3-30 cm, a straight face (within 8 cm), then slid towards it until 3 cm off it; the box then free of boxes
    0.05-1.0 m (+2 cm)."""
    f0, f1, l0, l1 = rect
    edge = f0 if sign < 0 else f1
    band = np.arange(.03, .30 + 1e-9, G/2)
    f, l = np.meshgrid(edge + sign*band, np.arange(l0 + .05, l1 - .05 + 1e-9, G/2), indexing='ij')
    wb = sample(wall, lo, xy, yaw, f, l)[0]
    first = np.where(wb.any(1), wb.argmax(1), 10**6)
    hit = first < 10**6
    cover = hit.mean(1)
    near = np.where(hit, first, 10**6).min(1); far = np.where(hit, first, -1).max(1)
    good = (cover >= .8) & ((far - near)*G/2 <= .08)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    xy = xy[good] + sign*(near[good]*G/2)[:, None]*np.array([c, s])
    free = ~sample(low, lo, xy, yaw, *pts(f0 - .02, f1 + .02, l0 - .02, l1 + .02))[0].any((1, 2))
    return xy[free]


def against_wall(low, wall, dist, lo, xy, yaw, rect, front_clear):
    """Desk poses (centre xy, yaw: +f out of the wall) slid flush to a face behind them, front_clear m in front of
    them >= 0.10 m from obstacles. Returns the kept xy and that clearance."""
    f0, f1, l0, l1 = rect
    xy = slide_back(low, wall, lo, xy, yaw, rect, -1)
    if not len(xy): return xy, np.zeros(0)
    d, ok = sample(dist, lo, xy, yaw, *pts(f1 + .05, f1 + front_clear, l0, l1))
    m = np.where(ok, d, 0).min((1, 2))
    return xy[m >= .10], m[m >= .10]


def indoor(ray, lo, n, p):
    hits = 0
    for k in range(16):
        a = 2*math.pi*k/16; r = np.arange(.3, 8., .05)
        i = np.floor((p[0] + r*math.cos(a) - lo[0])/G).astype(int); j = np.floor((p[1] + r*math.sin(a) - lo[1])/G).astype(int)
        ok = (i >= 0) & (i < n[0]) & (j >= 0) & (j < n[1])
        hits += bool(ray[i[ok], j[ok]].any())
    return hits >= 14


def search(scene):
    B, flo, fhi = load(scene)
    lo = flo - 1.; n = np.ceil((fhi - flo + 2.)/G).astype(int)
    low, wall, block, ray = grid(B, lo, n, .05, 1.), grid(B, lo, n, .3, 1.5), grid(B, lo, n, .10, 1.9), grid(B, lo, n, .3, 1.9)
    dist = ndimage.distance_transform_edt(~block)*G
    xs, ys = np.meshgrid(np.arange(flo[0] + .3, fhi[0] - .3, .1), np.arange(flo[1] + .3, fhi[1] - .3, .1), indexing='ij')
    xy0 = np.stack([xs.ravel(), ys.ravel()], 1)
    # desks: centre xy, facing yaw (+f out of the wall)
    desks = []
    for yaw in range(0, 360, 5):
        xy, m = against_wall(low, wall, dist, lo, xy0, yaw, DESK, .6)
        desks += [(p, yaw, mm) for p, mm in zip(xy, m)]
    print(scene, 'desk poses', len(desks), flush=True)
    if not desks: return dict(scene=scene, kosmo_id=scene.split('_')[1], valid_placements=0, placements=[])
    dxy = np.array([d[0] for d in desks])
    found = []
    for yaw in range(0, 360, 5):
        # the cabinet in the robot frame: its back at f 1.875 -> as a box facing -f (the robot): rotate the frame
        # by 180 deg about the cabinet: test the cabinet rect directly in the robot frame
        xy = slide_back(low, wall, lo, xy0, yaw, CAB, +1)
        if not len(xy): continue
        d, ok = sample(dist, lo, xy, yaw, *pts(*ROBOT))
        m = np.where(ok, d, 0).min((1, 2))
        xy, m = xy[m >= .10], m[m >= .10]
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        for p, mg in zip(xy, m):
            rel = dxy - p
            dd = np.linalg.norm(rel, axis=1)
            cand = np.where((dd >= 1.5) & (dd <= 4.0))[0]
            if not len(cand): continue
            # the desk centre in the robot frame
            fr = rel[cand] @ np.array([c, s]); lr = rel[cand] @ np.array([-s, c])
            # the desk must not be in front of the robot towards the cabinet (f > 0.5)
            cand, fr, lr = cand[fr < .5], fr[fr < .5], lr[fr < .5]
            if not len(cand): continue
            order = np.argsort(np.minimum(np.hypot(fr - B17_DESK[0], lr - B17_DESK[1]), np.hypot(fr - B17_DESK[0], lr + B17_DESK[1])))
            best = None
            for k in order[:40]:
                q, dyaw, dm = desks[cand[k]]
                a = q + np.array([math.cos(math.radians(dyaw)), math.sin(math.radians(dyaw))])*(DESK[1] + .5)
                v = a - p; L = float(np.linalg.norm(v))
                if L < .2: continue
                u = v/L; w = np.array([-u[1], u[0]])
                cor = np.array([p + u*t + w*o for t in np.arange(0, L, .05) for o in np.arange(-.3, .31, .05)])
                i = np.floor((cor[:, 0] - lo[0])/G).astype(int); j = np.floor((cor[:, 1] - lo[1])/G).astype(int)
                if (dist[i, j] < .10).any():
                    continue
                best = (q, dyaw, dm); break
            if best is None or not indoor(ray, lo, n, p):
                continue
            q, dyaw, dm = best
            found.append(dict(robot_xy_m=[round(float(p[0]), 3), round(float(p[1]), 3)], yaw_deg=yaw,
                              desk_xy_m=[round(float(q[0]), 3), round(float(q[1]), 3)], desk_facing_deg=dyaw,
                              margin_m=round(float(min(mg, dm)), 3)))
    found.sort(key=lambda p: -p['margin_m'])
    keep = []
    for p in found:
        if all(math.dist(p['robot_xy_m'], q['robot_xy_m']) >= .5 for q in keep): keep.append(p)
        if len(keep) == 6: break
    return dict(scene=scene, kosmo_id=scene.split('_')[1], valid_placements=len(found), placements=keep)


if __name__ == '__main__':
    out = dict(doc=__doc__, rooms=[])
    for scene in sys.argv[2:]:
        r = search(scene)
        print(scene, r['valid_placements'], r['placements'][:2], flush=True)
        out['rooms'].append(r)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
