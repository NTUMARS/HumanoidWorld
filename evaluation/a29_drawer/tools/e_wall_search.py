"""a29_wall2.py OUT.json ROOM...: A29 E placements, the cabinet against a wall (kosmo_<id> scenes, collision.usda boxes).

A29 task frame (configs/tasks/a20_drawer_close.yaml in eai_room_fridge_001): the robot at (-5.45, -3.30) facing
south (yaw -90); cabinet lower_cabinets_side_1 at (-5.25, -5.1173) yaw 90.14, front y -4.81, back y -5.42,
x -5.5..-5.0. Robot frame (forward f, left l): cabinet f 1.51..2.12, l -0.05..0.45.
Kept when (5 cm grid): the cabinet box free of boxes 0.05-1.0 m (2.5 cm pad); within 10 cm behind its back, boxes
0.3-1.5 m high along >= 80 % of its width (a wall or furniture face, not open floor); within 15 cm beside it, at
least one side touches something (tucked in, not alone in the room) - reported, not required; the robot working area
f -0.35..1.49, l -0.5..0.6 >= 0.10 m from boxes 0.10-1.9 m; the frame slid back until the cabinet is 3-5 cm off the face behind it (face straight within 8 cm); indoors (rays in 16 directions, >= 14 meet a box
within 8 m). Ranked by: side touching first, then working-area clearance. Up to 10 per room >= 0.5 m apart.
"""
import json, math, re, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
CAB = (1.51, 2.12, -0.05, 0.45)
WORK = (-0.35, 1.49, -0.5, 0.6)
G = .05

def load(scene):
    text = (ROOT/f'assets/scenes/project/{scene}/collision.usda').read_text()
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
    f, l = np.meshgrid(np.arange(f0, f1 + 1e-9, step), np.arange(l0, l1 + 1e-9, step), indexing='ij')
    return f, l

def sample(occ, lo, xy, yaw, f, l):
    """occ at the robot-frame points (f, l) for every candidate xy (N, 2) at yaw: (N, *f.shape)."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    wx = xy[:, 0, None, None] + c*f - s*l; wy = xy[:, 1, None, None] + s*f + c*l
    i = np.floor((wx - lo[0])/G).astype(int); j = np.floor((wy - lo[1])/G).astype(int)
    ok = (i >= 0) & (i < occ.shape[0]) & (j >= 0) & (j < occ.shape[1])
    return np.where(ok, occ[np.clip(i, 0, occ.shape[0] - 1), np.clip(j, 0, occ.shape[1] - 1)], False), ok

out = dict(doc=__doc__, rooms=[])
for scene in sys.argv[2:]:
    B, flo, fhi = load(scene)
    lo = flo - 1.; n = np.ceil((fhi - flo + 2.)/G).astype(int)
    cab_occ, wall_occ, work_occ, ray_occ = grid(B, lo, n, .05, 1.), grid(B, lo, n, .3, 1.5), grid(B, lo, n, .10, 1.9), grid(B, lo, n, .3, 1.9)
    dist = ndimage.distance_transform_edt(~work_occ)*G
    xs, ys = np.meshgrid(np.arange(flo[0] + .3, fhi[0] - .3, .1), np.arange(flo[1] + .3, fhi[1] - .3, .1), indexing='ij')
    xy = np.stack([xs.ravel(), ys.ravel()], 1)
    cf, cl = pts(CAB[0] - .025, CAB[1] + .025, CAB[2] - .025, CAB[3] + .025)
    bf, bl = pts(CAB[1] + .03, CAB[1] + .30, CAB[2], CAB[3])
    wf, wl = pts(*WORK)
    sf1, sl1 = pts(CAB[0] + .1, CAB[1], CAB[3] + .03, CAB[3] + .15)
    sf2, sl2 = pts(CAB[0] + .1, CAB[1], CAB[2] - .15, CAB[2] - .03)
    found, stats = [], dict(cab=0, back=0, work=0, indoor=0)
    for yaw in range(0, 360, 5):
        free = ~sample(cab_occ, lo, xy, yaw, cf, cl)[0].any((1, 2))
        stats['cab'] += int(free.sum())
        cand = xy[free]
        if not len(cand): continue
        wb = sample(wall_occ, lo, cand, yaw, bf, bl)[0]           # (N, f, l)
        first = np.where(wb.any(1), wb.argmax(1), 10**6)          # first wall row per l line
        cover = (first < 10**6).mean(1)
        gap = np.where(first < 10**6, first, 0).max(1)*G/2        # the farthest line's gap beyond 3 cm
        good = (cover >= .8) & ((np.where(first < 10**6, first, 0).max(1) - np.where(first < 10**6, first, 10**6).min(1))*G/2 <= .08)
        c_, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        cand = cand[good] + (np.where(first < 10**6, first, 10**6).min(1)[good]*G/2)[:, None]*np.array([c_, s_])
        cover = cover[good]
        if len(cand): cand = cand[~sample(cab_occ, lo, cand, yaw, cf, cl)[0].any((1, 2))]; cover = cover[:len(cand)]
        stats['back'] += len(cand)
        if not len(cand): continue
        d, ok = sample(dist, lo, cand, yaw, wf, wl)
        margin = np.where(ok, d, 0).min((1, 2))
        keep = margin >= .10
        cand, cover, margin = cand[keep], cover[keep], margin[keep]
        stats['work'] += len(cand)
        side = sample(wall_occ, lo, cand, yaw, sf1, sl1)[0].any((1, 2)) | sample(wall_occ, lo, cand, yaw, sf2, sl2)[0].any((1, 2))
        for p, cv, m, sd in zip(cand, cover, margin, side):
            hits = 0
            for k in range(16):
                a = 2*math.pi*k/16; r = np.arange(.3, 8., .05)
                i = np.floor((p[0] + r*math.cos(a) - lo[0])/G).astype(int); j = np.floor((p[1] + r*math.sin(a) - lo[1])/G).astype(int)
                okr = (i >= 0) & (i < n[0]) & (j >= 0) & (j < n[1])
                hits += bool(ray_occ[i[okr], j[okr]].any())
            if hits >= 14:
                found.append(dict(robot_xy_m=[round(float(p[0]), 3), round(float(p[1]), 3)], yaw_deg=yaw,
                                  back_cover=round(float(cv), 2), side_touch=bool(sd), margin_m=round(float(m), 3)))
    stats['indoor'] = len(found)
    found.sort(key=lambda p: (not p['side_touch'], -p['margin_m']))
    keep = []
    for p in found:
        if all(math.dist(p['robot_xy_m'], q['robot_xy_m']) >= .5 for q in keep): keep.append(p)
        if len(keep) == 10: break
    print(scene, stats, 'side_touch', sum(p['side_touch'] for p in found), keep[:2], flush=True)
    out['rooms'].append(dict(scene=scene, kosmo_id=scene.split('_')[1], valid_placements=len(found), placements=keep))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
