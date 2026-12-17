"""The laundry room's plan from the scene's collision file (assets/scenes/project/sharpa90_laundry_075/collision.usda:
2.5D boxes built from the scan), for a4's generalization suite: where the floor is free (B's ranges, A2's
distractors, A3's floor region) and the plan view of the report. Wall frame (configs/scenes laundry_authoring):
origin (-5.3, -0.45), u along the washer wall, v into the room; the room's walls stand at -9.1 deg to the world axes.

    .venv_sim/bin/python evaluation/runners/task_data/a4/tools/generalization/room_plan.py            # an ASCII plan, 10 cm cells
"""
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[6]
COLLISION = REPO/'assets/scenes/project/sharpa90_laundry_075/collision.usda'
SCENE = REPO/'configs/scenes/sharpa90_laundry_075.json'


def wall_frame():
    a = json.loads(SCENE.read_text())['laundry_authoring']
    c, s = math.cos(math.radians(a['wall_deg'])), math.sin(math.radians(a['wall_deg']))
    return np.asarray(a['origin_xy_m'], float), np.array([c, s]), np.array([-s, c])


def to_uv(xy):
    origin, u, v = wall_frame()
    d = np.asarray(xy, float) - origin
    return np.stack([d @ u, d @ v], -1)


def to_world(uv):
    origin, u, v = wall_frame()
    uv = np.asarray(uv, float)
    return origin + uv[..., :1]*u + uv[..., 1:2]*v


def obstacles(min_top_m=.05):
    """[(corners (4, 2) world xy, bottom z, top z)] of the collision boxes whose top is above ``min_top_m``."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(COLLISION))
    cache = UsdGeom.XformCache()
    out = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'Cube' or 'floor' in prim.GetName():
            continue
        size = float(prim.GetAttribute('size').Get() or 1.)
        m = np.asarray(cache.GetLocalToWorldTransform(prim), float)
        c = np.array([[x, y, z, 1.] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])*[size, size, size, 1.]
        w = c @ m
        if w[:, 2].max() < min_top_m:
            continue
        low = w[np.argsort(w[:, 2])[:4], :2]
        centre = low.mean(0)
        order = np.argsort(np.arctan2(*(low - centre).T[::-1]))
        out.append((low[order], float(w[:, 2].min()), float(w[:, 2].max())))
    return out


def occupancy(u_range=(-3.2, 3.6), v_range=(-1.6, 2.6), cell=.05, min_top_m=.05, max_bottom_m=1.8):
    """(grid of obstacle cells in the wall frame, u0, v0, cell): a cell is occupied when a box covers its centre."""
    us = np.arange(u_range[0] + cell/2, u_range[1], cell)
    vs = np.arange(v_range[0] + cell/2, v_range[1], cell)
    centres = to_world(np.stack(np.meshgrid(us, vs, indexing='ij'), -1).reshape(-1, 2))
    grid = np.zeros(len(centres), bool)
    for corners, bottom, top in obstacles(min_top_m):
        if bottom > max_bottom_m:
            continue
        inside = np.ones(len(centres), bool)
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            inside &= (b[0] - a[0])*(centres[:, 1] - a[1]) - (b[1] - a[1])*(centres[:, 0] - a[0]) >= -1e-9
        grid |= inside
    return grid.reshape(len(us), len(vs)), u_range[0], v_range[0], cell


if __name__ == '__main__':
    grid, u0, v0, cell = occupancy(cell=.1)
    marks = {'R': to_uv([-5.521, -0.567]), 'K': to_uv([-7.121, 0.196])}
    print('u from', u0, 'left to right, v top = far from the washers; R robot start, K rack; # obstacle')
    for j in range(grid.shape[1] - 1, -1, -1):
        row = ''
        for i in range(grid.shape[0]):
            ch = '#' if grid[i, j] else '.'
            for name, (mu, mv) in marks.items():
                if int((mu - u0)/cell) == i and int((mv - v0)/cell) == j:
                    ch = name
            row += ch
        print(f'{v0 + (j + .5)*cell:+5.2f} {row}')
    print({k: np.round(v, 3).tolist() for k, v in marks.items()})
