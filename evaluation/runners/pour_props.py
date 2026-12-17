"""Debug glass and water-droplet props for the cuRobo pour trial (roa_curobo_pick.py --pour).

The glass is a free rigid body: a cylinder base plus box staves for the wall (MuJoCo collides
convex shapes only, so an open cup needs a composite), with a transparent group-1 mesh for
rendering. Water is a pool of small free spheres parked on a hidden ledge outside the room;
the pour stage moves one to the bottle mouth whenever the tilt-dependent flow releases it.
This approximates liquid as rigid droplets; it is not a fluid simulation.
"""
from pathlib import Path

import numpy as np

GLASS_INNER_R, GLASS_WALL, GLASS_HEIGHT, GLASS_BASE = .032, .004, .11, .016
GLASS_STAVES = 20
DROPLET_R = .005  # water density: 0.52 g per droplet (geom mass is ignored by the Newton importer)
PARK_ORIGIN, PARK_SPACING = np.array([-6., -6., .5]), .03


def _write_obj(path, vertices, faces):
    lines = [f'v {x:.6f} {y:.6f} {z:.6f}' for x, y, z in vertices]
    lines += [f'f {a + 1} {b + 1} {c + 1}' for a, b, c in faces]
    Path(path).write_text('\n'.join(lines) + '\n')


def _glass_mesh(n=48):
    """Closed thick-walled open cup, glass body frame at the base centre."""
    ro, ri = GLASS_INNER_R + GLASS_WALL, GLASS_INNER_R
    a = np.linspace(0, 2*np.pi, n, endpoint=False)
    ring = lambda r, z: [(r*np.cos(t), r*np.sin(t), z) for t in a]
    v = ring(ro, 0.) + ring(ro, GLASS_HEIGHT) + ring(ri, GLASS_HEIGHT) + ring(ri, GLASS_BASE)
    v += [(0., 0., 0.), (0., 0., GLASS_BASE)]
    f = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(3):  # outer wall, rim, inner wall
            f += [(k*n + i, k*n + j, (k + 1)*n + j), (k*n + i, (k + 1)*n + j, (k + 1)*n + i)]
        f += [(4*n, j, i), (4*n + 1, 3*n + i, 3*n + j)]  # bottom, inner floor
    return v, f


def _sphere_mesh(r, subdivisions=2):
    t = (1 + 5**.5)/2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float)/np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        cache, out = {}, []
        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = v[a] + v[b]
                v.append(m/np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = out
    return [tuple(r*p) for p in v], f


def park_position(i):
    return PARK_ORIGIN + PARK_SPACING*np.array([i % 10, i//10, 0.])


def write_pour_props(directory, glass_xy, table_z, droplets=100):
    """Write pour_props.xml (+ meshes) with the glass resting on the table at glass_xy."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write_obj(directory/'glass.obj', *_glass_mesh())
    _write_obj(directory/'droplet.obj', *_sphere_mesh(DROPLET_R))
    rs = GLASS_INNER_R + GLASS_WALL/2
    half_chord = rs*np.tan(np.pi/GLASS_STAVES) + GLASS_WALL/2
    staves = []
    for k in range(GLASS_STAVES):
        t = 2*np.pi*k/GLASS_STAVES
        staves.append(f'<geom type="box" size="{GLASS_WALL/2} {half_chord:.5f} {(GLASS_HEIGHT - GLASS_BASE)/2}" '
                      f'pos="{rs*np.cos(t):.5f} {rs*np.sin(t):.5f} {(GLASS_HEIGHT + GLASS_BASE)/2}" '
                      f'euler="0 0 {t:.6f}" density="2500"/>')
    nl = '\n        '
    bodies = [f'''<body name="pour_glass" pos="{glass_xy[0]} {glass_xy[1]} {table_z + .0005}">
      <freejoint name="pour_glass_free"/>
      <geom type="cylinder" size="{GLASS_INNER_R + GLASS_WALL} {GLASS_BASE/2}" pos="0 0 {GLASS_BASE/2}" density="2500"/>
        {nl.join(staves)}
      <geom type="mesh" mesh="glass" group="1" contype="0" conaffinity="0" density="0" material="glass"/>
    </body>''']
    for i in range(droplets):
        x, y, z = park_position(i)
        bodies.append(f'''<body name="droplet_{i:03}" pos="{x:.4f} {y:.4f} {z + DROPLET_R:.4f}">
      <freejoint name="droplet_{i:03}_free"/>
      <geom type="sphere" size="{DROPLET_R}" density="1000" friction="0.1 0.005 0.0001"/>
      <geom type="mesh" mesh="droplet" group="1" contype="0" conaffinity="0" density="0" material="water"/>
    </body>''')
    ledge_center = PARK_ORIGIN + PARK_SPACING*np.array([4.5, (droplets - 1)//10/2, 0.])
    ledge_half = PARK_SPACING*np.array([6., (droplets - 1)//10/2 + 1.5, 0.]) + [0., 0., .01]
    xml = f'''<mujoco model="pour_props">
  <asset>
    <mesh name="glass" file="glass.obj"/>
    <mesh name="droplet" file="droplet.obj"/>
    <material name="glass" rgba="0.75 0.9 1.0 0.35"/>
    <material name="water" rgba="0.15 0.45 0.95 1.0"/>
  </asset>
  <worldbody>
    <geom name="droplet_park_ledge" type="box" size="{ledge_half[0]:.4f} {ledge_half[1]:.4f} {ledge_half[2]:.4f}"
          pos="{ledge_center[0]:.4f} {ledge_center[1]:.4f} {PARK_ORIGIN[2] - .01:.4f}"/>
    {(nl[:-4]).join(bodies)}
  </worldbody>
</mujoco>
'''
    path = directory/'pour_props.xml'
    path.write_text(xml)
    return path
