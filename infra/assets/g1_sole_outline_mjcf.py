"""Offline asset operation: the registered G1 + INSPIRE MJCF with collision spheres along the visible sole outline.

The stock MJCF collides each foot through four 5 mm spheres (x -0.05..0.12 m in the ankle roll link) while the foot
mesh, a sole plate, reaches x -0.066..0.142 m, y +-0.038 m at z -0.035 m: the toe 2.2 cm and the heel 1.1 cm beyond
the spheres. A thin plate (the pedal bin's 4.5 cm pedal standing 3.1 cm out of the bin front) passed between the
stock spheres under the visible foot, and every press against the bin front left the toe 17-22 mm inside the wall
(b3 prototype, evaluation/runners/eai_b3_walk_chain.py --foot-collision outline: 0.2-4.6 mm with the outline).
This adds seven spheres per foot on that outline (front pair, toe corners, toe tip, heel pair); nothing else changes
(joints, masses, the visual meshes). Registered as robot:g1 inspire_controller_mjcf_sole_outline; tasks select it
through a physics profile (configs/eai_fridge_pico_collection_sole_outline.json). It matches the
real foot, so it is used for b6 first and the other tasks follow later.

    PYTHONPATH=src .venv_sim/bin/python infra/assets/g1_sole_outline_mjcf.py
"""
import hashlib
import json
import os
from pathlib import Path

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file

OUTPUT_DIR = REPO_ROOT/'assets/robots/g1/collision'
SPHERE_RADIUS_M = .005
SOLE_OUTLINE_SPHERES = (  # ankle roll link frame, m
    (.137, .02, -.03), (.137, -.02, -.03),  # the mesh's front edge
    (.130, .027, -.03), (.130, -.027, -.03),  # toe corners
    (.137, 0., -.022),  # toe tip's upper edge (leads at a toe-down touch)
    (-.061, .012, -.03), (-.061, -.012, -.03),  # the mesh's rear edge
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    source = asset_file('robot:g1', 'inspire_controller_mjcf')
    text = source.read_text()
    if text.count('meshdir="meshes"') != 1:
        raise ValueError('expected one meshdir="meshes" in the source MJCF')
    output = OUTPUT_DIR/source.name.replace('.xml', '_sole_outline.xml')
    output.parent.mkdir(parents=True, exist_ok=True)
    text = text.replace('meshdir="meshes"', f'meshdir="{os.path.relpath(source.parent/"meshes", output.parent)}"')
    for side in ('left', 'right'):
        start = text.index(f'<body name="{side}_ankle_roll_link"')
        end = text.index('</body>', start)
        if '<body' in text[start + 5:end]:
            raise ValueError(f'{side}_ankle_roll_link has child bodies')
        indent = text[text.rindex('\n', 0, end) + 1:end]
        extra = ''.join(f'{indent}  <geom size="{SPHERE_RADIUS_M}" pos="{x} {y} {z}" rgba="0.2 0.2 0.2 1" />\n'
                        for x, y, z in SOLE_OUTLINE_SPHERES)
        text = text[:end].rstrip(' ') + extra + indent + text[end:]
    output.write_text(text)
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(output))
    stock = mujoco.MjModel.from_xml_path(str(source))
    if (model.njnt, model.nbody, model.nu) != (stock.njnt, stock.nbody, stock.nu) or \
            model.ngeom != stock.ngeom + 2*len(SOLE_OUTLINE_SPHERES):
        raise ValueError('the variant must differ from the source by the sole spheres only')
    report = dict(asset_field='inspire_controller_mjcf_sole_outline',
                  output=dict(path=str(output.relative_to(REPO_ROOT)), sha256=_sha256(output)),
                  source=dict(path=str(source.relative_to(REPO_ROOT)), sha256=_sha256(source)),
                  sphere_radius_m=SPHERE_RADIUS_M, spheres_per_foot=[list(s) for s in SOLE_OUTLINE_SPHERES],
                  checks=dict(joints=model.njnt, bodies=model.nbody, actuators=model.nu,
                              geoms_added=model.ngeom - stock.ngeom))
    (OUTPUT_DIR/'sole_outline_provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
