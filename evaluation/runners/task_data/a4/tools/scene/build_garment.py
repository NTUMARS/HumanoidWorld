"""build_garment.py: the portable physics file of one hanging EKRAR garment for the v2 garment loader
(src/humanoid_newton/engine/home_soft/garment.py), built ONCE from task b7's cloth prototype.

    PYTHONPATH=src:evaluation/runners .venv_sim/bin/python evaluation/runners/task_data/a4/tools/scene/build_garment.py [--garment GreenLinen]

What it takes from b7 (evaluation/runners/eai_cloth_runtime.py, the recipe of the green v2 data: 600 coarse vertices, the
package's linen material with the measured mass, relax_top_free): the garment package's fine mesh gathered to
the coarse physics mesh (garment_coarse), the settled hang on the stand's hook (load_cloths: swing_off_stand, then
settle_hang on the coarse mesh), the per-triangle and per-edge materials (add_cloths/_materials: the stiffened
gathered top), the hook's branch, the top vertices the hook carries (pins and hook bunch), the stand's tube capsules
and its exact mesh round the hook. Everything is written in the STAND INSTANCE's frame (the stand placed at the
origin, unrotated), so the loader maps it with the task's stand instance pose only.

Production code never imports the garment package's Python or debug/: it reads this file. Output:
assets/objects/project/sharpa90_laundry_garment_001/<garment>.npz and asset.json.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO/'evaluation/runners'))
sys.path.insert(0, str(REPO/'src'))
OUT = REPO/'assets/objects/project/sharpa90_laundry_garment_001'
STAND_ASSET = 'object:project:eai_ekrar_hanging_clothes_001'
STAND_ADAPTER = 'assets/objects/project/eai_ekrar_hanging_clothes_001/EKRAR_clothes_rigid.usda'
# b7's green v2 recipe (evaluation/runners/task_data/clothes_to_hamper/tools/expert_r2s/flags_r2s.txt, expert_green_v1/extra_flags.txt):
# the cloth options that shape the start hang and the materials
B7_OPTIONS = dict(coarse_vertices=600, iterations=12, relax_top_free=True, hand_hulls=True, depenetrate_faces=True,
                  grip_pin=True, hold_closure=.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--garment', default='GreenLinen', choices=('GreenLinen', 'BlackLinen'))
    args = parser.parse_args()
    import newton
    import eai_cloth_runtime as ecr
    # the stand at the origin, unrotated; the hamper (b7's other prop, required by the prototype) 8 m away
    definition = dict(instances=[
        dict(name=ecr.STAND, asset_id=STAND_ASSET, adapter_usd=STAND_ADAPTER, position_m=[0., 0., 0.],
             rotation_deg=[0., 0., 0.]),
        dict(name=ecr.HAMPER, asset_id=ecr.HAMPER_ASSET, position_m=[8., 8., 0.], rotation_deg=[0., 0., 0.])])
    cloths = ecr.load_cloths(definition, friction=1., **B7_OPTIONS)
    builder = newton.ModelBuilder()
    ecr.add_cloths(builder, cloths)
    k = [g.name for g in cloths.garments].index(args.garment)
    g, c = cloths.garments[k], cloths.coarse[k]
    start, stop = cloths.ranges[k]
    tri0, tri1 = cloths.tri_ranges[k]
    edge0, edge1 = cloths.edge_ranges[k]
    n = stop - start
    faces = np.asarray(builder.tri_indices[tri0:tri1], np.int32) - start
    assert np.array_equal(faces, c.faces), 'the builder reordered the garment triangles'
    edges = np.asarray(builder.edge_indices[edge0:edge1], np.int32)
    edges = np.where(edges >= 0, edges - start, -1)
    first, body_props, body_rest = cloths.body_bending[k]
    assert first == edge0 and len(body_props) >= edge1 - edge0
    hook = cloths.hooks[k]
    capsules = ecr.stand_capsules(cloths)  # the stand's tubes without the garments' own hook branches
    mesh_faces = cloths.stand_faces[ecr.near_hooks(cloths, cloths.stand_vertices[cloths.stand_faces].mean(1), ecr.HOOK_CLEAR_M)]
    used, inverse = np.unique(mesh_faces, return_inverse=True)
    cfg = cloths.cfg
    mass = float(cloths.garment_mass_kg.get(g.name, cfg['mass_kg']))
    data = dict(
        name=np.array(g.name), mass_kg=np.array(mass),
        rest=cloths.to_world(c.coarse(g.v)).astype(np.float32),              # add_cloth_mesh's rest shape
        start=np.asarray(cloths.start_positions[k], np.float32)[:n],        # the settled hang
        faces=faces, edges=edges,
        tri_materials=np.asarray(builder.tri_materials[tri0:tri1], np.float32),
        edge_bending=np.asarray(builder.edge_bending_properties[edge0:edge1], np.float32),
        edge_rest_angle=np.asarray(builder.edge_rest_angle[edge0:edge1], np.float32),
        body_edge_bending=np.asarray(body_props[:edge1 - edge0], np.float32),      # before the top was stiffened
        body_edge_rest_angle=np.asarray(body_rest[:edge1 - edge0], np.float32),
        pins=np.asarray(cloths.pins[k], np.int32) - start, bunch=np.asarray(cloths.bunch[k], np.int32) - start,
        hook_start=np.asarray(hook['start'], np.float32), hook_end=np.asarray(hook['end'], np.float32),
        hook_radius_m=np.array(float(hook['radius_m'])),
        capsule_a=np.array([a for a, _, _ in capsules], np.float32),
        capsule_b=np.array([b for _, b, _ in capsules], np.float32),
        capsule_radius_m=np.array([r for _, _, r in capsules], np.float32),
        hook_mesh_vertices=cloths.stand_vertices[used].astype(np.float32),
        hook_mesh_faces=inverse.reshape(-1, 3).astype(np.int32),
        cfg=np.array(json.dumps({key: cfg[key] for key in (
            'tri_ke', 'tri_ka', 'tri_kd', 'edge_ke', 'edge_kd', 'particle_radius_m', 'contact_stiffness',
            'contact_damping', 'self_contact_gap_m', 'self_contact_margin_m', 'air_drag_rate_per_s',
            'friction_velocity_regularization_m_s')})))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f'{g.name}.npz'
    np.savez_compressed(path, **data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta_path = OUT/'asset.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else dict(
        id='object:project:sharpa90_laundry_garment_001', type='object',
        source=('Derived by evaluation/runners/task_data/a4/tools/scene/build_garment.py from the EKRAR garment package '
                '(assets/bundles/user/ekrar_hanging_clothes_v7) through task b7\'s cloth prototype '
                '(evaluation/runners/eai_cloth_runtime.py load_cloths / add_cloths, the green v2 recipe).'),
        status='local derived physics file; not in assets/distribution.json', units=dict(length='metre', mass='kilogram'),
        frame='the EKRAR stand instance (object:project:eai_ekrar_hanging_clothes_001 placed at the origin, unrotated)',
        garments={},
        limitations=[
            'The package\'s scan is 12-18 cm wide where the real shirt is 35-40 cm (b7 green v2 notes): lifted, the garment looks long and thin.',
            'Material values are the package\'s (linen, assumed, not measured) with the owner\'s measured mass.',
            'The hang is b7\'s coarse settle on the stand; the garment does not hang by contact (see the loader\'s hook rail).'])
    meta['garments'][g.name] = dict(file=path.name, sha256=digest, vertices=int(n), triangles=int(len(faces)),
                                    bending_edges=int(len(edges)), mass_kg=mass, top_vertices=int(len(data['pins'])),
                                    hook_bunch_vertices=int(len(data['bunch'])), stand_capsules=int(len(capsules)),
                                    options=B7_OPTIONS)
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    z = data['start'][:, 2]
    print(f'{path}: {n} vertices, {len(faces)} triangles, {len(edges)} bending edges, mass {mass} kg; hang z '
          f'{z.min():.3f}..{z.max():.3f} m; pins {len(data["pins"])}, bunch {len(data["bunch"])}; hook '
          f'{np.round(data["hook_start"], 3).tolist()} -> {np.round(data["hook_end"], 3).tolist()}; {len(capsules)} tube '
          f'capsules; sha256 {digest[:12]}')


if __name__ == '__main__':
    main()
