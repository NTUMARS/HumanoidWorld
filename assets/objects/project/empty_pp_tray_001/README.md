# Empty PP tray 001

This is a **single rigid** polypropylene tray, 370 × 290 × 22 mm and 0.30 kg.
The former flexible surface and tetrahedral files were removed from this asset.
`empty_pp_tray_001.usdc` carries the textured visual, one
`PhysicsRigidBodyAPI` body, its mass/inertia and 13 invisible box colliders for
the web, walls, grip lip and underside ribs. `empty_pp_tray_001.glb` is a
textured visual preview. `physics/empty_pp_tray_001_rigid_surface.npz` is the
watertight visual surface; `physics/material.json` records mass, inertia,
collision boxes and the trial contact parameters.

The asset ID is `object:project:empty_pp_tray_001`. From the repository root:

```bash
python assets/catalog.py --check --id object:project:empty_pp_tray_001
PYTHONPATH=src .venv_sim/bin/python -c 'from humanoid_newton.runtime.project_catalog import asset_file; print(asset_file("object:project:empty_pp_tray_001", "newton_usd"))'
```

Newton 1.5.1 can load the returned USD with
`ModelBuilder.add_usd(path, hide_collision_shapes=True)`. 
The box-finger friction of 0.8 and the wall and rib cross sections are estimates, not measured on the IKEA product.
