# eai_ikea_tillreda_microwave_001

The eai lab microwave (IKEA TILLREDA) as a fixed, hinged asset
(`articulated:project:eai_ikea_tillreda_microwave_001`).

The source package is referenced unchanged from
`assets/bundles/user/ikea_tillreda_microwave_001/teammate_package_20261023` (only its physics-free visual
layer, `asset/microwave_runtime_closed.usdc`). `build_usd.py` checks the package against its manifest and writes
`eai_ikea_tillreda_microwave_001.usda`:

| Part | Content |
| --- | --- |
| `cabinet` | the package without its door; 10 kg (estimate); boxes for the floor, ceiling, left and back walls and control section, a cylinder for the turntable |
| `door` | the package door about its hinge; 1 kg, centre of mass and inertia from the package; one slab collider |
| `door_hinge` | revolute about +z at (-0.210, -0.138, 0); 0 deg closed, -105 deg open (stop fitted to real episode 78 replays, not measured); damping 0.035 N m s/rad |

Cavity 30.6 x 31 x 20.5 cm (19.4 L), turntable top at z = 0.054. Frame: door on -y (front plane y = -0.154),
hinge on the left seen from the front.

The whites are worn rather than spotless (user, 2026-10-25): darker, warmer base colours fitted to the scanned
whites of `eai_room_fridge_001`, and a smudge mask baked into diffuse and roughness textures. The mask is
"Surface Imperfections 015" from ambientCG (CC0), kept in `textures/source/`.

```bash
PYTHONPATH=src .venv_sim/bin/python -I assets/articulated/project/eai_ikea_tillreda_microwave_001/build_usd.py
```

The door latches (user, 2026-10-25): `asset.json` declares a `cam_latch` joint behaviour
(`src/humanoid_newton/engine/joint_behaviors.py`) with the package's cam/spring reference model
(`motion/microwave_dynamics.py`, unmeasured). Closing takes a slow push of about 13 N at the door edge (static peak 12.7 N) or a swing
of about 1 m/s there; a weaker close leaves the door ajar at 2.4 deg; a latched door stays shut (2 deg under
10 N m). Probe: `evaluation/runners/eai_microwave_latch_probe.py`.

Not modelled: the release button (a latched door opens only past the 20 N m hold) and hinge Coulomb friction.
Hinge depth, masses and the latch force are not measured.
