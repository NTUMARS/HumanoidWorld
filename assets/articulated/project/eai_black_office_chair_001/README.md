# Black office chair runtime adapter

The project selected `assets/bundles/user/eai_black_office_chair_001/chair/chair.usda`
for B5 on 2026-11-01, replacing the NVIDIA `chair_wire` candidate. The source
package, meshes, textures and collision layers remain unchanged.

`office_chair.usda` references that source and adds its modelled rigid-body and
passive-joint definitions. Generate it explicitly with:

```bash
PXR_WORK_THREAD_LIMIT=1 .venv_sim/bin/python infra/assets/office_chair_adapter.py
```

The shared `articulated_usd` scene loader consumes the adapter. No source
`ChairDynamics` instance, separate solver, mouse force or extra floor runs in a
task. Source dependencies and adapter SHA-256 are in `adapter_provenance.json`.
Runtime startup never generates the asset.

The articulation contains 17 bodies, 16 passive hinges and a floating base
(22 velocity DOFs), with 42 source convex mesh parts and 10 analytic wheel
cylinders. Source masses sum to 12 kg. The seat swivel retains 18 Nm dry friction
and 25 Nm s/rad damping; caster and wheel bearings retain their source values.
The source chair's sliding friction is 0.75, with rolling length 0.0015 m and
torsional length 0.0012 m. These differ from the superseded NVIDIA materials.
The scene floor and registered G1 motor/contact settings are unchanged.
All chair parts retain external collisions; internal collisions remain disabled
as in the source assembly. These are source reference estimates, not measured
physical calibration. Newton and the source standalone MuJoCo contact mode may
produce different results; no backend change was made for this adapter.

The scan front points along +Y. `interaction.task_frame_in_grasp_body` defines a
floor-origin frame with +X forward, attached to the swivelling seat. B5 uses
that frame for measured chair heading and upper-edge geometry. Its placement
yaw -160 degrees therefore faces -70 degrees in task coordinates. All 17 chair
bodies belong to the movable target; wheel motion is not unrelated-prop motion.
Floor support is read from contacts on any chair part.

CPU evidence in `evaluation/runners/task_data/b5/20261101_black_chair_replace/` checks independent
scene composition, 52 collision shapes, positive finite inertia/mass and static
clearance from the 75 cm table at initial/target poses. This is not proof of a
robot grasp or physical push. Action trials and current limits belong to
[the B5 task specification](../../../../evaluation/tasks/g1/b5.yaml).

The payload remains local; asset distribution has not been republished.
