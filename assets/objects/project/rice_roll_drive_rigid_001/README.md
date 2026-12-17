# Wrapped rice roll: flat-base rigid variant

> The following notes document the original import. For the cleaned files
> in the G1 release, see [the release scope](../../../../THIRD_PARTY_NOTICES.md#scope-of-the-cleaned-asset-release).
> Retain all original component notices.

`object:project:rice_roll_drive_rigid_001` is the owner's 2026-10-29 selection for the microwave rice-roll task.
It derives from [the original Drive asset](../rice_roll_drive_001/README.md), preserving its identity, original
archive and native soft representation. This variant references the same visual USD; no mesh, UV, normal or
texture is copied or changed.

One free rigid body contains one convex collision mesh with **96 vertices / 188 triangles**. Fifty support planes
form a bevelled envelope around the original appearance. In the task's existing horizontal pose, local +Y forms
a 26.4 x 68.5 mm flat support patch instead of the first rounded candidate's almost point/line support. The
original 10.31 x 6.04 x 5.71 cm dimensions are retained. Source nominal mass is 0.193791 kg and friction is 0.5;
both are unmeasured assumptions. Inertia assumes a uniform-density solid hull. No pinning, motion lock or added
damping is used. Sampled collider corners and triangle centres expand up to 3.70 mm beyond the original visual
convex hull; this is a sampled approximation result, not a global error bound.

Build explicitly, with the registered original source installed:

```bash
PYTHONPATH=src .venv_sim/bin/python assets/objects/project/rice_roll_drive_rigid_001/build_usd.py
```

The converter writes `rice_roll_rigid.usdc` and `build_report.json`. Runtime loads the USD through `rigid_usd`;
it never imports the converter or generates a new robot/scene. `build_report.json` records source hashes,
support geometry, inertia and exact USD round-trip checks. Binary payloads belong in the HF asset
dataset; the converter, metadata and documentation belong in Git.

The task's [status and evidence](../../../../evaluation/runners/task_data/b1/README.md) own qualification.
Isolated 10 s CPU box-support placement/drop/push checks passed. A 0.5 N lateral push for 0.1 s at 20 mm above
the centre of mass caused 0.126 degrees maximum tilt in CPU MuJoCo, versus 41.07 degrees for the earlier rounded
hull. One Newton GPU contact check also passed: 0.044 degrees maximum tilt, 0.114 mm maximum lateral COM motion,
and subsequent settling. These asset checks do not qualify full-scene robot grasp, carrying or microwave insertion.

CC BY 4.0. Preserve the original package's component notices, including its TextureCan CC0 component.
