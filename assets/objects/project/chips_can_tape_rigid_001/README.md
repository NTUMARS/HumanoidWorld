# Tape-wrapped chips can: convex rigid variant

`object:project:chips_can_tape_rigid_001` is the b6 (pedal-bin) waste item, derived from the owner's
[Drive chips can](../chips_can_tape_001/README.md). It references the source USD unchanged for its appearance; the
source's own rigid body and its 192 wall boxes and two end discs are switched off in the reference (API schemas
deleted, `Collision` deactivated). One free rigid body collides as one convex hull circumscribed about the source's
outer visual meshes (tape, metal base, lid rim, lid): 48 sides, bevels at 30 and 60 degrees, flat ends; 271
vertices, at most 0.012 mm outside the outermost visual point. The fixed-lid can's cavity is not modelled: nothing
enters it in the tasks, and its outside contact equals the shell's. The origin is the bottom centre (the source's is
the height midpoint).

Mass 100 g, centre of mass 20 mm below mid-height (100.5 mm above the bottom), the source's inertia and friction 0.45
are the source's assumptions, not measurements. Static tip angle about the base: 21.7 degrees (source estimate 21.8).

Build explicitly, with the registered source installed:

```bash
PYTHONPATH=src .venv_sim/bin/python assets/objects/project/chips_can_tape_rigid_001/build_usd.py
```

It writes `chips_can_rigid.usdc` and `build_report.json` (source hashes, hull, mass properties, round-trip check).
Binary payloads belong in the HF asset dataset; the builder, metadata and documentation in Git.

Isolated checks (2026-10-31, Newton 1.5.1 SolverMuJoCo CPU, impratio 50, 2 ms): standing 3 s and a 5 cm drop settle
upright (tilt at most 0.013 degrees); a 0.2 N horizontal push at the centre of mass for 0.22 s does not move it (below
the 0.44 N static friction and the tipping moment); 0.5 N tips it over. The robot grasp, carry and drop are qualified
by the task ([pedal bin](../../../articulated/project/eai_pedal_bin_001/README.md)).
