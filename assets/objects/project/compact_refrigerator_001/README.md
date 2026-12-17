# Compact refrigerator 001

Project-authored refrigerator for the `home_001` scene. Its base is anchored and
its passive revolute joint is preserved.

- SI metres, Z-up, closed front +Y; 1.30 m high, 0.54 m cabinet width.
- Single 0.50 × 1.20 m door, 0–95° hinge limit; tested travel only 0–63°.
- Vertical 0.22 m handle at Z=1.02 m; approximately 64 mm clear finger gap.
- Base 32 kg; door 3 kg. Explicit approximate diagonal inertias, uniform-panel
  approximation for the door. No seal, latch, magnets, or refrigeration model.
- Separate visible boxes and 14 eight-vertex convex colliders (168 triangles).
  Identical box-primitive colliders produced unstable CPU contacts in this scene;
  the convex version passed the bounded fixture.
- CPU and CUDA Newton/MuJoCo fixtures passed.

Editable source: `evaluation/runners/build_compact_refrigerator.py` (development only).
Production loads the generated USD without importing debug modules. Rebuilding
requires updating the scene reference hash and both asset/scene manifests.

No vendor geometry or texture is included in this asset.
