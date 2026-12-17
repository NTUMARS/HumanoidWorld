# IKEA TILLREDA microwave (USD)

## Opening

Extract everything and open `microwave.usda` (door closed) or `microwave_open.usda` (90-degree open reference pose).
Metres, Z up. Both poses share one full mesh and texture set, with no decimation, texture compression or look changes.

Includes the cavity, round glass turntable, two door hooks with their latch holes, knobs, door glass and perforated
metal mesh. Material version `glass_transmission_optics_fixed_20261023`. The glass references the renderer's
`OmniGlass.mdl`, which OVRTX/Omniverse must provide; other viewers may show different materials. No environment light
is included; use the receiving scene's lighting.

Raw captures, reference photos, videos, check renders, the B3 room, the Blender project and the software environment are
not included. `asset/textures/` holds required material textures; keep it with the USD.

## Newton physics

`asset/microwave_physics.usda` has the door mass, a fixed cabinet anchor and a revolute joint about Z. The spring cam
latch, virtual-hand push force, release button and damping are implemented in `microwave_dynamics.py`; opening the USD
alone does not give mouse interaction. Parameters are tunable reference values and the hinge depth is not fully
measured.

Needs Newton 1.5.1, Warp, NumPy and USD Python. With this folder on the Python path:

```python
from load_physics import load
stage, physics = load(device='cpu')
physics.command_close()          # push the door with the original virtual-hand force limit
physics.advance(1 / 60)          # advance every frame
physics.press_release_button()  # release the latch
matrix = physics.matrix()       # local transform for pivot_path in asset_info.json
```

The viewer should keep writing `physics.matrix()` to the door node. For mouse rays call `pick` and `start_drag`, pass
the angle projected onto the hinge path to `set_drag_target`, and call `stop_drag` on release.
`microwave_interaction.py` keeps the original Newton ViewerRTX adapter for reference; the original B3 viewer and its
camera/render setup are not included.
