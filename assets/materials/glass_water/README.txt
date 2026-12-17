Glass cup + glass bottle with water / Newton asset pack

1. glass_cup/Asset.usdc: transparent glass cup with fixed wall normals and metal-stripe artefacts.
   glass_cup/Newton.usda: free rigid body, mass, friction and hollow-wall collision.
2. glass_bottle_water/Asset.usdc: glass bottle (about 2 mm wall) with the initial look of 400 mL clear amber water.
   glass_bottle_water/Newton.usda: free bottle body, grasp collision, initial water look and particle file path.
   initial_water.npz: 25,600 water particles in bottle-local coordinates; units m, velocity m/s, volume mL.
3. Preview.usda: views both assets; materials/ holds the bundled NVIDIA MDL materials and their licence.
4. run_pouring.cmd: real-time water demo. P pour, U upright, J/L tilt, R reset, Space pause.
   Or run python runtime/viewer.py --demo with an installed Newton Python (or set NEWTON_PYTHON).

load_assets.py shows how to import both free rigid containers into Newton. On Windows with USD 26.3,
PXR_WORK_THREAD_LIMIT=1 must be set before the first USD import; the example does this.

The water surface in the USD is only an initial-look preview; importing the USD does not create a fluid.
Pouring, stopping when upright and filling the cup come from the GPU PBF scripts in runtime/, not from a cache.
The containers in Newton.usda are free rigid bodies that respond to forces; the standalone pouring demo moves them
kinematically. Rigid grasp collision and fluid boundary are separate: the liquid uses the hollow source mesh in
hollow_collision_mesh.npz. Water has no rigid collider, and liquid pressure does not push back on the containers.
Material, mass and contact parameters are prototype settings.

Look: glass IOR 1.50, water IOR 1.333, amber. Metres, Z up, origin at the container bottom centre.
Cup: outer diameter about 152 mm, height 94 mm. Bottle: outer diameter about 66.5 mm, height 198.5 mm. Cup geometry
is unmodified. Rigid mass: filled bottle 0.585 kg (approximate), cup 0.5 kg.

Tested with: Windows / RTX 5070 Ti / Python 3.13 / Newton 1.6.0 / Warp 1.17.0 /
OVRTX 0.5.1.385782 / USD 26.3 / NumPy 2.5.3 / SciPy 1.18.1 / trimesh 4.12.2.
OVRTX + MDL shows real refraction; plain USD viewers show only the bundled transparent preview material.
Python, GPU drivers and software dependencies are not included. Interactive mode needs no video encoder;
--record also needs imageio-ffmpeg.

preview/ holds videos and images of grasping and pouring with the fixed glass; the robot hand model is not part
of these two assets. validation/ holds run and export validation; manifest.json lists file checksums.
The original benchmark bundle was assets/bundles/tong_bottle_water_cup.
Source archive SHA256: 3dc006f5f39abc63971bbf1ccec1f00626eac9dcb4e3a3ba9e25e46ce45ed637.
