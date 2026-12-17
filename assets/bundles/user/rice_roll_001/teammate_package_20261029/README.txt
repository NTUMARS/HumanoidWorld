Rice roll / minimal Newton run package

Usage: extract everything, then double-click launch_newton.cmd. Do not launch from inside the archive.
It reuses the locally installed Newton Python environment; Blender is not needed.
Default environment: %LOCALAPPDATA%\Newton\venv-3.13\Scripts\python.exe
If yours is elsewhere, set RICE_PYTHON to that python.exe,
or run python run_newton.py in a configured Python environment.
Python, Newton and GPU drivers are not included.
Tested with Newton 1.6.0, Warp 1.17.0, Python 3.13 and an NVIDIA CUDA GPU.
Also needs NumPy, Pillow and Pyglet/OpenGL; OVRTX is not needed for this path.

Controls (English keyboard layout):
P: press and release; R: reset and drop; Space: pause/resume; Esc: close.
Left/middle drag: rotate; right or Shift drag: pan; wheel: zoom.

Asset: 10.31 long x 6.04 wide x 5.71 cm thick; firm 120 kPa version; damping 120 Pa s.
200 Hz physics, 2 substeps per step, 12 VBD iterations.
Rice and wrapping film are simulated as one deformable body; film wrinkles are in the textures and the outer layer is
glossy. The five full-resolution textures are kept; visual and soft mesh are scaled to the new size together.
Physics parameters: asset/newton/physics.json; material parameters: asset/manifest.json.
Local X/Y are width/thickness, Z is the long axis, origin at the bottom centre; metres, kilograms, seconds.
Parameters are simulation approximations, not calibrated against real material tests.

Adding to an existing Newton scene:
add_rice_roll(builder, position=..., rotation=..., params=...) in newton_rice.py adds the tetrahedral soft body,
reading asset/newton by default. Use SolverVBD, call builder.color() after adding all soft bodies and enable full
surface rigid-soft contact. RiceScene is a complete example.
For visual skinning and materials see BakedDisplay in run_newton.py and baked_pbr_gl.py.
This is a native Newton Python soft-body asset, not a USD file you can drag in.

Files:
asset/newton: volume mesh, visual mesh, skin binding and parameters.
asset/textures: base colour, base normal/roughness, film normal/roughness.
run_newton.py and three other .py files: display, physics and material code.
Runs write validation timing records automatically; the cache is in the system temp folder.

Material sources: rice, red date and wrap textures are procedural; the film normal blends wrinkle detail from CC0
TextureCan Others0016, baked into the final textures (the source material is not needed at runtime).
Source: https://www.texturecan.com/details/244/
Licence: https://www.texturecan.com/terms/
