# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drop and drag the packaged cotton T-shirt in Newton 1.5.1.

Adapted from Newton's example_cloth_style3d.py. The compact mesh loads directly
from this asset package; the retained source USD is only needed for rebuilding.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples
import newton.usd
import newton.utils
from newton import ParticleFlags
from newton.solvers import style3d


GARMENTS = ("Female_T_Shirt",)
ASSET_ROOT = Path(__file__).resolve().parent / "source" / "style3d"
COTTON_TEXTURE = Path(__file__).resolve().with_name("cotton_weave.png")
LIGHT_TSHIRT = Path(__file__).resolve().with_name("Female_T_Shirt_light.clothmesh")
COTTON_JERSEY_DENSITY = 0.177  # kg/m²; representative measured cotton single jersey.


class Example:
    default_garment = "Female_T_Shirt"

    def __init__(self, viewer, args, garment_name=None):
        garment_name = garment_name or self.default_garment
        newton.use_coord_layout_targets = True
        # setup simulation parameters first
        self.fps = 60
        self.frame_dt = 1.0 / self.fps

        # must be an even number when using CUDA Graph
        self.sim_substeps = 8
        self.sim_time = 0.0
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.iterations = 4

        self.viewer = viewer
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverStyle3D.register_custom_attributes(builder)

        use_cloth_mesh = True
        if use_cloth_mesh:
            asset_path = ASSET_ROOT

            # Garment
            garment_usd_name = garment_name
            garment_path = asset_path / "garments" / (garment_usd_name + ".usd")
            if garment_name == "Female_T_Shirt" and LIGHT_TSHIRT.is_file():
                with np.load(LIGHT_TSHIRT) as lightweight:
                    garment_vertices = lightweight["vertices"]
                    garment_indices = lightweight["indices"]
                    garment_mesh_uv = lightweight["panel_verts"]
                    garment_mesh_uv_indices = lightweight["panel_indices"]
                    visual_uvs = lightweight["visual_uvs"]
                print(f"Lightweight T-shirt: {len(garment_vertices)} vertices, {len(garment_indices)} faces")
            else:
                if not garment_path.is_file():
                    raise FileNotFoundError(f"Missing Style3D asset: {garment_path}")
                usd_stage = Usd.Stage.Open(str(garment_path))
                usd_prim_garment = usd_stage.GetPrimAtPath(str("/Root/" + garment_usd_name + "/Root_Garment"))
                garment_mesh, garment_mesh_uv_indices = newton.usd.get_mesh(
                    usd_prim_garment,
                    load_uvs=True,
                    preserve_facevarying_uvs=True,
                    return_uv_indices=True,
                )
                garment_vertices = garment_mesh.vertices
                garment_indices = garment_mesh.indices
                garment_mesh_uv = garment_mesh.uvs * 1.0e-3

                # The GL viewer expects one UV per simulation vertex.
                vertex_ids = np.asarray(garment_indices).reshape(-1)
                uv_ids = np.asarray(garment_mesh_uv_indices).reshape(-1)
                visual_uvs = np.zeros((len(garment_vertices), 2), dtype=np.float32)
                np.add.at(visual_uvs, vertex_ids, garment_mesh_uv[uv_ids])
                uv_counts = np.bincount(vertex_ids, minlength=len(visual_uvs))
                visual_uvs /= np.maximum(uv_counts[:, None], 1)
                visual_uvs *= 8.0

            is_cotton_tshirt = garment_name == "Female_T_Shirt"
            style3d.add_cloth_mesh(
                builder,
                # Lay the shirt horizontally about half a meter above the floor.
                pos=wp.vec3(0.0, 1.2, 0.5),
                rot=wp.quat_from_axis_angle(axis=wp.vec3(1, 0, 0), angle=wp.pi),
                vel=wp.vec3(0.0, 0.0, 0.0),
                panel_verts=garment_mesh_uv.tolist(),
                panel_indices=garment_mesh_uv_indices.tolist(),
                vertices=garment_vertices.tolist(),
                indices=garment_indices.tolist(),
                density=COTTON_JERSEY_DENSITY if is_cotton_tshirt else 0.3,
                scale=1.0,
                particle_radius=5.0e-3,
                tri_aniso_ke=wp.vec3(9.0e1, 1.05e2, 9.0) if is_cotton_tshirt else wp.vec3(1.0e2, 1.0e2, 1.0e1),
                tri_kd=5.0 if is_cotton_tshirt else 10.0,
                edge_aniso_ke=wp.vec3(8.0e-6, 6.0e-6, 3.0e-6) if is_cotton_tshirt else wp.vec3(2.0e-5, 1.0e-5, 5.0e-6),
                edge_kd=1.0e-2 if is_cotton_tshirt else 0.0,
            )
            # fixed_points = [0]
            fixed_points = []
        else:
            grid_dim = 100
            grid_width = 1.0
            cloth_density = 0.3
            style3d.add_cloth_grid(
                builder,
                pos=wp.vec3(-0.5, 0.0, 2.0),
                rot=wp.quat_from_axis_angle(axis=wp.vec3(1, 0, 0), angle=wp.pi / 2.0),
                dim_x=grid_dim,
                dim_y=grid_dim,
                cell_x=grid_width / grid_dim,
                cell_y=grid_width / grid_dim,
                vel=wp.vec3(0.0, 0.0, 0.0),
                mass=cloth_density * (grid_width * grid_width) / (grid_dim * grid_dim),
                tri_aniso_ke=wp.vec3(1.0e2, 1.0e2, 1.0e1),
                tri_ka=1.0e2,
                tri_kd=2.0e-6,
                edge_aniso_ke=wp.vec3(2.0e-4, 1.0e-4, 5.0e-5),
            )
            fixed_points = [0, grid_dim]

        # Add a floor; the garment falls onto it under gravity.
        builder.add_ground_plane()
        self.model = builder.finalize()
        self.cotton_uvs = None
        self.cotton_material_ready = False
        if garment_name == "Female_T_Shirt" and hasattr(self.viewer, "renderer") and COTTON_TEXTURE.is_file():
            self.cotton_uvs = wp.array(visual_uvs, dtype=wp.vec2, device=self.model.device)

        # set fixed points
        flags = self.model.particle_flags.numpy()
        for fixed_vertex_id in fixed_points:
            flags[fixed_vertex_id] = flags[fixed_vertex_id] & ~ParticleFlags.ACTIVE
        self.model.particle_flags = wp.array(flags)

        # set up contact query and contact detection distances
        self.model.soft_contact_radius = 0.2e-2
        self.model.soft_contact_margin = 0.35e-2
        self.model.soft_contact_ke = 1.0e1
        self.model.soft_contact_kd = 1.0e-5
        self.model.soft_contact_mu = 0.5 if garment_name == "Female_T_Shirt" else 0.2
        self.model.set_gravity((0.0, 0.0, -9.81))

        self.solver = newton.solvers.SolverStyle3D(
            model=self.model,
            iterations=self.iterations,
            drag_spring_stiff=500.0,
            enable_mouse_dragging=True,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self.drag_depth = None
        self.particle_to_face = np.full(self.model.particle_count, -1, dtype=np.int32)
        self.particle_to_corner = np.full(self.model.particle_count, -1, dtype=np.int8)
        for face_id, face in enumerate(self.model.tri_indices.numpy()):
            for corner, particle_id in enumerate(face):
                if self.particle_to_face[particle_id] == -1:
                    self.particle_to_face[particle_id] = face_id
                    self.particle_to_corner[particle_id] = corner

        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.0, -1.3, 1.2), -40.0, 90.0)

        if hasattr(self.viewer, "renderer"):
            # The stock viewer picks rigid bodies. Add particle picking for cloth.
            self.viewer.picking_enabled = False
            original_mouse_drag = self.viewer.gui.handle_mouse_drag

            def mouse_drag_with_cloth_priority(x, y, dx, dy, buttons, to_framebuffer_coords, modifiers=0):
                import pyglet

                if self.drag_depth is not None and buttons & pyglet.window.mouse.LEFT:
                    return
                original_mouse_drag(x, y, dx, dy, buttons, to_framebuffer_coords, modifiers)

            self.viewer.gui.handle_mouse_drag = mouse_drag_with_cloth_priority
            self.viewer.renderer.register_mouse_press(self.on_cloth_mouse_press)
            self.viewer.renderer.register_mouse_drag(self.on_cloth_mouse_drag)
            self.viewer.renderer.register_mouse_release(self.on_cloth_mouse_release)

        self.capture()

    def mouse_ray(self, x, y):
        fb_x, fb_y = self.viewer._to_framebuffer_coords(x, y)
        origin, direction = self.viewer.camera.get_world_ray(fb_x, fb_y)
        origin = np.asarray(tuple(origin), dtype=np.float64)
        direction = np.asarray(tuple(direction), dtype=np.float64)
        direction /= np.linalg.norm(direction)
        return origin, direction

    def on_cloth_mouse_press(self, x, y, button, modifiers):
        import pyglet

        if button != pyglet.window.mouse.LEFT:
            return
        if self.viewer.gui and self.viewer.gui.should_ignore_mouse_input():
            print("Cloth click ignored because the viewer UI has mouse focus", flush=True)
            return

        origin, direction = self.mouse_ray(x, y)
        points = self.state_0.particle_q.numpy().astype(np.float64)
        depth = (points - origin) @ direction
        projected = origin + depth[:, None] * direction
        dist2 = np.sum((points - projected) ** 2, axis=1)
        dist2[depth <= 0.0] = np.inf
        index = int(np.argmin(dist2))
        tolerance = max(0.03, float(depth[index]) * 0.02)
        if not np.isfinite(dist2[index]) or dist2[index] > tolerance * tolerance:
            print(f"Cloth click missed: {np.sqrt(dist2[index]):.3f} m from mesh", flush=True)
            return
        face_id = int(self.particle_to_face[index])
        if face_id < 0:
            return

        self.drag_depth = float(depth[index])
        bary = [0.0, 0.0, 0.0]
        bary[int(self.particle_to_corner[index])] = 1.0
        self.solver.drag_bary_coord.fill_(wp.vec3(*bary))
        self.solver.drag_pos.fill_(wp.vec3(*map(float, points[index])))
        self.solver.drag_index.fill_(face_id)
        print(f"Dragging cloth face {face_id}; release left mouse button to let go", flush=True)

    def on_cloth_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        import pyglet

        if not (buttons & pyglet.window.mouse.LEFT) or self.drag_depth is None:
            return
        origin, direction = self.mouse_ray(x, y)
        point = origin + self.drag_depth * direction
        self.solver.drag_pos.fill_(wp.vec3(*map(float, point)))

    def on_cloth_mouse_release(self, x, y, button, modifiers):
        import pyglet

        if button == pyglet.window.mouse.LEFT:
            self.drag_depth = None
            self.solver.drag_index.fill_(-1)

    def capture(self):
        # SolverStyle3D makes host calls (PCG dot products, BVH refit) that CPU graph capture cannot record
        if wp.get_device().is_cpu:
            self.graph = None
            return
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        self.collision_pipeline.collide(self.state_0, self.contacts)
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            # apply forces to the model
            self.viewer.apply_forces(self.state_0)

            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            (self.state_0, self.state_1) = (self.state_1, self.state_0)

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

    def test_final(self):
        p_lower = wp.vec3(-0.8, -0.8, -0.1)
        p_upper = wp.vec3(0.8, 0.8, 1.0)
        newton.examples.test_particle_state(
            self.state_0,
            "particles are within a reasonable volume",
            lambda q, qd: newton.math.vec_inside_limits(q, p_lower, p_upper),
        )

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        if self.cotton_uvs is not None and not self.cotton_material_ready:
            # Apply the material once; keep the uploaded texture while Newton
            # updates the mesh positions on subsequent frames.
            mesh_name = self.viewer._qualify("/model/triangles")
            self.viewer.log_mesh(
                mesh_name,
                self.state_0.particle_q,
                self.model.tri_indices.flatten(),
                uvs=self.cotton_uvs,
                texture=str(COTTON_TEXTURE),
                backface_culling=False,
                color=(1.0, 1.0, 1.0),
                roughness=0.95,
                metallic=0.0,
            )
            mesh = self.viewer.objects[mesh_name]
            update_texture = mesh.update_texture

            def retain_cotton_texture(texture=None):
                if texture is not None:
                    update_texture(texture)

            mesh.update_texture = retain_cotton_texture
            self.cotton_material_ready = True
        self.viewer.end_frame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--garment", choices=GARMENTS, default="Female_T_Shirt")
    garment_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    Example.default_garment = garment_args.garment

    # Parse arguments and initialize viewer
    viewer, args = newton.examples.init()

    # Create example and run
    newton.examples.run(Example(viewer, args), args)
