"""Newton soft-body viewer for the single-mesh Blender PBR rebuild.

Imports the tested low-latency physics/control loop, and replaces only its
visual loader and material shader. P/R/SPACE, timing, GC handling, the 200 Hz
fixed physics step and bounded real-time queue are shared with the fast viewer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import run_newton_fast as runtime
import newton_rice
import numpy as np
import warp as wp
from newton.viewer import ViewerGL
from PIL import Image

from baked_pbr_gl import BakedMaterialBinding, install_shader, load_material

ROOT = Path(__file__).resolve().parent
ASSET_ROOT = ROOT / "asset"
MATERIAL = None


class BakedViewerGL(ViewerGL):
    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if self.gui:
            return super().on_mouse_scroll(x, y, scroll_x, scroll_y)
        if self._is_ctrl_down():
            self.camera.fov = max(15.0, min(90.0, self.camera.fov - scroll_y * 2.0))
        else:
            self.camera.dolly(scroll_y * .12)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if self.gui:
            return super().on_mouse_drag(x, y, dx, dy, buttons, modifiers)
        from pyglet.window import key, mouse
        if modifiers & key.MOD_SHIFT or buttons & mouse.RIGHT:
            _, height = self.renderer.window.get_size()
            scale = 2.0 * self.camera.pivot_distance * np.tan(np.radians(self.camera.fov) * .5) / max(height, 1)
            self.camera.pan(-dx * scale, -dy * scale)
        elif buttons & (mouse.LEFT | mouse.MIDDLE):
            self.camera.orbit(-dx * .25, dy * .25)

    def on_key_press(self, symbol, modifiers):
        if self.gui:
            return super().on_key_press(symbol, modifiers)
        from pyglet.window import key
        if symbol == key.ESCAPE:
            self.renderer.close()

    def close(self):
        for binding in getattr(self, "_rice_baked_bindings", []):
            binding.close()
        self._rice_baked_bindings = []
        super().close()


class BakedDisplay:
    def __init__(self, scene, viewer, layered_shell=False):
        if layered_shell:
            raise ValueError("The Blender rebuild is one material-baked mesh; omit --layered-shell")
        self.scene, self.viewer = scene, viewer
        MATERIAL["physics_material"] = {key: scene.settings[key] for key in
                                        ("young_modulus_pa", "poisson_ratio", "damping_pa_s", "friction")}
        self.device = scene.model.device
        source = ASSET_ROOT / "newton" / "visual.npz"
        data = np.load(source)
        metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8-sig"))
        self.metadata = metadata
        self.groups = metadata["groups"]
        if len(self.groups) != 1:
            raise ValueError("Baked viewer expects one exported material group")
        self.vertex_count = len(data["vertices"])
        faces = np.asarray(data["faces"], dtype=np.int32).reshape(-1, 3)
        self.triangle_count = len(faces)
        if faces.min() < 0 or faces.max() >= self.vertex_count:
            raise ValueError("Invalid baked mesh face indices")
        uvs = np.asarray(data["uvs"], dtype=np.float32)
        if uvs.shape != (self.vertex_count, 2):
            raise ValueError("One preserved Blender UV is required per split vertex")
        self.vertices = wp.empty(self.vertex_count, dtype=wp.vec3, device=self.device)
        self.normals = wp.empty_like(self.vertices)
        self.bind_indices = wp.array(data["bind_indices"].astype(np.int32), dtype=wp.vec4i, device=self.device)
        self.bind_weights = wp.array(data["bind_weights"].astype(np.float32), dtype=wp.vec4, device=self.device)
        self.bind_tet_ids = wp.array(data["bind_tet_ids"].astype(np.int32).reshape(-1), dtype=wp.int32, device=self.device)
        self.tet_inverse = wp.array(data["tet_inverse"].astype(np.float32), dtype=wp.mat33, device=self.device)
        self.rest_normals = wp.array(data["normals"].astype(np.float32), dtype=wp.vec3, device=self.device)
        self.indices = wp.array(faces.reshape(-1), dtype=wp.int32, device=self.device)
        self.uvs = wp.array(uvs, dtype=wp.vec2, device=self.device)
        # The adapter keeps Blender/trimesh lower-left UVs. The GL image uploader
        # flips PNG rows, so no second UV inversion or cylindrical reprojection.
        self.albedo = np.asarray(Image.open(MATERIAL["textures"]["basecolor"]).convert("RGB"))
        data.close()
        self.created = False
        self.path = "/rice_baked/single_mesh"
        dimensions = np.asarray(scene.settings.get("dimensions_m_L_W_T", (.12, .07, .07)))
        world_scale = dimensions / np.asarray((.12, .07, .07))
        viewer.camera.pos = viewer.camera._as_vec3(np.asarray((-.11, .23, .18)) * world_scale)
        viewer.camera.look_at((0., 0., dimensions[2] * .5))
        viewer.camera.fov = 34.0
        viewer.renderer.set_title("Newton | Blender rebuilt rice | P press | R drop | SPACE pause")
        self._configure_lighting()
        self._create_table_and_pad()

    def _configure_lighting(self):
        """Room-scale highlights and an object-scale shadow map for a 12 cm asset."""
        renderer = self.viewer.renderer
        renderer.exposure = .95
        renderer.ambient_sky = (.60, .60, .62)
        renderer.ambient_ground = (.20, .19, .18)
        renderer._light_color = (1.15, 1.10, 1.02)
        renderer._sun_direction = np.asarray((-.55, -.25, .90), dtype=np.float32)
        renderer._sun_direction /= np.linalg.norm(renderer._sun_direction)
        renderer.specular_scale = 1.0
        if renderer._env_path:
            renderer.set_environment_map(renderer._env_path, intensity=2.0)
            renderer._env_path = None
        if not renderer.draw_shadows:
            return
        from pyglet import gl
        from pyglet.math import Mat4, Vec3
        renderer.shadow_extents = .16
        renderer.shadow_radius = 7.0
        renderer._shadow_width = renderer._shadow_height = 1024
        gl.glBindTexture(gl.GL_TEXTURE_2D, renderer._shadow_texture)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_DEPTH_COMPONENT, 1024, 1024, 0,
                       gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, None)
        def render_shadow(objects, scene_has_transparency=False):
            camera = np.asarray(renderer.camera.pos, dtype=np.float32)
            thickness = self.scene.settings.get("dimensions_m_L_W_T", (.12, .07, .07))[2]
            center = np.asarray((0., 0., thickness * .5), dtype=np.float32) - camera
            light = center + renderer._sun_direction * .40
            projection = Mat4.orthogonal_projection(-.16, .16, -.16, .16, .01, 1.0)
            view = Mat4.look_at(Vec3(*light), Vec3(*center), Vec3(0., 0., 1.))
            renderer._light_space_matrix = np.asarray(projection @ view, dtype=np.float32)
            renderer._shadow_shader.update(renderer._light_space_matrix, camera)
            with renderer._shadow_shader:
                renderer._draw_objects(objects)
        renderer._render_shadow_map = render_shadow

    def _create_table_and_pad(self):
        device, viewer = self.device, self.viewer
        points = wp.array([(-2., -2., -.00003), (2., -2., -.00003), (2., 2., -.00003), (-2., 2., -.00003)], dtype=wp.vec3, device=device)
        normals = wp.array([(0., 0., 1.)] * 4, dtype=wp.vec3, device=device)
        faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=device)
        viewer.log_mesh("/rice_baked/table", points, faces, normals, color=(.48, .38, .27), roughness=.85, dynamic=False)
        p, n, f = [], [], []
        half = np.asarray((.075, .060, .005))
        for axis in range(3):
            for sign in (-1, 1):
                normal = np.zeros(3); normal[axis] = sign
                other = [a for a in range(3) if a != axis]
                corners = []
                for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    point = np.zeros(3); point[axis] = sign * half[axis]
                    point[other[0]], point[other[1]] = s * half[other[0]], t * half[other[1]]
                    corners.append(point)
                if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal) < 0:
                    corners.reverse()
                first = len(p); p.extend(corners); n.extend([normal] * 4)
                f.extend((first, first + 1, first + 2, first, first + 2, first + 3))
        self.pad_local = wp.array(p, dtype=wp.vec3, device=device)
        self.pad_normal_local = wp.array(n, dtype=wp.vec3, device=device)
        self.pad_vertices = wp.empty(24, dtype=wp.vec3, device=device)
        self.pad_normals = wp.empty_like(self.pad_vertices)
        self.pad_faces = wp.array(f, dtype=wp.int32, device=device)

    def update(self):
        wp.launch(runtime.deform_simple_skin, dim=self.vertex_count, inputs=[
            self.scene.a.particle_q, int(self.scene.rice["particle_start"]),
            self.bind_indices, self.bind_weights, self.bind_tet_ids,
            self.tet_inverse, self.rest_normals, self.vertices, self.normals,
        ], device=self.device)
        self.viewer.log_mesh(self.path, self.vertices, self.indices, self.normals,
                             uvs=self.uvs, texture=self.albedo if not self.created else None,
                             color=(1., 1., 1.), roughness=.45, metallic=0., opacity=1.,
                             backface_culling=True, dynamic=False)
        if not self.created:
            mesh = self.viewer.objects[self.path]
            mesh.material = (.45, 0., 0., 1.)
            mesh.update_texture = lambda texture=None: None
            binding = BakedMaterialBinding(self.viewer.renderer, mesh, MATERIAL)
            self.viewer._rice_baked_bindings = [binding]
            self.created = True
        wp.launch(runtime.transform_pad, dim=24, inputs=[self.scene.a.body_q, self.scene.pad_body,
                  self.pad_local, self.pad_normal_local, self.pad_vertices, self.pad_normals], device=self.device)
        self.viewer.log_mesh("/rice_baked/pad", self.pad_vertices, self.pad_faces, self.pad_normals,
                             color=(.14, .24, .34), roughness=.5,
                             hidden=self.scene.mode != "press", dynamic=False)

    def interop_status(self):
        mesh = self.viewer.objects.get(self.path)
        return {"mesh_count": 1, "cuda_gl_meshes": int(mesh is not None and mesh.vertex_cuda_buffer is not None),
                "baked_pbr": True, "source": str(ASSET_ROOT / "newton" / "visual.npz")}


def main():
    global ASSET_ROOT, MATERIAL
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--asset-root", type=Path, default=ASSET_ROOT)
    parser.add_argument("--material-manifest", type=Path)
    parser.add_argument("--output", default="validation/newton_baked_latency.json")
    parser.add_argument("--snapshot-name", default="previews/newton_baked.png")
    parser.add_argument("--no-shadows", action="store_true", help="Disable the object-scale contact shadow map.")
    args, remaining = parser.parse_known_args()
    ASSET_ROOT = args.asset_root.resolve()
    MATERIAL = load_material(ASSET_ROOT, args.material_manifest)
    if not (ASSET_ROOT / "newton" / "visual.npz").is_file():
        raise FileNotFoundError("Prepare the rebuilt Blender asset for Newton before launching")
    newton_rice.DATA = ASSET_ROOT / "newton"
    runtime.SimpleDisplay = BakedDisplay
    runtime.ViewerGL = BakedViewerGL
    runtime.configure_thin_shell_shader = install_shader
    if not args.no_shadows and "--shadows" not in remaining:
        remaining.append("--shadows")
    sys.argv = [sys.argv[0], *remaining, "--output", args.output, "--snapshot-name", args.snapshot_name]
    runtime.main()
    output = runtime.output_path(args.output)
    report = json.loads(output.read_text(encoding="utf-8"))
    report.update({
        "renderer": "Newton ViewerGL / single Blender mesh / one-pass baked PBR and clear coat",
        "film_model": "Baked rice base normal/roughness plus independently shaded coat normal/roughness",
        "asset_root": str(ASSET_ROOT), "blender_manifest": str(MATERIAL["manifest"]),
        "material_settings": MATERIAL["settings"],
        "physics_material": MATERIAL["physics_material"],
        "pbr_textures": {key: str(path) if path else None for key, path in MATERIAL["textures"].items()},
        "uv_convention": "Blender lower-left; adapter preserves UVs; image rows flipped once by GL upload",
        "render_approximation": "Rasterized GGX base and coat lobes; no ray-traced refraction or subsurface scattering",
        "lighting": {"exposure": .95, "environment_intensity": 2.0,
                     "contact_shadow": "1024px map, object-scale orthographic frustum" if not args.no_shadows else "disabled"},
    })
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RICE_BAKED_RESULT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
