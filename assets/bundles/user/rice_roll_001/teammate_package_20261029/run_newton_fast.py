"""Low-latency Newton rice roll: real soft-body dynamics and CUDA/OpenGL skin.

The simplified visual contains a rice body, visible dates and one wrinkled
glossy shell. The shell uses a rasterized Fresnel/alpha approximation, not RTX
refraction. Timings include a real physics step, skin update, drawing/present,
CUDA synchronization and glFinish; they are not input-to-photon measurements.
"""
from __future__ import annotations

import argparse
from collections import deque
import gc
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("RICE_RUNTIME", str(Path(tempfile.gettempdir()) / "newton_rice_roll")))
RUNTIME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("RICE_RUNTIME", str(RUNTIME))
os.environ["TEMP"] = os.environ["TMP"] = str(RUNTIME)
tempfile.tempdir = str(RUNTIME)
os.environ.setdefault("WARP_CACHE_PATH", str(RUNTIME / "warp"))

import numpy as np
import warp as wp
from newton.viewer import ViewerGL
from newton_rice import RiceScene


@wp.kernel
def deform_simple_skin(
    particle_q: wp.array[wp.vec3], particle_start: int,
    bind_indices: wp.array[wp.vec4i], bind_weights: wp.array[wp.vec4],
    bind_tet_ids: wp.array[wp.int32], tet_inverse: wp.array[wp.mat33],
    rest_normals: wp.array[wp.vec3], vertices: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    ids = bind_indices[i]
    w = bind_weights[i]
    p0 = particle_q[particle_start + ids[0]]
    p1 = particle_q[particle_start + ids[1]]
    p2 = particle_q[particle_start + ids[2]]
    p3 = particle_q[particle_start + ids[3]]
    vertices[i] = w[0] * p0 + w[1] * p1 + w[2] * p2 + w[3] * p3
    D = wp.matrix_from_cols(p1 - p0, p2 - p0, p3 - p0)
    F = D * tet_inverse[bind_tet_ids[i]]
    n = F * rest_normals[i]
    if wp.abs(wp.determinant(F)) > 1.0e-8:
        n = wp.transpose(wp.inverse(F)) * rest_normals[i]
    normals[i] = wp.normalize(n)


@wp.kernel
def transform_pad(body_q: wp.array[wp.transform], body: int,
                  local_points: wp.array[wp.vec3], local_normals: wp.array[wp.vec3],
                  points: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
    i = wp.tid()
    points[i] = wp.transform_point(body_q[body], local_points[i])
    normals[i] = wp.transform_vector(body_q[body], local_normals[i])


def configure_thin_shell_shader():
    """Local shader specialization; installed Newton files stay untouched.

    Only the transparent pass changes. The film is clearer head-on and reflects
    more at grazing angles, with the mesh's geometric wrinkles driving glints.
    """
    from newton._src.viewer.gl import shaders
    original = "float alpha = clamp(Opacity, 0.0, 1.0);"
    replacement = """float film_grazing = pow(1.0 - NdotV, 3.0);
    float film_glint = clamp(max(max(spec.r, spec.g), spec.b) * NdotL * 0.35, 0.0, 1.0);
    float alpha = clamp(Opacity * (0.12 + 0.88 * film_grazing) + 0.45 * film_glint, 0.0, 0.70);
    color = mix(color, vec3(1.0), film_glint * 0.7);"""
    if "float film_grazing" not in shaders.shape_fragment_shader:
        if original not in shaders.shape_fragment_shader:
            raise RuntimeError("Installed Newton GL shader differs from the validated thin-film template")
        shaders.shape_fragment_shader = shaders.shape_fragment_shader.replace(original, replacement, 1)


class SimpleDisplay:
    def __init__(self, scene, viewer, layered_shell=False):
        self.scene, self.viewer = scene, viewer
        self.device = scene.model.device
        self.layered_shell = layered_shell
        source = ROOT / "newton" / "visual_simple.npz"
        data = np.load(source)
        metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8-sig"))
        source_groups = metadata["groups"]
        offsets = np.asarray(data["vertex_offsets"], dtype=np.int64)
        face_offsets = np.asarray(data["face_offsets"], dtype=np.int64)
        faces = np.asarray(data["faces"], dtype=np.int32).reshape(-1, 3)
        # Preserve every source vertex/triangle but combine material groups into
        # one opaque mesh plus one film mesh. A tiny constant-color UV atlas
        # preserves the date colors without eight separate GL buffer mappings.
        selections, merged_faces, merged_uvs = [], [], []
        new_offsets, new_face_offsets = [0], [0]
        self.groups = []
        opaque = [i for i, g in enumerate(source_groups) if g.get("kind") != "film"]
        film = [i for i, g in enumerate(source_groups) if g.get("kind") == "film"]
        swatches = np.asarray([source_groups[i]["color"][:3] for i in opaque])
        from PIL import Image
        rice_texture = np.asarray(Image.open(ROOT / "textures" / "rice_simple_albedo.png").convert("RGB"))
        self.palette = np.zeros((512, 1024, 3), dtype=np.uint8)
        self.palette[:, :512] = rice_texture
        for slot, color in enumerate(swatches):
            a, b = 512 + slot * 512 // len(swatches), 512 + (slot + 1) * 512 // len(swatches)
            self.palette[:, a:b] = np.uint8(np.clip(color, 0, 1) * 255)
        batches = ((False, opaque), (True, film)) if layered_shell else ((False, film),)
        for is_film, selected in batches:
            if not selected:
                continue
            cursor, batch_faces, batch_uvs = 0, [], []
            for slot, i in enumerate(selected):
                a, b = map(int, offsets[i:i + 2])
                first, last = map(int, face_offsets[i:i + 2])
                selections.append(np.arange(a, b, dtype=np.int64))
                batch_faces.append(faces[first:last] + cursor)
                if source_groups[i].get("kind") == "rice" or not layered_shell:
                    rest = data["vertices"][a:b]
                    uv = np.column_stack(((np.arctan2(rest[:, 1], rest[:, 0]) / (2 * np.pi) + .5) * 510 / 1024 + 1 / 1024,
                                          1.0 - (np.clip(rest[:, 2] / .12, 0, 1) * 510 + 1) / 512))
                else:
                    uv = np.tile((.5 + (slot + .5) / len(selected) * .5, .5), (b - a, 1))
                batch_uvs.append(uv)
                cursor += b - a
            merged_faces.append(np.concatenate(batch_faces))
            merged_uvs.append(np.concatenate(batch_uvs))
            new_offsets.append(new_offsets[-1] + cursor)
            new_face_offsets.append(new_face_offsets[-1] + sum(len(f) for f in batch_faces))
            self.groups.append({"name": "Coated_rice" if not layered_shell else "Film" if is_film else "Rice_and_dates",
                                "kind": "coated" if not layered_shell else "film" if is_film else "opaque", "color": (1., 1., 1.)})
        selection = np.concatenate(selections)
        offsets, face_offsets = np.asarray(new_offsets), np.asarray(new_face_offsets)
        faces = np.concatenate(merged_faces)
        uvs = np.concatenate(merged_uvs).astype(np.float32)
        self.vertex_count = len(selection)
        self.triangle_count = len(faces)
        self.vertices = wp.empty(self.vertex_count, dtype=wp.vec3, device=self.device)
        self.normals = wp.empty_like(self.vertices)
        self.bind_indices = wp.array(data["bind_indices"][selection].astype(np.int32), dtype=wp.vec4i, device=self.device)
        self.bind_weights = wp.array(data["bind_weights"][selection].astype(np.float32), dtype=wp.vec4, device=self.device)
        self.bind_tet_ids = wp.array(data["bind_tet_ids"].reshape(-1)[selection].astype(np.int32), dtype=wp.int32, device=self.device)
        self.tet_inverse = wp.array(data["tet_inverse"].astype(np.float32), dtype=wp.mat33, device=self.device)
        self.rest_normals = wp.array(data["normals"][selection].astype(np.float32), dtype=wp.vec3, device=self.device)
        self.points, self.normal_views, self.indices, self.uvs = [], [], [], []
        assert len(offsets) == len(face_offsets) == len(self.groups) + 1
        for i in range(len(self.groups)):
            start, stop = (int(v) for v in offsets[i:i + 2])
            first, last = (int(v) for v in face_offsets[i:i + 2])
            self.points.append(wp.array(ptr=self.vertices.ptr + start * 12, shape=(stop - start,),
                                        dtype=wp.vec3, device=self.device, copy=False))
            self.normal_views.append(wp.array(ptr=self.normals.ptr + start * 12, shape=(stop - start,),
                                              dtype=wp.vec3, device=self.device, copy=False))
            # Prepared skin stores group-local face indices, not global indices.
            local_faces = faces[first:last]
            if len(local_faces) and (local_faces.min() < 0 or local_faces.max() >= stop - start):
                raise ValueError(f"Invalid local face indices for {self.groups[i]['name']}")
            self.indices.append(wp.array(local_faces.reshape(-1), dtype=wp.int32, device=self.device))
            self.uvs.append(wp.array(uvs[start:stop], dtype=wp.vec2, device=self.device))
        # Rendering only these explicit visual meshes avoids the generic model
        # bookkeeping/downloads. Both rice and pad still use true solver state.
        viewer.show_particles = viewer.show_triangles = viewer.show_collision = False
        viewer.show_visual = viewer.show_static = True
        viewer.show_ground = True
        viewer.camera.pos = viewer.camera._as_vec3((-.11, .23, .18))
        viewer.camera.look_at((0., 0., .035))
        viewer.camera.fov = 34.0
        self.paths = [f"/rice_simple/group_{i:02d}" for i in range(len(self.groups))]
        self.created = False
        floor_points = wp.array([(-.4, -.4, -.00003), (.4, -.4, -.00003), (.4, .4, -.00003), (-.4, .4, -.00003)], dtype=wp.vec3, device=self.device)
        floor_normals = wp.array([(0., 0., 1.)] * 4, dtype=wp.vec3, device=self.device)
        floor_faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=self.device)
        viewer.log_mesh("/rice_simple/table", floor_points, floor_faces, floor_normals,
                        color=(.48, .38, .27), roughness=.85, dynamic=False)
        points, normals, triangles = [], [], []
        half = np.asarray((.075, .060, .005))
        for axis in range(3):
            for sign in (-1, 1):
                normal = np.zeros(3); normal[axis] = sign
                other = [a for a in range(3) if a != axis]
                corners = []
                for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3); p[axis] = sign * half[axis]
                    p[other[0]], p[other[1]] = s * half[other[0]], t * half[other[1]]
                    corners.append(p)
                if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), normal) < 0:
                    corners.reverse()
                offset = len(points); points.extend(corners); normals.extend([normal] * 4)
                triangles.extend([offset, offset + 1, offset + 2, offset, offset + 2, offset + 3])
        self.pad_local = wp.array(points, dtype=wp.vec3, device=self.device)
        self.pad_normal_local = wp.array(normals, dtype=wp.vec3, device=self.device)
        self.pad_vertices = wp.empty(24, dtype=wp.vec3, device=self.device)
        self.pad_normals = wp.empty_like(self.pad_vertices)
        self.pad_faces = wp.array(triangles, dtype=wp.int32, device=self.device)

    def update(self):
        wp.launch(deform_simple_skin, dim=self.vertex_count, inputs=[
            self.scene.a.particle_q, int(self.scene.rice["particle_start"]),
            self.bind_indices, self.bind_weights, self.bind_tet_ids,
            self.tet_inverse, self.rest_normals, self.vertices, self.normals,
        ], device=self.device)
        for i, group in enumerate(self.groups):
            film = group.get("kind") == "film"
            coated = group.get("kind") == "coated"
            roughness = .14 if coated else .075 if film else .43
            metallic = .035 if coated else .06 if film else 0.0
            self.viewer.log_mesh(
                self.paths[i], self.points[i], self.indices[i], self.normal_views[i],
                uvs=self.uvs[i], texture=self.palette if not film and not self.created else None,
                color=tuple(group["color"][:3]), roughness=roughness,
                metallic=metallic, opacity=.36 if film else 1.0,
                backface_culling=True, dynamic=False,
            )
            if not film and not self.created:
                mesh = self.viewer.objects[self.paths[i]]
                mesh.material = (roughness, metallic, 0., 1.)
                # Static atlas is already on the GPU; retain it on vertex-only updates.
                mesh.update_texture = lambda texture=None: None
        self.created = True
        wp.launch(transform_pad, dim=24, inputs=[self.scene.a.body_q, self.scene.pad_body,
                  self.pad_local, self.pad_normal_local, self.pad_vertices, self.pad_normals], device=self.device)
        self.viewer.log_mesh("/rice_simple/pad", self.pad_vertices, self.pad_faces, self.pad_normals,
                             color=(.14, .24, .34), roughness=.5, hidden=self.scene.mode != "press", dynamic=False)

    def interop_status(self):
        meshes = [self.viewer.objects.get(path) for path in self.paths]
        return {"mesh_count": len(meshes), "cuda_gl_meshes": sum(
            mesh is not None and mesh.vertex_cuda_buffer is not None for mesh in meshes)}


def output_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--duration", type=float, default=0.0, help="Bound a live wall-clock run after initialization.")
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--mode", choices=["rest", "drop", "press"], default="rest")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics-hz", type=float, default=200.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=700)
    parser.add_argument("--shadows", action="store_true")
    parser.add_argument("--layered-shell", action="store_true", help="Draw separate food and transparent film; costs more GPU work.")
    parser.add_argument("--snapshot", type=int, default=0)
    parser.add_argument("--snapshot-name", default="previews/newton_fast.png")
    parser.add_argument("--output", default="validation/newton_fast_latency.json")
    parser.add_argument("--ui", action="store_true", help="Show the optional Newton sidebar (adds draw cost).")
    parser.add_argument("--no-ui", action="store_true", help="Compatibility alias; the lightweight window is default.")
    args = parser.parse_args()
    if args.physics_hz <= 0:
        parser.error("--physics-hz must be positive")
    if args.headless and args.frames == 0:
        args.frames = 360
    wp.set_device(args.device)

    class FastRiceScene(RiceScene):
        frame_dt = 1.0 / args.physics_hz

    scene = FastRiceScene(device=args.device, mode="drop" if args.mode == "rest" else args.mode,
                         substeps=args.substeps, iterations=args.iterations)
    pre_settle_time = 0.0
    if args.mode == "rest":
        scene.step(round(5.0 / scene.frame_dt))
        wp.synchronize_device(scene.model.device)
        pre_settle_time = scene.t
    configure_thin_shell_shader()
    viewer = ViewerGL(width=args.width, height=args.height, vsync=False, headless=args.headless,
                      enable_cuda_interop=ViewerGL.CudaInterop.ALL)
    from pyglet import gl
    viewer.renderer.set_title("Newton | Rice roll | Low latency")
    viewer.renderer.draw_shadows = args.shadows
    viewer.renderer.draw_sky = False
    viewer.renderer.background_color = (.78, .76, .70)
    viewer.renderer.exposure = 1.15
    viewer.renderer.spotlight_enabled = False
    viewer.renderer._specular_scale = 1.3
    viewer.renderer._sun_direction = np.asarray((-.4, .6, .8), dtype=np.float32)
    viewer.renderer._sun_direction /= np.linalg.norm(viewer.renderer._sun_direction)
    viewer.renderer.sky_upper = (.78, .76, .70)
    viewer.renderer.msaa_samples = 0
    # There is one outward-facing film sheet, so conventional alpha blending
    # is enough; omit the weighted-OIT accumulation/resolve fullscreen passes.
    from newton._src.viewer.gl.shaders import ShaderShape
    def single_shell_transparency():
        if viewer.renderer._shape_transparent_shader is None:
            viewer.renderer._shape_transparent_shader = ShaderShape(gl, enable_transparency=True)
        return False
    viewer.renderer._ensure_transparency_resources = single_shell_transparency
    show_ui = args.ui and not args.no_ui
    if not show_ui:
        viewer.gui = None
    display = SimpleDisplay(scene, viewer, layered_shell=args.layered_shell)
    recent = deque(maxlen=120)
    timings = [] if args.frames else deque(maxlen=30000)
    loop_cycles = [] if args.frames else deque(maxlen=30000)
    count = 0
    accumulator = 0.0
    discarded_wall_s = 0.0
    last_wall = time.perf_counter()
    snapshot = None
    static_gc_frozen = False
    live_start = None
    last_cycle_start = None
    previous_snapshot = False
    pending = {"reset": False, "press": False}

    def reset():
        pending["reset"] = True

    def ui(imgui):
        imgui.text("SOFT RICE ROLL | LOW LATENCY")
        dimensions = scene.settings.get("dimensions_m_L_W_T", (.12, .07, .07))
        imgui.text(" x ".join(f"{value * 1000:g}" for value in dimensions) + " mm / damped Newton volume")
        imgui.text("Simple rice + dates + glossy wrinkled shell")
        imgui.text(f"{display.triangle_count:,} visual triangles / CUDA-GL")
        imgui.text(f"{args.physics_hz:g} Hz / {args.substeps} substeps / {args.iterations} iterations")
        if recent:
            values = np.asarray(recent)
            imgui.text(f"Complete frame: {values[:, 3].mean():.2f} ms")
            imgui.text(f"Physics: {values[:, 0].mean():.2f} ms / skin: {values[:, 1].mean():.2f} ms")
        if imgui.button("Press / release"):
            pending["press"] = True
        imgui.same_line()
        if imgui.button("Drop / reset"):
            pending["reset"] = True
        imgui.text(f"{scene.current_phase()} | t = {scene.t:.2f} s")
        imgui.text("SPACE pause/play | R reset | mouse: camera")

    viewer.set_reset_callback(reset)
    if show_ui:
        viewer.register_ui_callback(ui, position="side")
    from pyglet.window import key
    def on_press(symbol, modifiers):
        if symbol == key.P:
            pending["press"] = True
        elif not show_ui and symbol == key.R:
            pending["reset"] = True
        elif not show_ui and symbol == key.SPACE:
            viewer._paused = not viewer._paused
    viewer.renderer.window.push_handlers(on_key_press=on_press)
    print("RICE_FAST_STARTING", flush=True)
    try:
        while viewer.is_running():
            tick = time.perf_counter()
            if last_cycle_start is not None and count > args.warmup and not previous_snapshot:
                loop_cycles.append((tick - last_cycle_start) * 1000)
            last_cycle_start = tick
            previous_snapshot = False
            elapsed = tick - last_wall
            last_wall = tick
            if not args.headless:
                viewer.renderer.window.dispatch_events()
            if not viewer.is_running():
                break
            if pending["reset"]:
                scene.start_drop(); pending["reset"] = False; accumulator = 0.0
                viewer._paused = False
            if pending["press"]:
                scene.start_press(); pending["press"] = False; accumulator = 0.0
                viewer._paused = False
            should_step = viewer.should_step()
            # A bounded benchmark advances exactly one real fixed step per frame.
            # Live mode follows wall time without creating an unbounded old-work queue.
            if args.frames:
                steps = int(should_step)
            elif viewer.is_paused():
                steps = int(should_step)
                accumulator = 0.0
            else:
                accumulator += elapsed
                due = int(accumulator / scene.frame_dt)
                if due > 1:
                    # Drop overdue wall-time work, not physics substeps. This
                    # prevents a hitch from causing a long catch-up input queue.
                    discarded = (due - 1) * scene.frame_dt
                    discarded_wall_s += discarded
                    accumulator -= discarded
                steps = min(1, due) if should_step else 0
                accumulator -= steps * scene.frame_dt
            scene.step(steps)
            wp.synchronize_device(scene.model.device)
            physical = time.perf_counter()
            viewer.begin_frame(scene.t)
            display.update()
            skin_done = time.perf_counter()
            viewer.end_frame()
            if not viewer.is_running():
                break
            if count and count % 60 == 0 and recent and not args.headless:
                mean_ms = float(np.asarray(recent)[:, 3].mean())
                viewer.renderer.set_title(f"Newton rice | {scene.settings['young_modulus_pa']/1000:g} kPa | {mean_ms:.2f} ms/frame | P press | R drop | SPACE pause")
            gl.glFinish()
            wp.synchronize_device(scene.model.device)
            finished = time.perf_counter()
            row = [(physical - tick) * 1000, (skin_done - physical) * 1000,
                   (finished - skin_done) * 1000, (finished - tick) * 1000, steps]
            count += 1
            if steps:
                recent.append(row)
            if count > args.warmup:
                timings.append(row)
            if count == max(args.warmup, 1):
                # The model, renderer and Warp caches are long-lived. Freezing
                # this settled object graph avoids repeatedly scanning it in
                # gen-2 GC. Automatic collection remains enabled for new objects.
                gc.collect()
                gc.freeze()
                static_gc_frozen = True
                last_wall = time.perf_counter()
            if count == 1:
                print("RICE_FAST_READY " + json.dumps(display.interop_status()), flush=True)
                last_wall = time.perf_counter()
                live_start = last_wall
                accumulator = 0.0
            if args.snapshot and count == args.snapshot:
                from PIL import Image
                destination = output_path(args.snapshot_name)
                Image.fromarray(viewer.get_frame(render_ui=show_ui).numpy()).save(destination)
                snapshot = str(destination)
                last_wall = time.perf_counter()
                previous_snapshot = True
            if args.frames and count >= args.frames:
                break
            if args.duration > 0 and live_start is not None and finished - live_start >= args.duration:
                break
        rows = np.asarray(timings, dtype=np.float64).reshape(-1, 5)
        names = ("physics_and_input", "skin_and_mesh_upload", "render_present_gpu_finish", "full_frame")
        report = {
            "renderer": "Newton ViewerGL / CUDA-OpenGL interop",
            "measurement": "Synchronized wall time including physics, skin, render/present, glFinish and CUDA sync; not input-to-photon latency.",
            "benchmark_fixed_step": bool(args.frames), "measured_frames": len(rows),
            "live_duration_limit_s": args.duration,
            "warmup_frames": args.warmup, "rendered_frames": count,
            "physics_hz": args.physics_hz, "substeps": args.substeps, "iterations": args.iterations,
            "simulation_step_s": scene.frame_dt, "mode": args.mode, "simulated_time_s": scene.t,
            "pre_settle_time_s": pre_settle_time, "discarded_wall_time_s": discarded_wall_s,
            "particle_count": scene.model.particle_count, "tetrahedron_count": scene.model.tet_count,
            "visual_vertices": display.vertex_count, "visual_triangles": display.triangle_count,
            "film_model": "Separate wrinkled shell with GGX/Fresnel alpha" if args.layered_shell else "One wrinkled coated surface with rice/date albedo and GGX gloss",
            "damping_pa_s": scene.settings["damping_pa_s"], "render_size": [args.width, args.height],
            "shadows": args.shadows, "ui": show_ui and not args.headless,
            "msaa": False, "layered_shell": args.layered_shell,
            "transparency": "Single outward-facing shell / conventional alpha blend" if args.layered_shell else "Opaque coated-surface approximation",
            "headless": args.headless, "interop": display.interop_status(), "snapshot": snapshot,
            "static_gc_frozen_after_warmup": static_gc_frozen,
            "automatic_gc_enabled": gc.isenabled(),
            "timing_window_limit_frames": None if args.frames else 30000,
            "loop_cycle_scope": "Start-to-next-start includes bookkeeping/title updates; warmup and screenshot I/O frames excluded",
        }
        if len(rows):
            report["timing_ms"] = {name: {"mean": float(rows[:, i].mean()),
                "p95": float(np.quantile(rows[:, i], .95)), "max": float(rows[:, i].max())}
                for i, name in enumerate(names)}
            stepped = rows[rows[:, 4] > 0]
            report["frames_with_physics"] = len(stepped)
            if len(stepped):
                report["full_frame_with_physics_ms"] = {
                    "mean": float(stepped[:, 3].mean()), "p95": float(np.quantile(stepped[:, 3], .95)),
                    "max": float(stepped[:, 3].max()), "max_physics_steps_per_frame": int(stepped[:, 4].max()),
                    "frames_over_5ms": int(np.count_nonzero(stepped[:, 3] > 5.0)),
                    "fraction_over_5ms": float(np.mean(stepped[:, 3] > 5.0))}
            report["target_5ms_mean_and_p95_met"] = bool(len(stepped) and
                stepped[:, 3].mean() <= 5.0 and np.quantile(stepped[:, 3], .95) <= 5.0)
        if loop_cycles:
            cycles = np.asarray(loop_cycles)
            report["whole_loop_cycle_ms"] = {"samples": len(cycles), "mean": float(cycles.mean()),
                "p95": float(np.quantile(cycles, .95)), "max": float(cycles.max()),
                "cycles_over_5ms": int(np.count_nonzero(cycles > 5.0))}
        destination = output_path(args.output)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(destination.with_suffix(".npz"), timing_ms=rows)
        print("RICE_FAST_RESULT " + json.dumps(report), flush=True)
    finally:
        viewer.close()
        if static_gc_frozen:
            gc.unfreeze()


if __name__ == "__main__":
    main()
