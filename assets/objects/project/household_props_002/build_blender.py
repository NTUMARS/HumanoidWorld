"""Build metric household visuals and Newton cloth surfaces with Blender 4.5.

The cup, bottle, tray and book are authored here from original geometry.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import mathutils
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "objects" / "project"
ARTICULATED = ROOT / "articulated" / "project"

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.context.scene.render.engine = "CYCLES"
bpy.context.scene.cycles.samples = 32
bpy.context.scene.render.resolution_x = 1400
bpy.context.scene.render.resolution_y = 800
bpy.context.scene.render.resolution_percentage = 100


def image_material(name, rgb, roughness=0.75, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*rgb, alpha)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Alpha"].default_value = alpha
    size = 128
    img = bpy.data.images.new(name + "_base_color", width=size, height=size, alpha=True)
    rng = np.random.default_rng(sum(map(ord, name)))
    noise = rng.normal(0, 0.015, (size, size, 1))
    yy, xx = np.mgrid[:size, :size]
    grain = 0.008 * np.sin(xx * 0.45 + yy * 0.12)
    color = np.clip(np.array(rgb)[None, None, :] + noise + grain[..., None], 0, 1)
    pixels = np.concatenate((color, np.full((size, size, 1), alpha)), axis=2)
    img.pixels.foreach_set(pixels.astype(np.float32).ravel())
    tex_dir = ROOT / "objects" / "project" / "household_props_002" / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(tex_dir / (name + "_base_color.png"))
    img.file_format = "PNG"
    img.save()
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if alpha < 1:
        mat.surface_render_method = "BLENDED"
    return mat


MATS = {
    "cup": image_material("warm_white_paper", (0.88, 0.83, 0.72)),
    "bottle": image_material("clear_blue_pet", (0.62, 0.83, 0.91), 0.20, 0.5),
    "tray": image_material("graphite_pp", (0.22, 0.27, 0.30), 0.52),
    "cover": image_material("navy_bookcloth", (0.055, 0.12, 0.24), 0.82),
    "page": image_material("ivory_paper", (0.9, 0.85, 0.72), 0.94),
    "box": image_material("warm_grey_pet_case", (0.55, 0.60, 0.62), 0.4),
    "lid": image_material("pale_grey_pet_lid", (0.72, 0.76, 0.77), 0.38),
    "handle": image_material("teal_tpu_handle", (0.045, 0.45, 0.43), 0.72),
}


def collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def mesh_object(name, verts, faces, mat, coll):
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    for f in mesh.polygons:
        f.use_smooth = True
    uv = mesh.uv_layers.new(name="UVMap")
    coordinates = np.asarray(verts, dtype=np.float64)
    low = coordinates.min(axis=0)
    span = np.maximum(coordinates.max(axis=0) - low, 1e-9)
    cylindrical = "cup_001_shell" in name or "bottle_001_shell" in name
    for polygon in mesh.polygons:
        loop_indices = list(polygon.loop_indices)
        points = [coordinates[mesh.loops[index].vertex_index] for index in loop_indices]
        angles = [(math.atan2(point[1], point[0]) / (2 * math.pi)) % 1.0
                  for point in points]
        if cylindrical and max(angles) - min(angles) > 0.5:
            angles = [angle + 1.0 if angle < 0.5 else angle for angle in angles]
        for index, point, angle in zip(loop_indices, points, angles):
            if cylindrical:
                u, v = angle, (point[2] - low[2]) / span[2]
            else:
                u, v = (point[0] - low[0]) / span[0], (point[1] - low[1]) / span[1]
            uv.data[index].uv = (float(u), float(v))
    return ob


def save_shell(folder, name, verts, faces, fixed=None):
    p = folder / "physics"
    p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / (name + "_surface.npz"),
                        vertices_m=np.asarray(verts, dtype=np.float32),
                        triangles=np.asarray(faces, dtype=np.int32),
                        fixed_vertices=np.asarray(fixed or [], dtype=np.int32))


def revolved(profile, n=48, closed_bottom=True):
    verts = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z)
             for r, z in profile for i in range(n)]
    faces = []
    for j in range(len(profile) - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            faces += [(a, b, b + n), (a, b + n, a + n)]
    if closed_bottom:
        verts.append((0, 0, profile[0][1]))
        center = len(verts) - 1
        for i in range(n):
            faces.append((center, (i + 1) % n, i))
    return verts, faces


def rectangle_grid(w, d, z, nx=20, ny=16):
    v = [(-w / 2 + w * i / nx, -d / 2 + d * j / ny, z)
         for j in range(ny + 1) for i in range(nx + 1)]
    f = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            f += [(a, a + 1, a + nx + 2), (a, a + nx + 2, a + nx + 1)]
    return v, f


def export_collection(coll, folder, filename):
    folder.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obs = [o for o in coll.objects if o.type == "MESH"]
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    bpy.ops.export_scene.gltf(filepath=str(folder / (filename + ".glb")),
                              export_format="GLB", use_selection=True)
    bpy.ops.wm.usd_export(filepath=str(folder / (filename + ".usdc")),
                          selected_objects_only=True, export_materials=True)
    bpy.ops.object.select_all(action="DESELECT")


# An 8 oz paper cup: 80 mm rim, 55 mm base, 93 mm high.
cup_name = "empty_paper_cup_001"
cup_dir = PROJECT / cup_name
cup = collection(cup_name)
cup_profile = [(.0275 + .0125 * j / 10, .002 + .089 * j / 10) for j in range(11)]
cup_profile += [(.040, .093), (.0388, .093), (.039, .091)]
cup_v, cup_f = revolved(cup_profile, n=72)
mesh_object(cup_name + "_shell", cup_v, cup_f, MATS["cup"], cup)
save_shell(cup_dir, cup_name, cup_v, cup_f)
export_collection(cup, cup_dir, cup_name)

# 500 ml, 20 g preform class: open 28 mm neck, 65 mm maximum diameter.
bottle_name = "empty_pet_bottle_001"
bottle_dir = PROJECT / bottle_name
bottle = collection(bottle_name)
bottle_profile = [(.027, .002), (.031, .008), (.0325, .02), (.0325, .035),
                  (.0315, .055), (.0325, .064), (.0312, .070), (.0325, .076),
                  (.0312, .082), (.0325, .088), (.0312, .094), (.0325, .100),
                  (.0325, .145), (.030, .170), (.022, .195), (.014, .210),
                  (.0155, .214), (.0148, .218), (.0155, .222), (.014, .226),
                  (.015, .228)]
bottle_v, bottle_f = revolved(bottle_profile)
mesh_object(bottle_name + "_shell", bottle_v, bottle_f, MATS["bottle"], bottle)
save_shell(bottle_dir, bottle_name, bottle_v, bottle_f)
export_collection(bottle, bottle_dir, bottle_name)

# PP tray: thin sheet with raised graspable rim; base triangulation retained for cloth.
tray_name = "empty_pp_tray_001"
tray_dir = PROJECT / tray_name
tray = collection(tray_name)
tray_v, tray_f = rectangle_grid(.345, .265, .003, nx=30, ny=24)
nx, ny = 30, 24
boundary = [i for i in range(nx + 1)]
boundary += [j * (nx + 1) + nx for j in range(1, ny + 1)]
boundary += [ny * (nx + 1) + i for i in range(nx - 1, -1, -1)]
boundary += [j * (nx + 1) for j in range(ny - 1, 0, -1)]
for scale, z in [(1.04, .017), (1.075, .020)]:
    start = len(tray_v)
    tray_v += [(tray_v[i][0] * scale, tray_v[i][1] * scale, z) for i in boundary]
    prior = boundary if start == (nx + 1) * (ny + 1) else list(range(start - len(boundary), start))
    for k in range(len(boundary)):
        a, b = prior[k], prior[(k + 1) % len(boundary)]
        c, d = start + k, start + (k + 1) % len(boundary)
        tray_f += [(a, b, d), (a, d, c)]
mesh_object(tray_name + "_shell", tray_v, tray_f, MATS["tray"], tray)
save_shell(tray_dir, tray_name, tray_v, tray_f)
export_collection(tray, tray_dir, tray_name)

# A5 hardcover: two board covers and a layered page block. The three page
# sheets are deformable; covers are separate rigid visual bodies.
book_name = "hardcover_book_001"
book_dir = ARTICULATED / book_name
book = collection(book_name)
def cube(name, loc, scale, mat, coll):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.data.name = name + "_mesh"
    ob.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for c in list(ob.users_collection): c.objects.unlink(ob)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    bevel = ob.modifiers.new("softened_edges", "BEVEL")
    bevel.width = .0008
    bevel.segments = 2
    ob.modifiers.new("weighted_normals", "WEIGHTED_NORMAL")
    return ob
cube("hardcover_book_001_lower_cover", (0, 0, .001), (.152, .214, .002), MATS["cover"], book)
cube("hardcover_book_001_upper_cover", (0, 0, .027), (.152, .214, .002), MATS["cover"], book)
cube("hardcover_book_001_spine", (-.076, 0, .014), (.003, .214, .028), MATS["cover"], book)
page_v, page_f = [], []
for layer, z in enumerate((.005, .014, .023)):
    v, f = rectangle_grid(.142, .204, z, 16, 18)
    off = len(page_v)
    page_v += v
    page_f += [tuple(off + j for j in face) for face in f]
    mesh_object(f"hardcover_book_001_page_{layer+1}", v, f, MATS["page"], book)
save_shell(book_dir, "hardcover_book_001_pages", page_v, page_f,
           fixed=[i for i, xyz in enumerate(page_v) if xyz[0] < -.069])
export_collection(book, book_dir, book_name)

# Keep one editable source with each published mesh in its own collection.
source_dir = PROJECT / "household_props_002"
source_dir.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(source_dir / "household_props_002.blend"))

# Contact-sheet style render of the authored small props.
for name, location in [(cup_name, (-.75, -.24, .02)),
                       (bottle_name, (-.48, -.24, .02)),
                       (tray_name, (-.09, -.23, .02)),
                       (book_name, (.33, -.19, .02))]:
    for ob in bpy.data.collections[name].objects:
        if ob.type == "MESH":
            ob.location += mathutils.Vector(location)
cube("render_floor", (0, 0, -.012), (2.9, 1.7, .02),
     image_material("render_backdrop", (.76, .78, .78)), collection("render_studio"))
bpy.ops.object.camera_add(location=(1.5, -3.0, 1.8))
camera = bpy.context.object
direction = (mathutils.Vector((.1, 0, .13)) - camera.location)
camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
camera.data.type = "ORTHO"
camera.data.ortho_scale = 2.6
bpy.context.scene.camera = camera
bpy.ops.object.light_add(type="AREA", location=(-1.1, -1.6, 2.5))
bpy.context.object.data.energy = 650
bpy.context.object.data.shape = "DISK"
bpy.context.object.data.size = 3
bpy.context.scene.world.color = (.3, .3, .3)
bpy.context.scene.render.filepath = str(source_dir / "preview.png")
bpy.ops.render.render(write_still=True)
