"""Build the small graspable prop set with Blender 4.5.

Run from any directory with: blender -b --python build_blender.py
All geometry is in metres, Z up, with the lowest point at Z=0.
"""

from __future__ import annotations

import math
import random
import json
from pathlib import Path

import bpy
from mathutils import Vector


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
TEXTURES = ROOT / "textures"
TEXTURES.mkdir(parents=True, exist_ok=True)
RNG = random.Random(20260930)

ASSETS = json.loads((ROOT / "specs.json").read_text())


def create_texture(name: str, base: tuple[float, float, float], style: str) -> bpy.types.Image:
    width, height = (512, 256) if style in {"felt", "shell"} else (256, 256)
    image = bpy.data.images.new(name, width=width, height=height, alpha=False)
    pixels = [0.0] * (width * height * 4)
    for y in range(height):
        for x in range(width):
            noise = RNG.uniform(-1, 1)
            if style == "wood":
                grain = math.sin((y + 3 * math.sin(x * 0.08)) * 0.34) * 0.018
                variation = noise * 0.012 + grain
            elif style == "felt":
                variation = noise * 0.08 + math.sin(x * 0.32 + y * 0.53) * 0.015
            elif style == "shell":
                variation = noise * 0.004
            else:
                variation = noise * 0.008
            i = (y * width + x) * 4
            for channel in range(3):
                pixels[i + channel] = max(0.0, min(1.0, base[channel] + variation))
            pixels[i + 3] = 1.0
    image.pixels[:] = pixels
    image.filepath_raw = str(TEXTURES / f"{name}.png")
    image.file_format = "PNG"
    image.save()
    return image


def material(name: str, image: bpy.types.Image, roughness: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = 0.0
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    mat.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
    return mat


def uniform_material(name: str, color: tuple[float, float, float], roughness: float = 0.8) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Roughness"].default_value = roughness
    return mat


def move_to_collection(obj: bpy.types.Object, collection: bpy.types.Collection) -> None:
    for previous in list(obj.users_collection):
        previous.objects.unlink(obj)
    collection.objects.link(obj)


def bevel(obj: bpy.types.Object, width: float, segments: int = 3) -> None:
    mod = obj.modifiers.new("softened_edges", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.affect = "EDGES"
    normal = obj.modifiers.new("weighted_normals", "WEIGHTED_NORMAL")
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.modifier_apply(modifier=normal.name)


def smart_uv(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")


def cube(name: str, size: tuple[float, float, float], center: tuple[float, float, float], collection: bpy.types.Collection, mat: bpy.types.Material, edge: float = 0.001) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.data.name = f"{name}_mesh"
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    move_to_collection(obj, collection)
    obj.data.materials.append(mat)
    if edge:
        bevel(obj, edge)
    smart_uv(obj)
    return obj


def wedge(name: str, size: tuple[float, float, float], collection: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    x, y, z = size[0] / 2, size[1] / 2, size[2]
    vertices = [(-x,-y,0), (x,-y,0), (x,y,0), (-x,y,0),
                (-x,-y,z), (x,-y,z), (x,y,0.28*z), (-x,y,0.28*z)]
    faces = [(3,2,1,0), (0,1,5,4), (1,2,6,5), (2,3,7,6),
             (3,0,4,7), (4,5,6,7)]
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(mat)
    bevel(obj, 0.0015)
    smart_uv(obj)
    return obj


def storage_shell(name: str, spec: dict, collection: bpy.types.Collection, mat: bpy.types.Material) -> bpy.types.Object:
    half_outer, half_inner = spec["size_m"][0] / 2, spec["inner_size_m"][0] / 2
    height, floor = spec["size_m"][2], spec["size_m"][2] - spec["inner_size_m"][2]
    outer = [(-half_outer,-half_outer), (half_outer,-half_outer), (half_outer,half_outer), (-half_outer,half_outer)]
    inner = [(-half_inner,-half_inner), (half_inner,-half_inner), (half_inner,half_inner), (-half_inner,half_inner)]
    vertices = [(x,y,z) for z, ring in ((0,outer),(height,outer),(height,inner),(floor,inner)) for x,y in ring]
    faces = [(3,2,1,0), (12,13,14,15)]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([(i,j,4+j,4+i), (4+i,4+j,8+j,8+i), (8+j,8+i,12+i,12+j)])
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(mat)
    bevel(obj, 0.0015, 3)
    smart_uv(obj)
    return obj


def make_asset(name: str, spec: dict) -> tuple[bpy.types.Collection, list[bpy.types.Object]]:
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    kind = spec["kind"]
    image = create_texture(f"{name}_base_color", spec["color"], "felt" if kind == "tennis" else "shell" if kind == "pingpong" else "wood" if kind in {"cube", "brick", "wedge", "step"} else "plastic")
    surface = material(f"{name}_surface", image, 0.96 if kind == "tennis" else 0.78 if kind in {"cube", "brick", "wedge", "step"} else 0.38)
    objects = []
    if kind in {"cube", "brick"}:
        z = spec["size_m"][2] / 2
        objects.append(cube(f"{name}_visual", spec["size_m"], (0,0,z), collection, surface, 0.0015))
    elif kind == "wedge":
        objects.append(wedge(f"{name}_visual", spec["size_m"], collection, surface))
    elif kind == "step":
        sx, sy, sz = spec["size_m"]
        objects.append(cube(f"{name}_lower", (sx,sy,sz/2), (0,0,sz/4), collection, surface, 0.001))
        objects.append(cube(f"{name}_upper", (sx/2,sy,sz/2), (-sx/4,0,3*sz/4), collection, surface, 0.001))
    elif kind in {"tennis", "pingpong"}:
        radius = spec["size_m"][0] / 2
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=(0,0,radius))
        obj = bpy.context.object
        obj.name = f"{name}_visual"
        obj.data.name = f"{name}_mesh"
        move_to_collection(obj, collection)
        obj.data.materials.append(surface)
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
        objects.append(obj)
        if kind == "tennis":
            seam_mat = uniform_material(f"{name}_seam_ivory", (0.90,0.91,0.79), 0.98)
            curve = bpy.data.curves.new(f"{name}_seam_curve", "CURVE")
            curve.dimensions = "3D"
            curve.resolution_u = 2
            curve.bevel_depth = 0.00072
            curve.bevel_resolution = 2
            spline = curve.splines.new("POLY")
            count = 192
            spline.points.add(count-1)
            for i, point in enumerate(spline.points):
                phi = 2 * math.pi * i / count
                polar = math.pi / 2 + 0.65 * math.sin(2 * phi)
                rr = radius + 0.00025
                point.co = (rr * math.sin(polar) * math.cos(phi), rr * math.sin(polar) * math.sin(phi), radius + rr * math.cos(polar), 1)
            spline.use_cyclic_u = True
            seam = bpy.data.objects.new(f"{name}_seam", curve)
            collection.objects.link(seam)
            seam.data.materials.append(seam_mat)
            bpy.ops.object.select_all(action="DESELECT")
            seam.select_set(True)
            bpy.context.view_layer.objects.active = seam
            bpy.ops.object.convert(target="MESH")
            objects.append(bpy.context.object)
    elif kind == "box":
        objects.append(storage_shell(f"{name}_visual", spec, collection, surface))
    return collection, objects


def export_asset(name: str, objects: list[bpy.types.Object]) -> None:
    folder = PROJECT / name
    folder.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.export_scene.gltf(filepath=str(folder / f"{name}.glb"), export_format="GLB", use_selection=True, export_apply=True)
    bpy.ops.wm.usd_export(filepath=str(folder / f"{name}.usdc"), selected_objects_only=True, export_materials=True, export_textures=True)
    bpy.ops.wm.obj_export(filepath=str(folder / f"{name}.obj"), export_selected_objects=True, export_materials=False, forward_axis="Y", up_axis="Z")


def preview(all_objects: dict[str, list[bpy.types.Object]]) -> None:
    for collection in bpy.data.collections:
        if collection.name in ASSETS:
            collection.hide_render = True
    preview_collection = bpy.data.collections.new("preview_layout")
    bpy.context.scene.collection.children.link(preview_collection)
    positions = [(-0.37,0.24),(-0.12,0.24),(0.13,0.24),(0.38,0.24),(-0.30,-0.20),(-0.08,-0.20),(0.26,-0.21)]
    for (name, objects), (x,y) in zip(all_objects.items(), positions):
        for original in objects:
            duplicate = original.copy()
            duplicate.data = original.data.copy()
            duplicate.name = f"preview_{original.name}"
            preview_collection.objects.link(duplicate)
            duplicate.location.x += x
            duplicate.location.y += y
            if name == "wood_wedge_001":
                duplicate.rotation_euler.z = math.radians(52)
        label_y = y - (0.18 if name == "square_storage_box_001" else 0.09)
        bpy.ops.object.text_add(location=(x-0.07,label_y,0.001))
        label = bpy.context.object
        move_to_collection(label, preview_collection)
        label.name = f"label_{name}"
        label.data.body = name.replace("_001", "").replace("_", " ")
        label.data.size = 0.018
        label.data.extrude = 0
        label.data.materials.append(uniform_material(f"label_{name}_ink", (0.015,0.025,0.035)))
    cube("preview_ground", (1.15,0.82,0.02), (0,0,-0.011), preview_collection, uniform_material("ground_matte", (0.82,0.83,0.81), 0.9), 0.0)
    world = bpy.context.scene.world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.59, 0.64, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3
    for location, power, size in [((-0.4,-0.2,0.9),45,0.65),((0.4,0.4,0.8),25,0.5)]:
        light_data = bpy.data.lights.new("preview_softbox", "AREA")
        light_data.energy = power
        light_data.shape = "DISK"
        light_data.size = size
        light = bpy.data.objects.new("preview_softbox", light_data)
        preview_collection.objects.link(light)
        light.location = location
    camera_data = bpy.data.cameras.new("preview_camera")
    camera = bpy.data.objects.new("preview_camera", camera_data)
    preview_collection.objects.link(camera)
    camera.location = (0,-0.72,1.18)
    target = Vector((0,0,0.015))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 1.21
    bpy.context.scene.camera = camera
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 24
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1100
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(ROOT / "preview.png")
    scene.view_settings.view_transform = "AgX"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "grasp_props_001.blend"))
    bpy.ops.render.render(write_still=True)


def main() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    all_objects = {}
    for name, spec in ASSETS.items():
        _, objects = make_asset(name, spec)
        export_asset(name, objects)
        all_objects[name] = objects
        print(f"BUILT {name}: {len(objects)} visual meshes")
    preview(all_objects)


if __name__ == "__main__":
    main()
