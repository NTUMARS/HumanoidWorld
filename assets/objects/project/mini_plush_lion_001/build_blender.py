"""Build an original, palm-sized plush lion visual in metres with Blender 4.5."""

from __future__ import annotations

import math
import random
from pathlib import Path

import bpy
from mathutils import Vector


ROOT = Path(__file__).resolve().parent
NAME = "mini_plush_lion_001"
TEXTURES = ROOT / "textures"
TEXTURES.mkdir(parents=True, exist_ok=True)


def woven_map(name: str, color: tuple[float, float, float], seed: int) -> bpy.types.Image:
    """Make an original, repeatable base-color map with fine woven variation."""
    rng = random.Random(seed)
    image = bpy.data.images.new(name, width=256, height=256, alpha=False)
    pixels = [0.0] * (256 * 256 * 4)
    for y in range(256):
        for x in range(256):
            weave = 0.018 * math.sin(x * 0.7) * math.sin(y * 0.71)
            fleck = rng.uniform(-0.035, 0.035)
            offset = (y * 256 + x) * 4
            for channel in range(3):
                pixels[offset + channel] = max(0.0, min(1.0, color[channel] + weave + fleck))
            pixels[offset + 3] = 1.0
    image.pixels[:] = pixels
    image.filepath_raw = str(TEXTURES / f"{name}.png")
    image.file_format = "PNG"
    image.save()
    return image


def fabric(name: str, color: tuple[float, float, float], seed: int) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.95
    image_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    image_node.image = woven_map(name, color, seed)
    mat.node_tree.links.new(image_node.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def plain(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.94
    return mat


def ellipsoid(name: str, center: tuple[float, float, float], radii: tuple[float, float, float],
              mat: bpy.types.Material, collection: bpy.types.Collection,
              segments: int = 32, rings: int = 20) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.data.name = f"{name}_mesh"
    obj.scale = radii
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for prior in list(obj.users_collection):
        prior.objects.unlink(obj)
    collection.objects.link(obj)
    obj.data.materials.append(mat)
    for face in obj.data.polygons:
        face.use_smooth = True
    return obj


def make_lion() -> list[bpy.types.Object]:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    collection = bpy.data.collections.new(NAME)
    bpy.context.scene.collection.children.link(collection)
    gold = fabric("gold_plush", (0.42, 0.19, 0.045), 3)
    mane = fabric("russet_mane", (0.16, 0.055, 0.015), 7)
    cream = fabric("cream_fabric", (0.72, 0.48, 0.22), 11)
    dark = plain("dark_embroidery", (0.009, 0.005, 0.003))
    nose = plain("nose_embroidery", (0.035, 0.010, 0.006))
    parts: list[bpy.types.Object] = []

    def add(label: str, center: tuple[float, float, float], radii: tuple[float, float, float],
            mat: bpy.types.Material) -> None:
        parts.append(ellipsoid(label, center, radii, mat, collection))

    # Front points toward -Y. The torso is 54 mm across and has a clear grasp band.
    add("torso", (0, 0, 0.050), (0.027, 0.023, 0.035), gold)
    add("belly_patch", (0, -0.020, 0.048), (0.019, 0.005, 0.026), cream)
    add("mane", (0, 0.002, 0.096), (0.032, 0.026, 0.030), mane)
    for index in range(12):
        theta = index * 2 * math.pi / 12
        add(f"mane_tuft_{index:02d}",
            (0.026 * math.cos(theta), -0.008, 0.097 + 0.025 * math.sin(theta)),
            (0.008, 0.010, 0.010), mane)
    add("face", (0, -0.014, 0.097), (0.022, 0.018, 0.022), gold)
    add("muzzle_left", (-0.007, -0.030, 0.089), (0.010, 0.007, 0.008), cream)
    add("muzzle_right", (0.007, -0.030, 0.089), (0.010, 0.007, 0.008), cream)
    add("nose", (0, -0.036, 0.095), (0.005, 0.003, 0.0035), nose)
    for side, suffix in [(-1, "left"), (1, "right")]:
        add(f"ear_{suffix}", (side * 0.025, -0.001, 0.119), (0.009, 0.008, 0.008), gold)
        add(f"ear_inner_{suffix}", (side * 0.025, -0.008, 0.119), (0.005, 0.0025, 0.005), cream)
        add(f"eye_{suffix}", (side * 0.009, -0.031, 0.103), (0.0025, 0.0018, 0.0032), dark)
        add(f"arm_{suffix}", (side * 0.031, -0.002, 0.055), (0.009, 0.012, 0.023), gold)
        add(f"paw_{suffix}", (side * 0.032, -0.010, 0.037), (0.010, 0.012, 0.009), cream)
        add(f"leg_{suffix}", (side * 0.015, -0.004, 0.017), (0.012, 0.015, 0.017), gold)
        add(f"foot_{suffix}", (side * 0.015, -0.014, 0.010), (0.013, 0.017, 0.010), cream)
    add("tail", (0, 0.024, 0.042), (0.006, 0.020, 0.007), gold)
    add("tail_tuft", (0, 0.041, 0.046), (0.009, 0.009, 0.008), mane)
    return parts


def export(parts: list[bpy.types.Object]) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.export_scene.gltf(filepath=str(ROOT / f"{NAME}.glb"), export_format="GLB",
                              use_selection=True, export_apply=True)
    bpy.ops.wm.usd_export(filepath=str(ROOT / f"{NAME}.usdc"), selected_objects_only=True,
                          export_materials=True, export_textures=True)
    bpy.ops.wm.obj_export(filepath=str(ROOT / f"{NAME}.obj"), export_selected_objects=True,
                          export_materials=False, forward_axis="Y", up_axis="Z")


def render_preview(parts: list[bpy.types.Object]) -> None:
    # Preview fixtures stay in the editable blend but are excluded from exports.
    def matte(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
        return plain(name, color)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.006))
    ground = bpy.context.object
    ground.name = "preview_ground"
    ground.scale = (0.33, 0.25, 0.01)
    ground.data.materials.append(matte("preview_ground_matte", (0.40, 0.45, 0.46)))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    world = bpy.context.scene.world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.65, 0.71, 0.77, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.30
    for label, location, energy, size in [
        ("key_softbox", (-0.16, -0.12, 0.33), 12, 0.22),
        ("fill_softbox", (0.15, 0.10, 0.25), 6, 0.20),
    ]:
        lamp = bpy.data.lights.new(label, "AREA")
        lamp.energy = energy
        lamp.shape = "DISK"
        lamp.size = size
        obj = bpy.data.objects.new(label, lamp)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = location
    camera_data = bpy.data.cameras.new("preview_camera")
    camera = bpy.data.objects.new("preview_camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = (0.17, -0.28, 0.20)
    camera.rotation_euler = (Vector((0, 0, 0.066)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 0.205
    bpy.context.scene.camera = camera
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(ROOT / "preview.png")
    scene.view_settings.view_transform = "AgX"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / f"{NAME}.blend"))
    bpy.ops.render.render(write_still=True)


def main() -> None:
    parts = make_lion()
    export(parts)
    render_preview(parts)
    print(f"Built {NAME} with {len(parts)} visual parts")


if __name__ == "__main__":
    main()
