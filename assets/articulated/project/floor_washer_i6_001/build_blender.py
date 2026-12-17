"""Generate a Blender-authored articulated floor washer approximation."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector


OUT = Path(__file__).resolve().parent
NAME = "floor_washer_i6_001"
OUT.mkdir(parents=True, exist_ok=True)
PART_ORIGINS = {
    "floorhead": Vector((0.0, 0.0, 0.0)),
    "steering_yoke": Vector((0.0, 0.0, 0.105)),
    "main_body": Vector((0.0, -0.035, 0.145)),
    "brush_roller": Vector((0.0, 0.086, 0.026)),
}

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for collection in list(bpy.data.collections):
    if collection.name != "Collection":
        bpy.data.collections.remove(collection)
scene = bpy.context.scene
for old_collection in list(scene.collection.children):
    scene.collection.children.unlink(old_collection)
parts = {}
for part in PART_ORIGINS:
    c = bpy.data.collections.new(part)
    scene.collection.children.link(c)
    parts[part] = c


def material(name, color, metallic=0.0, roughness=0.35, transmission=0.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    noise = mat.node_tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 95.0
    noise.inputs["Detail"].default_value = 2.0
    bump = mat.node_tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08 if roughness > 0.45 else 0.025
    bump.inputs["Distance"].default_value = 0.0006
    mat.node_tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    mat.node_tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


M = {
    # Appliance polymers use a satin finish so the shape remains readable in
    # the Newton viewport without relying on bright metallic highlights.
    "shell": material("Warm silver polymer", (0.22, 0.25, 0.26), 0.12, 0.38),
    "dark": material("Graphite elastomer", (0.035, 0.047, 0.053), 0.02, 0.62),
    "glass": material("Smoked water tank", (0.025, 0.075, 0.082), 0.08, 0.34, 0.10),
    "teal": material("Aqua accent", (0.015, 0.43, 0.48), 0.38, 0.24),
    "steel": material("Brushed steel", (0.37, 0.41, 0.42), 0.78, 0.25),
    "rubber": material("Soft black rubber", (0.018, 0.021, 0.023), 0.0, 0.82),
    "bristle": material("Microfiber roller", (0.64, 0.68, 0.67), 0.0, 0.88),
    "water": material("Clean water level", (0.04, 0.34, 0.42), 0.0, 0.18, 0.1),
    "screen": material("Display glass", (0.008, 0.018, 0.022), 0.18, 0.16),
    "white": material("Control print", (0.82, 0.87, 0.84), 0.0, 0.45),
}


def add_obj(obj, part, mat=None):
    for collection in list(obj.users_collection):
        collection.objects.unlink(obj)
    parts[part].objects.link(obj)
    obj["rigid_link"] = part
    if mat:
        obj.data.materials.append(mat)
    return obj


def bevel_box(name, part, loc, scale, mat, bevel=0.01):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    add_obj(ob, part, mat)
    mod = ob.modifiers.new("Moulded edge radius", "BEVEL")
    mod.width = bevel
    mod.segments = 3
    mod2 = ob.modifiers.new("Weighted corner normals", "WEIGHTED_NORMAL")
    mod2.keep_sharp = True
    return ob


def cylinder(name, part, loc, radius, depth, mat, axis="Z", vertices=40):
    rot = (0, 0, 0)
    if axis == "X":
        rot = (0, math.pi / 2, 0)
    elif axis == "Y":
        rot = (math.pi / 2, 0, 0)
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth,
                                        location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    add_obj(ob, part, mat)
    mod = ob.modifiers.new("Rounded rim", "BEVEL")
    mod.width = min(radius * 0.12, 0.004)
    mod.segments = 2
    ob.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
    return ob


def uv_sphere(name, part, loc, scale, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    add_obj(ob, part, mat)
    ob.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
    return ob


def tube(name, part, a, b, radius, mat):
    a, b = Vector(a), Vector(b)
    mid = (a + b) / 2
    d = b - a
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius, depth=d.length,
                                        location=mid)
    ob = bpy.context.object
    ob.name = name
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = d.to_track_quat("Z", "Y")
    add_obj(ob, part, mat)
    ob.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
    return ob


# Floor head: rounded shell, bumper, two support wheels and brush aperture.
bevel_box("head_lower_shell", "floorhead", (0, -0.040, 0.052), (0.255, 0.120, 0.073), M["shell"], 0.026)
bevel_box("front_bumper", "floorhead", (0, 0.099, 0.078), (0.248, 0.015, 0.020), M["dark"], 0.007)
bevel_box("brush_aperture", "floorhead", (0, 0.058, 0.025), (0.237, 0.027, 0.022), M["rubber"], 0.008)
for sx in (-1, 1):
    cylinder(f"support_wheel_{'L' if sx < 0 else 'R'}", "floorhead",
             (sx * 0.112, -0.061, 0.046), 0.036, 0.021, M["rubber"], "X")
    cylinder(f"wheel_hub_{'L' if sx < 0 else 'R'}", "floorhead",
             (sx * 0.124, -0.061, 0.046), 0.014, 0.002, M["steel"], "X")
    uv_sphere(f"side_endcap_{'L' if sx < 0 else 'R'}", "floorhead",
              (sx * 0.124, 0.075, 0.057), (0.007, 0.028, 0.035), M["shell"])
# Head brandless embossed trim and access lid.
bevel_box("head_top_inset", "floorhead", (0, -0.036, 0.091), (0.156, 0.095, 0.012), M["dark"], 0.018)
bevel_box("head_teal_trim", "floorhead", (0, -0.025, 0.099), (0.13, 0.018, 0.004), M["teal"], 0.004)

# Steering yoke: this small fork is attached to the floor head by a vertical yaw hinge.
bevel_box("steering_pivot_cover", "steering_yoke", (0, -0.074, 0.112), (0.092, 0.063, 0.038), M["dark"], 0.012)
for sx in (-1, 1):
    tube(f"yoke_arm_{'L' if sx < 0 else 'R'}", "steering_yoke",
         (sx * 0.034, -0.078, 0.115), (sx * 0.034, -0.022, 0.175), 0.012, M["steel"])
    cylinder(f"yoke_pin_{'L' if sx < 0 else 'R'}", "steering_yoke",
             (sx * 0.04, -0.02, 0.149), 0.016, 0.009, M["teal"], "X")

# Main upright module: lower motor housing, smoked tanks, fill cap, display, tube and T-grip.
bevel_box("motor_housing", "main_body", (0, -0.054, 0.306), (0.146, 0.092, 0.246), M["shell"], 0.031)
bevel_box("lower_cowl", "main_body", (0, -0.056, 0.218), (0.132, 0.084, 0.106), M["dark"], 0.026)
bevel_box("fresh_water_tank", "main_body", (0, -0.035, 0.493), (0.125, 0.057, 0.228), M["glass"], 0.018)
bevel_box("fresh_water_window", "main_body", (0, -0.004, 0.475), (0.072, 0.003, 0.142), M["water"], 0.012)
bevel_box("dirty_water_tank", "main_body", (0, -0.039, 0.652), (0.136, 0.076, 0.125), M["glass"], 0.019)
bevel_box("tank_separator", "main_body", (0, -0.039, 0.579), (0.14, 0.08, 0.012), M["dark"], 0.004)
bevel_box("tank_handle_lip", "main_body", (0, -0.08, 0.707), (0.091, 0.018, 0.016), M["teal"], 0.006)
for sx in (-1, 1):
    bevel_box(f"tank_side_rail_{'L' if sx < 0 else 'R'}", "main_body",
              (sx * 0.074, -0.039, 0.57), (0.012, 0.083, 0.309), M["dark"], 0.006)
# Neck is a substantial, slightly backward-raked molded spine, not a thin floating rod.
tube("neck_structural_spine", "main_body", (0, -0.049, 0.696), (0, -0.056, 0.907), 0.027, M["shell"])
bevel_box("neck_collar", "main_body", (0, -0.056, 0.75), (0.081, 0.066, 0.049), M["dark"], 0.015)
bevel_box("neck_teal_badge", "main_body", (0, -0.091, 0.76), (0.034, 0.004, 0.024), M["teal"], 0.004)
bevel_box("handle_stem", "main_body", (0, -0.056, 0.966), (0.042, 0.034, 0.145), M["dark"], 0.014)
# Ergonomic narrow D-loop, matching the product's one-hand top grip. Its top
# reaches 1.104 m from the floor in the assembled asset (official overall height).
loop_curve = bpy.data.curves.new("D-loop handle", "CURVE")
loop_curve.dimensions = "3D"
loop_curve.resolution_u = 16
loop_curve.bevel_depth = 0.014
loop_curve.bevel_resolution = 5
loop_spline = loop_curve.splines.new("BEZIER")
loop_points = [(-0.033, -0.056, 0.934), (-0.033, -0.056, 1.050),
               (-0.023, -0.056, 1.076), (0.0, -0.056, 1.090),
               (0.023, -0.056, 1.076), (0.033, -0.056, 1.050),
               (0.033, -0.056, 0.934)]
loop_spline.bezier_points.add(len(loop_points) - 1)
for point, location in zip(loop_spline.bezier_points, loop_points, strict=True):
    point.co = location
    point.handle_left_type = "AUTO"
    point.handle_right_type = "AUTO"
loop = bpy.data.objects.new("D_loop_one_hand_grip", loop_curve)
parts["main_body"].objects.link(loop)
bpy.context.view_layer.objects.active = loop
loop.select_set(True)
bpy.ops.object.convert(target="MESH")
loop = bpy.context.object
loop["rigid_link"] = "main_body"
loop.data.materials.append(M["rubber"])
# Top housing and two tactile buttons.
uv_sphere("handle_control_pod", "main_body", (0, -0.056, 1.020), (0.036, 0.03, 0.028), M["shell"])
cylinder("power_button", "main_body", (0, -0.086, 1.023), 0.009, 0.004, M["teal"], "Y")
cylinder("mode_button", "main_body", (0, -0.086, 1.004), 0.006, 0.004, M["dark"], "Y")

# Textured status display as a small emissive display material.
screen_path = OUT / "textures" / "status_display.png"
screen_path.parent.mkdir(parents=True, exist_ok=True)
if screen_path.exists():
    image = bpy.data.images.load(str(screen_path), check_existing=True)
    image.pack()
    image_mat = bpy.data.materials.new("Status display texture")
    image_mat.use_nodes = True
    nodes = image_mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    image_mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        image_mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.24
    bsdf.inputs["Roughness"].default_value = 0.24
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0.002, 0.681), rotation=(-math.pi/2, 0, 0))
    screen = bpy.context.object
    screen.name = "status_display_decal"
    screen.dimensions = (0.065, 0.037, 0.001)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    add_obj(screen, "main_body", image_mat)

# Roller is a separate link with a horizontal X axis; ribs provide a visible microfiber surface.
cylinder("roller_core", "brush_roller", (0, 0.086, 0.026), 0.020, 0.228, M["dark"], "X", 64)
cylinder("roller_fiber_sleeve", "brush_roller", (0, 0.086, 0.026), 0.025, 0.215, M["bristle"], "X", 64)
for x in (-0.092, -0.069, -0.046, -0.023, 0, 0.023, 0.046, 0.069, 0.092):
    cylinder(f"roller_seam_{int((x+0.1)*1000):03d}", "brush_roller",
             (x, 0.086, 0.026), 0.0246, 0.002, M["teal"] if abs(x) < 0.002 else M["bristle"], "X", 48)

# Add scene ground/camera/lights in an excluded collection, then save a useful preview blend.
stage = bpy.data.collections.new("Preview stage (not part of asset)")
scene.collection.children.link(stage)
def stage_obj(obj):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    stage.objects.link(obj)
    obj["exclude_from_asset"] = True

ground_mat = material("Preview floor", (0.115, 0.145, 0.16), 0.05, 0.68)
bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -0.004))
stage_obj(bpy.context.object)
bpy.context.object.name = "preview_ground"
bpy.context.object.data.materials.append(ground_mat)

def point_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()

bpy.ops.object.camera_add(location=(1.55, 1.9, 1.30))
camera = bpy.context.object
camera.name = "preview_camera"
stage_obj(camera)
point_at(camera, (0, -0.005, 0.54))
camera.data.lens = 58
scene.camera = camera
for name, location, power, size in (
    ("key", (0.2, -1.25, 1.8), 55, 1.0),
    ("fill", (-1.1, -0.1, 0.9), 35, 0.9),
    ("rim", (0.8, 0.6, 1.4), 70, 0.7),
):
    bpy.ops.object.light_add(type="AREA", location=location)
    light = bpy.context.object
    light.name = f"preview_{name}"
    light.data.energy = power
    light.data.shape = "DISK"
    light.data.size = size
    point_at(light, (0, 0, 0.5))
    stage_obj(light)
scene.world.color = (0.12, 0.12, 0.12)
scene.render.engine = "CYCLES"
scene.cycles.samples = 48
scene.render.resolution_x = 900
scene.render.resolution_y = 1200
scene.render.resolution_percentage = 75
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = -0.65
scene.render.filepath = str(OUT / "preview.png")

# Save source model and an assembled USD visual layer.
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{NAME}.blend"))
try:
    bpy.ops.object.select_all(action="DESELECT")
    for collection in parts.values():
        for obj in collection.objects:
            obj.select_set(True)
    bpy.context.view_layer.objects.active = next(iter(parts["floorhead"].objects))
    bpy.ops.wm.usd_export(filepath=str(OUT / f"{NAME}.usda"), selected_objects_only=True,
                          export_materials=True, export_meshes=True, export_lights=False,
                          export_cameras=False, export_animation=False)
except Exception as exc:
    print(f"USD export failed: {exc}")

# Export compact OBJ visuals per physics link in link-local coordinates.
for part, collection in parts.items():
    origin = PART_ORIGINS[part]
    obj_path = OUT / "meshes" / f"{part}.obj"
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = OUT / "meshes" / f"{part}.mtl"
    mesh_lines = [f"mtllib {mtl_path.name}", f"o {part}"]
    mtl_lines = []
    vert_offset = 1
    uv_offset = 1
    material_seen = set()
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in collection.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        mesh = ev.to_mesh()
        if not mesh:
            continue
        world = ev.matrix_world
        for vert in mesh.vertices:
            v = world @ vert.co - origin
            mesh_lines.append(f"v {v.x:.7f} {v.y:.7f} {v.z:.7f}")
        uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None
        if uv_layer:
            for loop in mesh.loops:
                uv = uv_layer[loop.index].uv
                mesh_lines.append(f"vt {uv.x:.7f} {uv.y:.7f}")
        else:
            for _ in mesh.loops:
                mesh_lines.append("vt 0 0")
        current = None
        for poly in mesh.polygons:
            mat = mesh.materials[poly.material_index] if poly.material_index < len(mesh.materials) else None
            mat_name = mat.name.replace(" ", "_") if mat else "default"
            if mat_name != current:
                mesh_lines.append(f"usemtl {mat_name}")
                current = mat_name
            face_tokens = []
            for loop_index, vertex_index in zip(poly.loop_indices, poly.vertices):
                face_tokens.append(f"{vert_offset + vertex_index}/{uv_offset + loop_index}")
            mesh_lines.append("f " + " ".join(face_tokens))
        for mat in mesh.materials:
            if mat and mat.name not in material_seen:
                material_seen.add(mat.name)
                color = mat.diffuse_color
                mtl_lines.extend([f"newmtl {mat.name.replace(' ', '_')}",
                                  f"Kd {color[0]:.5f} {color[1]:.5f} {color[2]:.5f}",
                                  "Ka 0.04 0.04 0.04", "Ns 60", ""])
                if mat.name == "Status display texture":
                    mtl_lines[-1:-1] = ["map_Kd ../textures/status_display.png"]
        vert_offset += len(mesh.vertices)
        uv_offset += len(mesh.loops)
        ev.to_mesh_clear()
    obj_path.write_text("\n".join(mesh_lines) + "\n")
    mtl_path.write_text("\n".join(mtl_lines))

# Render after asset export and then save render settings into the blend.
bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{NAME}.blend"))
print(f"Wrote Blender-authored asset to {OUT}")
