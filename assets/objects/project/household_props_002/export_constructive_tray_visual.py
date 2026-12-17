"""Export the rigid PP tray visual and its one-body USD collision assembly."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import bpy
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade


ASSETS = Path(__file__).resolve().parents[3]
SHARED = Path(__file__).resolve().parent
TRAY = ASSETS / "objects/project/empty_pp_tray_001"
BLEND = SHARED / "household_props_002.blend"
PHYSICS = TRAY / "physics/empty_pp_tray_001_rigid_surface.npz"
RIGID = TRAY / "physics/material.json"

bpy.ops.wm.open_mainfile(filepath=str(BLEND))
data = np.load(PHYSICS)
vertices = data["vertices_m"]
faces = data["triangles"]
coll = bpy.data.collections.get("empty_pp_tray_001")
if coll is None:
    raise RuntimeError("The shared Blender source has no tray collection")
for obj in list(coll.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
mesh = bpy.data.meshes.new("empty_pp_tray_001_constructive_mesh")
mesh.from_pydata(vertices.tolist(), [], faces.tolist())
mesh.update()
obj = bpy.data.objects.new("empty_pp_tray_001_constructive", mesh)
coll.objects.link(obj)
uv = mesh.uv_layers.new(name="UVMap")
for polygon in mesh.polygons:
    for loop_index in polygon.loop_indices:
        x, y, _ = vertices[mesh.loops[loop_index].vertex_index]
        uv.data[loop_index].uv = (float(x / .37 + .5), float(y / .29 + .5))

texture_dir = TRAY / "textures"
texture_dir.mkdir(parents=True, exist_ok=True)
texture = texture_dir / "graphite_pp_base_color.png"
shutil.copy2(SHARED / "textures/graphite_pp_base_color.png", texture)
material = bpy.data.materials.get("graphite_pp_constructive")
if material is None:
    source_material = bpy.data.materials.get("graphite_pp")
    if source_material is None:
        raise RuntimeError("The shared Blender source has no graphite PP material")
    material = source_material.copy()
    material.name = "graphite_pp_constructive"
for node in material.node_tree.nodes:
    if node.type == "TEX_IMAGE":
        node.image = bpy.data.images.load(str(texture), check_existing=False)
        node.image.filepath = str(texture)
mesh.materials.append(material)

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(BLEND))
bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.ops.export_scene.gltf(filepath=str(TRAY / "empty_pp_tray_001.glb"),
                          export_format="GLB", use_selection=True)
bpy.ops.wm.usd_export(filepath=str(TRAY / "empty_pp_tray_001.usdc"),
                      selected_objects_only=True, export_materials=True)
stage = Usd.Stage.Open(str(TRAY / "empty_pp_tray_001.usdc"))
root = stage.GetDefaultPrim()
if not root:
    raise RuntimeError("Exported tray USD has no default prim")
rigid = json.loads(RIGID.read_text())
UsdPhysics.RigidBodyAPI.Apply(root)
mass = UsdPhysics.MassAPI.Apply(root)
mass.CreateMassAttr(rigid["mass_kg"])
mass.CreateCenterOfMassAttr(Gf.Vec3f(*rigid["center_of_mass_m"]))
mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*rigid["diagonal_inertia_kg_m2"]))
physics_material = UsdShade.Material.Define(
    stage, f"{root.GetPath()}/physics_materials/polypropylene")
friction = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
friction.CreateStaticFrictionAttr(rigid["contact_friction_coefficient"])
friction.CreateDynamicFrictionAttr(rigid["contact_friction_coefficient"])
for box in rigid["collision_boxes_m"]:
    size = box["size_m"]
    center = [origin + extent / 2 for origin, extent in
              zip(box["origin_m"], size)]
    box_xform = UsdGeom.Xform.Define(stage, f"{root.GetPath()}/physics/{box['name']}")
    box_xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    box_xform.AddScaleOp().Set(Gf.Vec3f(*size))
    box_xform.MakeInvisible()
    cube = UsdGeom.Cube.Define(stage, f"{box_xform.GetPath()}/shape")
    cube.CreateSizeAttr(1.)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
        physics_material, materialPurpose="physics")
stage.GetRootLayer().Save()
print(f"Exported {len(vertices)} vertices, {len(faces)} faces to {TRAY}")
