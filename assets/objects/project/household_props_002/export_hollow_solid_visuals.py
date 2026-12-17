"""Export the cup and bottle visuals from their published hollow tetra meshes.

Run with Blender 4.5: ``blender -b --python export_hollow_solid_visuals.py``.
This only writes the two corresponding GLB/USD visuals. The source textures
remain in each asset's ``textures`` directory.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ASSETS = (
    ("empty_paper_cup_001", "warm_white_paper_base_color.png", 0.85, 1.0),
    ("empty_pet_bottle_001", "clear_blue_pet_base_color.png", 0.25, 0.5),
)


def export_asset(name: str, texture_name: str, roughness: float, alpha: float) -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    folder = PROJECT / name
    source = folder / "physics" / f"{name}_hollow_tetrahedral.npz"
    with np.load(source) as mesh_data:
        vertices = np.asarray(mesh_data["vertices_m"], dtype=np.float64)
        faces = np.asarray(mesh_data["surface_triangles"], dtype=np.int32)
    mesh = bpy.data.meshes.new(name + "_hollow_tetrahedral_surface")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new(name + "_solid_wall", mesh)
    bpy.context.collection.objects.link(obj)

    material = bpy.data.materials.new(name + "_textured")
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Alpha"].default_value = alpha
    texture = material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(folder / "textures" / texture_name), check_existing=True)
    material.node_tree.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
    if alpha < 1.0:
        material.surface_render_method = "BLENDED"
    mesh.materials.append(material)

    uv = mesh.uv_layers.new(name="UVMap")
    low_z = float(vertices[:, 2].min())
    z_span = max(float(np.ptp(vertices[:, 2])), 1.e-9)
    for polygon in mesh.polygons:
        indices = list(polygon.loop_indices)
        points = [vertices[mesh.loops[i].vertex_index] for i in indices]
        angles = [(math.atan2(p[1], p[0]) / (2.0 * math.pi)) % 1.0 for p in points]
        if max(angles) - min(angles) > 0.5:
            angles = [a + 1.0 if a < 0.5 else a for a in angles]
        for loop, point, angle in zip(indices, points, angles, strict=True):
            uv.data[loop].uv = (float(angle), float((point[2] - low_z) / z_span))
        polygon.use_smooth = True

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=str(folder / f"{name}.glb"),
                              export_format="GLB", use_selection=True)
    bpy.ops.wm.usd_export(filepath=str(folder / f"{name}.usdc"),
                          selected_objects_only=True, export_materials=True)


for specification in ASSETS:
    export_asset(*specification)
