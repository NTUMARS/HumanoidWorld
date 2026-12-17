"""Transfer existing source textures to the compact deformable USD previews.

The collision/solver surfaces in surface.npz are deliberately left unchanged.
Run this after build_soft_assets.py when rebuilding the assets.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.spatial import cKDTree


REPO = Path(__file__).resolve().parents[4]
SOURCE = REPO.parent / "g1_kitchen"
OUTPUT = Path(__file__).resolve().parent


def kitchen_sources():
    sys.path.insert(0, str(SOURCE / "src"))
    from simple_newton.engine.kitchen_bundle_scene import kitchen_xml
    from simple_newton.engine.soft_props import split_soft_geometry
    from simple_newton.runtime.project_catalog import asset_file

    definition = json.loads((SOURCE / "configs/scenes/g1_kitchen_001.json").read_text())
    wanted = {
        "iros_crumpled_paper_000": 1000,
        "iros_paper_cup_000": 600,
        "benchmark_beverage_bottle_023": 800,
        "benchmark_disposable_paper_cup_packaging_bag_000": 1100,
        "iros_beverage_bottle_002": 1000,
        "benchmark_carton_000": 364,
    }
    definition["instances"] = [item for item in definition["instances"] if item["name"] in wanted]
    for item in definition["instances"]:
        item["physics_faces"] = wanted[item["name"]]
    xml = kitchen_xml(asset_file(definition["background_asset"], "physics_mjcf"), definition)
    _, props = split_soft_geometry(xml, definition, "/World/source")
    for prop in props:
        if not prop.texture_file:
            continue  # The source paper envelope has no image texture.
        physical = prop.vertices - prop.origin
        offset = np.array([
            (physical[:, 0].min() + physical[:, 0].max()) / 2,
            (physical[:, 1].min() + physical[:, 1].max()) / 2,
            physical[:, 2].min(),
        ])
        visual = prop.visual_vertices if prop.visual_vertices is not None else prop.vertices
        faces = prop.visual_faces if prop.visual_faces is not None else prop.faces
        yield (prop.key, visual - prop.origin - offset, faces,
               prop.face_uv.reshape(-1, 3, 2), Path(prop.texture_file), True)


def project_sources():
    for name in ("tennis_ball_001", "table_tennis_ball_001", "square_storage_box_001"):
        folder = REPO / "assets/objects/project" / name
        if name == "square_storage_box_001":
            mesh = trimesh.load(folder / f"{name}.obj", force="mesh")
            mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
            vertices = np.asarray(mesh.vertices)
        else:
            mesh = trimesh.load(folder / f"{name}.glb", force="mesh")
            # The source GLB is Y-up; the compact surface is Z-up.
            raw = np.asarray(mesh.vertices)
            vertices = raw[:, [0, 2, 1]] * np.array([1., -1., 1.])
        vertices = vertices - np.array([
            (vertices[:, 0].min() + vertices[:, 0].max()) / 2,
            (vertices[:, 1].min() + vertices[:, 1].max()) / 2,
            vertices[:, 2].min(),
        ])
        faces = np.asarray(mesh.faces)
        uv = np.asarray(mesh.visual.uv)[faces]
        texture = folder / "textures" / f"{name}_base_color.png"
        yield name, vertices, faces, uv, texture, False


def transfer_uv(target_vertices, target_faces, source_vertices, source_faces, source_uv):
    """Project low-poly face corners onto nearby source triangles and interpolate UVs."""
    source_triangles = np.asarray(source_vertices, dtype=np.float64)[source_faces]
    centers = source_triangles.mean(axis=1)
    tree = cKDTree(centers)
    target_triangles = np.asarray(target_vertices, dtype=np.float64)[target_faces]
    # A small inset avoids choosing the wrong side of UV seams at shared edges.
    points = (.985 * target_triangles + .015 * target_triangles.mean(axis=1)[:, None, :]).reshape(-1, 3)
    output = np.empty((len(points), 2), dtype=np.float64)
    residual = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 256):
        chunk = points[start:start + 256]
        _, ids = tree.query(chunk, k=min(64, len(source_triangles)))
        ids = np.atleast_2d(ids)
        if ids.shape[0] != len(chunk):
            ids = ids.T
        candidates = source_triangles[ids].reshape(-1, 3, 3)
        repeated = np.repeat(chunk, ids.shape[1], axis=0)
        closest = trimesh.triangles.closest_point(candidates, repeated)
        distances = np.sum((closest - repeated) ** 2, axis=1).reshape(len(chunk), -1)
        best = np.argmin(distances, axis=1)
        chosen_ids = ids[np.arange(len(chunk)), best]
        chosen_triangles = source_triangles[chosen_ids]
        chosen_points = closest.reshape(len(chunk), -1, 3)[np.arange(len(chunk)), best]
        barycentric = trimesh.triangles.points_to_barycentric(chosen_triangles, chosen_points)
        output[start:start + len(chunk)] = np.einsum("ij,ijk->ik", barycentric, source_uv[chosen_ids])
        residual[start:start + len(chunk)] = np.sqrt(distances[np.arange(len(chunk)), best])
    if not np.isfinite(output).all():
        raise ValueError("UV projection produced invalid coordinates")
    return output, residual


def write_texture(name, source_vertices, source_faces, source_uv, source_texture, flip_v):
    folder = OUTPUT / name
    data = np.load(folder / "surface.npz")
    vertices, faces = data["vertices_m"], data["triangles"]
    if name == "square_storage_box_001" and np.array_equal(faces, source_faces):
        uv = source_uv.reshape(-1, 2).copy()
        residual = np.zeros(len(uv))
    else:
        uv, residual = transfer_uv(vertices, faces, source_vertices, source_faces, source_uv)
    if flip_v:
        uv[:, 1] = 1. - uv[:, 1]  # MuJoCo's source images have the opposite V convention.

    texture_dir = folder / "textures"
    texture_dir.mkdir(exist_ok=True)
    destination = texture_dir / "base_color.png"
    with Image.open(source_texture) as image:
        image = image.convert("RGB")
        if max(image.size) > 2048:
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        image.save(destination, optimize=True)

    stage = Usd.Stage.Open(str(folder / "visual.usda"))
    mesh = UsdGeom.Mesh.Get(stage, "/World/soft_surface")
    shader = UsdShade.Shader.Get(stage, "/World/soft_material/surface")
    if not mesh or not shader or len(uv) != len(faces) * 3:
        raise ValueError(f"{name}: USD surface or face-corner UV count mismatch")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    ).Set([Gf.Vec2f(*map(float, point)) for point in uv])
    reader = UsdShade.Shader.Define(stage, "/World/soft_material/uv")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, "/World/soft_material/texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("textures/base_color.png")
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    for axis in ("wrapS", "wrapT"):
        texture.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.GetInput("diffuseColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
    stage.GetRootLayer().Save()

    manifest_path = folder / "asset.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["base_color_texture"] = str(destination.relative_to(REPO))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{name}: {len(faces)} triangles, texture {image.size}, UV max projection {residual.max():.4f} m", flush=True)


def main():
    for source in (*kitchen_sources(), *project_sources()):
        write_texture(*source)


if __name__ == "__main__":
    main()
