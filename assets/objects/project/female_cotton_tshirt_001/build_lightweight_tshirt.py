"""Bake a border-preserving, simulation-ready LOD of the Style3D T-shirt."""

from pathlib import Path

import fast_simplification
import numpy as np
from pxr import Usd
from scipy.spatial import cKDTree

import newton.usd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source" / "style3d" / "garments" / "Female_T_Shirt.usd"
DESTINATION = ROOT / "Female_T_Shirt_light.clothmesh"
TARGET_TRIANGLES = 8000


def triangle_normals(triangles):
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    return normals / np.maximum(lengths[:, None], 1.0e-12)


def panel_areas(triangles):
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    return 0.5 * (edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])


def spatial_areas(triangles):
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    return 0.5 * np.linalg.norm(np.cross(edge_a, edge_b), axis=1)


def map_panel_uvs(vertices, faces, source_triangles, source_uvs):
    """Transfer each output face to nearby source paper-pattern coordinates."""
    output_triangles = vertices[faces]
    source_centers = source_triangles.mean(axis=1)
    output_centers = output_triangles.mean(axis=1)
    source_normals = triangle_normals(source_triangles)
    output_normals = triangle_normals(output_triangles)
    distances, candidates = cKDTree(source_centers).query(output_centers, k=16, workers=-1)
    normal_match = np.einsum("ij,ikj->ik", output_normals, source_normals[candidates])
    cost = distances**2 + (0.015 * (1.0 - normal_match)) ** 2
    chosen = candidates[np.arange(len(faces)), np.argmin(cost, axis=1)]

    source_origin = source_triangles[chosen, 0]
    edge_u = source_triangles[chosen, 1] - source_origin
    edge_v = source_triangles[chosen, 2] - source_origin
    relative = output_triangles - source_origin[:, None, :]
    uu = np.einsum("ij,ij->i", edge_u, edge_u)
    uv = np.einsum("ij,ij->i", edge_u, edge_v)
    vv = np.einsum("ij,ij->i", edge_v, edge_v)
    ru = np.einsum("fkj,fj->fk", relative, edge_u)
    rv = np.einsum("fkj,fj->fk", relative, edge_v)
    denominator = np.maximum(uu * vv - uv * uv, 1.0e-20)[:, None]
    beta = (ru * vv[:, None] - rv * uv[:, None]) / denominator
    gamma = (rv * uu[:, None] - ru * uv[:, None]) / denominator
    selected_uvs = source_uvs[chosen]
    result = (
        selected_uvs[:, 0, None, :]
        + beta[:, :, None] * (selected_uvs[:, 1] - selected_uvs[:, 0])[:, None, :]
        + gamma[:, :, None] * (selected_uvs[:, 2] - selected_uvs[:, 0])[:, None, :]
    )

    signed_area = panel_areas(result)
    if np.any(signed_area <= 1.0e-12):
        raise ValueError(f"{np.count_nonzero(signed_area <= 1.0e-12)} invalid panel triangles after transfer")
    return result.astype(np.float32)


def main():
    stage = Usd.Stage.Open(str(SOURCE))
    prim = stage.GetPrimAtPath("/Root/Female_T_Shirt/Root_Garment")
    mesh, uv_indices = newton.usd.get_mesh(
        prim, load_uvs=True, preserve_facevarying_uvs=True, return_uv_indices=True
    )
    source_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    source_faces = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
    source_uvs = np.asarray(mesh.uvs, dtype=np.float64)[np.asarray(uv_indices).reshape(-1, 3)] * 1.0e-3

    vertices, faces = fast_simplification.simplify(
        source_vertices, source_faces, target_count=TARGET_TRIANGLES, preserve_border=True
    )
    faces = faces.astype(np.int32)
    panel_uvs = map_panel_uvs(vertices, faces, source_vertices[source_faces], source_uvs)

    visual_uvs = np.zeros((len(vertices), 2), dtype=np.float32)
    np.add.at(visual_uvs, faces.reshape(-1), panel_uvs.reshape(-1, 2))
    counts = np.bincount(faces.reshape(-1), minlength=len(vertices))
    visual_uvs /= np.maximum(counts[:, None], 1)
    visual_uvs *= 8.0

    # A curated asset payload uses the project's .clothmesh extension; the
    # container is NumPy's compressed NPZ format and loads through np.load.
    with DESTINATION.open("wb") as destination:
        np.savez_compressed(
            destination,
            vertices=vertices.astype(np.float32),
            indices=faces,
            panel_verts=panel_uvs.reshape(-1, 2),
            panel_indices=np.arange(faces.size, dtype=np.int32).reshape(-1, 3),
            visual_uvs=visual_uvs,
        )
    print(f"{len(source_vertices)} vertices / {len(source_faces)} faces -> {len(vertices)} vertices / {len(faces)} faces")
    print(f"Panel area: {panel_areas(source_uvs).sum():.4f} -> {panel_areas(panel_uvs).sum():.4f} m^2")
    source_ratio = spatial_areas(source_vertices[source_faces]) / panel_areas(source_uvs)
    light_ratio = spatial_areas(vertices[faces]) / panel_areas(panel_uvs)
    print(f"3D / panel area ratio (median, p95, p99): {np.percentile(source_ratio, [50, 95, 99])} -> {np.percentile(light_ratio, [50, 95, 99])}")
    print(f"Saved {DESTINATION} ({DESTINATION.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
