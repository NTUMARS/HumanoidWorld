#!/usr/bin/env python3
"""Build a 1000-vertex tennis ball surface mesh and its interior tetrahedral mesh."""
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parent
RADIUS = 0.0335
SURFACE_VERTICES = 1000
MASS_KG = 0.0577


def fibonacci_sphere(count: int) -> np.ndarray:
    i = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / count
    angle = np.pi * (3.0 - np.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z * z)
    return np.column_stack((r * np.cos(angle), r * np.sin(angle), z))


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    outer = fibonacci_sphere(SURFACE_VERTICES) * RADIUS
    hull = ConvexHull(outer)
    faces = hull.simplices.astype(np.int32)
    # A center fan gives a closed, volumetric tetrahedral mesh while retaining
    # exactly 1000 vertices on the visible/contact surface.
    points = np.vstack((outer, np.zeros((1, 3))))
    center = SURFACE_VERTICES
    tets = np.column_stack((faces, np.full(len(faces), center, dtype=np.int32)))
    signed = np.einsum(
        "ij,ij->i",
        np.cross(points[tets[:, 1]] - points[tets[:, 0]], points[tets[:, 2]] - points[tets[:, 0]]),
        points[tets[:, 3]] - points[tets[:, 0]],
    )
    flip = signed < 0
    flipped = tets[flip].copy()
    flipped[:, [1, 2]] = flipped[:, [2, 1]]
    tets[flip] = flipped
    np.savez_compressed(ROOT / "tennis_ball_1000mesh.npz", points_m=points, tets=tets)
    with (ROOT / "tennis_ball_1000mesh.obj").open("w", encoding="utf-8") as f:
        f.write("# Project-authored 1000-vertex soft tennis-ball surface mesh\n")
        for x, y, z in outer:
            f.write(f"v {x:.9f} {y:.9f} {z + RADIUS:.9f}\n")
        for a, b, c in faces + 1:
            f.write(f"f {a} {b} {c}\n")
    volume = np.abs(signed).sum() / 6.0
    print(f"surface_vertices={len(outer)} surface_triangles={len(faces)}")
    print(f"volume_tets={len(tets)} interior_vertices=1 mass_kg={MASS_KG}")
    print(f"volume_m3={volume:.9g} effective_density_kg_m3={MASS_KG / volume:.2f}")


if __name__ == "__main__":
    main()
