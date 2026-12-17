#!/usr/bin/env python3
"""Build an equivalent soft volume mesh for a ping-pong ball (1000 surface vertices + centre)."""
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parent
SURFACE_VERTICES = 1000
RADIUS_M = 0.020
MASS_KG = 0.0027


def fibonacci_sphere(count: int) -> np.ndarray:
    i = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / count
    theta = np.pi * (3.0 - np.sqrt(5.0)) * i
    radial = np.sqrt(1.0 - z * z)
    return np.column_stack((radial * np.cos(theta), radial * np.sin(theta), z))


def main() -> None:
    outer = fibonacci_sphere(SURFACE_VERTICES) * RADIUS_M
    faces = ConvexHull(outer).simplices.astype(np.int32)
    points = np.vstack((outer, np.zeros((1, 3))))
    tets = np.column_stack((faces, np.full(len(faces), SURFACE_VERTICES, dtype=np.int32)))
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    signed = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    flip = signed < 0
    tets[flip, 1], tets[flip, 2] = tets[flip, 2].copy(), tets[flip, 1].copy()
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    signed = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    volumes = np.abs(signed) / 6.0
    masses = np.zeros(len(points), dtype=np.float64)
    for corner in range(4):
        np.add.at(masses, tets[:, corner], volumes / 4.0)
    masses = (masses / masses.sum() * MASS_KG).astype(np.float32)

    np.savez_compressed(
        ROOT / "table_tennis_ball_1000mesh.npz", points_m=points, tets=tets,
        surface_triangles=faces, surface_count=np.array(SURFACE_VERTICES),
        particle_masses_kg=masses,
    )
    with (ROOT / "table_tennis_ball_1000mesh.obj").open("w", encoding="utf-8") as f:
        f.write("# 1000-vertex soft ping-pong-ball equivalent volume mesh surface\n")
        for x, y, z in outer:
            f.write(f"v {x:.9f} {y:.9f} {z + RADIUS_M:.9f}\n")
        for i, j, k in faces + 1:
            f.write(f"f {i} {j} {k}\n")
    print(f"surface_vertices={len(outer)} surface_triangles={len(faces)}")
    print(f"particles={len(points)} tetrahedra={len(tets)}")
    print(f"mass_kg={masses.sum():.6f} inverted_tets={(signed <= 0).sum()}")


if __name__ == "__main__":
    main()
