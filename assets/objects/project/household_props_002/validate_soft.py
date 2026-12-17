"""Isolated Newton 1.5.1 cloth compile and elastic recovery smoke check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import newton
import numpy as np
import warp as wp


ASSETS = Path(__file__).resolve().parents[3]
DIRS = [ASSETS / "objects" / "project" / name for name in
        ("empty_paper_cup_001", "empty_pet_bottle_001")]
DIRS += [ASSETS / "articulated" / "project" / name for name in
         ("hardcover_book_001",)]


def run(folder, device="cpu", mesh_path=None):
    legacy = folder / "physics" / "material_surface_legacy.json"
    info_path = legacy if legacy.exists() else folder / "physics" / "material.json"
    info = json.loads(info_path.read_text())
    shell_path = Path(mesh_path) if mesh_path is not None else next((folder / "physics").glob("*_surface.npz"))
    shell = np.load(shell_path)
    points = np.asarray(shell["vertices_m"], dtype=np.float64)
    faces = np.asarray(shell["triangles"], dtype=np.int32)
    area = .5 * np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]],
                                      points[faces[:, 2]] - points[faces[:, 0]]), axis=1).sum()
    fixed = np.asarray(shell["fixed_vertices"], dtype=np.int32)
    if not len(fixed):
        fixed = np.flatnonzero(points[:, 2] < points[:, 2].min() + .0001)
    if folder.name == "hardcover_book_001":
        target = np.array([.065, 0., .023])
        axis = 2
    else:
        target = np.array([points[:, 0].max(), 0., points[:, 2].mean()])
        axis = 0
    index = int(np.argmin(np.linalg.norm(points - target, axis=1)))
    young, thick, nu = info["young_pa"], info["thickness_m"], info["poisson"]
    mu = young * thick / (2 * (1 + nu))
    lam = young * thick * nu / (1 - nu * nu)
    bending = young * thick ** 3 / (12 * (1 - nu * nu))
    builder = newton.ModelBuilder()
    builder.gravity = wp.vec3(0., 0., 0.)
    builder.add_cloth_mesh(pos=wp.vec3(0.), rot=wp.quat_identity(), scale=1.,
                           vertices=points, indices=faces.ravel(), vel=wp.vec3(0.),
                           density=info["mass_kg"] / area,
                           tri_ke=mu, tri_ka=lam, tri_kd=.001,
                           edge_ke=0., edge_kd=0.,
                           particle_radius=max(.0004, thick / 2))
    # VBD's edge coefficient is N; convert plate rigidity (N*m) by each
    # triangle pair's dual height, as in the project's shell_material helper.
    stencils = np.asarray(builder.edge_indices, dtype=np.int64)
    coeffs = np.zeros(len(stencils))
    valid = (stencils >= 0).all(axis=1)
    quad = points[stencils[valid]]
    length = np.linalg.norm(quad[:, 3] - quad[:, 2], axis=1)
    area_pair = .5 * (np.linalg.norm(np.cross(quad[:, 2]-quad[:, 0], quad[:, 3]-quad[:, 0]), axis=1)
                      + np.linalg.norm(np.cross(quad[:, 3]-quad[:, 1], quad[:, 2]-quad[:, 1]), axis=1))
    coeffs[valid] = bending / (area_pair / (3 * length))
    builder.edge_bending_properties[:] = [(float(k), float(k * .0002)) for k in coeffs]
    source_mass = float(sum(builder.particle_mass))
    for i in fixed:
        builder.particle_mass[int(i)] = 0.
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    q = state_in.particle_q.numpy()
    q[index, axis] += .005
    state_in.particle_q.assign(q)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=10,
        particle_vertex_contact_buffer_size=4096,
        rigid_body_particle_contact_buffer_size=4096)
    residual_history = []
    for _ in range(45):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, .002)
        state_in, state_out = state_out, state_in
        residual_history.append(abs(float(state_in.particle_q.numpy()[index, axis] - points[index, axis])))
    final = state_in.particle_q.numpy()
    residual = abs(float(final[index, axis] - points[index, axis]))
    result = {"asset": folder.name, "particles": model.particle_count,
              "triangles": model.tri_count, "fixed_for_fixture": int(len(fixed)),
              "authored_mass_kg": info["mass_kg"], "mesh_mass_kg": source_mass,
              "initial_probe_deflection_mm": 5.,
              "residual_after_90ms_mm": residual * 1000,
              "minimum_residual_after_10ms_mm": min(residual_history[5:]) * 1000,
              "recovering": bool(np.isfinite(residual) and min(residual_history[5:]) < .004)}
    if not result["recovering"]:
        raise RuntimeError(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--asset", choices=[path.name for path in DIRS])
    parser.add_argument("--mesh-path", type=Path)
    args = parser.parse_args()
    if args.mesh_path is not None and args.asset is None:
        parser.error("--mesh-path requires --asset")
    for path in DIRS:
        if args.asset is None or path.name == args.asset:
            print(json.dumps(run(path, device=args.device, mesh_path=args.mesh_path)), flush=True)
