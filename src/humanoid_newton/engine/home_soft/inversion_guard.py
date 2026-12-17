# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Pinned Newton 1.5.1 VBD tile elasticity solve with an inversion guard on each vertex step.

The compression barrier (compression_barrier.py, a finite quadratic penalty below its volume ratio J0) cannot stop an
INSPIRE pinch from turning a thin seam cell over within one frame: task b4's carry and release turned single
tetrahedra over in about 1 of 30 episodes (all in the pinched seam; no hand point inside the volume). Real fill
densifies and never turns inside out.

Project modification: after the vertex's Newton step dx = H^-1 f, the step is scaled by the first of 1, 1/2, 1/4, 1/8
and 0 for which no adjacent tetrahedron ends below ``GUARD_J`` while also below its current volume ratio (a step
never pushes a cell further towards inversion past the guard; it may always open one). Vertices of one colour share
no tetrahedron, so the check reads the other vertices' current positions as VBD's update does. Contacts then hold the
particle where the guard stops it (the hand meets the densified seam instead of crushing it through).

Opt-in per asset (physics ``inversion_guard``: {volume_ratio}), installed by SoftVolumeSolver after the compression
barrier and before any launch; G1_INVERSION_GUARD=<volume ratio> or 0 overrides it for process-isolated A/B tests.
Original kernel: newton/_src/solvers/vbd/particle_vbd_kernels.py solve_elasticity_tile at installed 1.5.1 (source
hash checked).
"""
import hashlib
import inspect
import os

import warp as wp
from newton._src.solvers.vbd import particle_vbd_kernels as native
from newton._src.solvers.vbd.particle_vbd_kernels import (
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    MeshAdjacencyData,
    ParticleFlags,
    evaluate_dihedral_angle_based_bending_force_hessian,
    evaluate_neo_hookean_membrane_force_hessian,
    get_vertex_adjacent_edge_id_order,
    get_vertex_adjacent_face_id_order,
    get_vertex_adjacent_tet_id_order,
    get_vertex_num_adjacent_edges,
    get_vertex_num_adjacent_faces,
    get_vertex_num_adjacent_tets,
)

EXPECTED_NATIVE_SHA256 = '65aaf1b2e85a5c2c04ac57aa3ee03d25c59fe456d6229058be3be09d065277b0'  # 1.5.1 tile kernel
GUARD_J = wp.constant(0.05)
# rebound by install_inversion_guard to the process's current tetrahedron energy (the compression barrier's, if any)
evaluate_volumetric_neo_hookean_force_and_hessian = native.evaluate_volumetric_neo_hookean_force_and_hessian


@wp.func
def _tet_ratio(tet: int, vertex: int, p: wp.vec3, pos: wp.array[wp.vec3], tet_indices: wp.array2d[wp.int32],
               dm_inv: wp.mat33):
    """Volume ratio det(Ds Dm^-1) of a tetrahedron with ``vertex`` at ``p``."""
    i0 = tet_indices[tet, 0]
    i1 = tet_indices[tet, 1]
    i2 = tet_indices[tet, 2]
    i3 = tet_indices[tet, 3]
    v0 = pos[i0]
    v1 = pos[i1]
    v2 = pos[i2]
    v3 = pos[i3]
    if i0 == vertex:
        v0 = p
    if i1 == vertex:
        v1 = p
    if i2 == vertex:
        v2 = p
    if i3 == vertex:
        v3 = p
    a = v1 - v0
    b = v2 - v0
    c = v3 - v0
    ds = wp.mat33(a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2])
    return wp.determinant(ds*dm_inv)


@wp.func
def _guarded_step(particle_index: int, dx: wp.vec3, pos: wp.array[wp.vec3], tet_indices: wp.array2d[wp.int32],
                  tet_poses: wp.array[wp.mat33], particle_adjacency: MeshAdjacencyData):
    """The largest of 1, 1/2, 1/4, 1/8, 0 times ``dx`` that turns no adjacent tetrahedron below GUARD_J."""
    num_adj_tets = get_vertex_num_adjacent_tets(particle_adjacency, particle_index)
    p = pos[particle_index]
    scale = float(1.0)
    attempt = int(0)
    accepted = bool(False)
    while attempt < 4 and not accepted:
        ok = bool(True)
        k = int(0)
        while k < num_adj_tets:
            tet, order = get_vertex_adjacent_tet_id_order(particle_adjacency, particle_index, k)
            j_new = _tet_ratio(tet, particle_index, p + scale*dx, pos, tet_indices, tet_poses[tet])
            if j_new < GUARD_J:
                j_now = _tet_ratio(tet, particle_index, p, pos, tet_indices, tet_poses[tet])
                if j_new < j_now:
                    ok = False
            k += 1
        if ok:
            accepted = True
        else:
            scale = scale*0.5
            attempt += 1
    if not accepted:
        scale = 0.0
    return scale*dx


@wp.kernel
def solve_elasticity_tile_guarded(
    dt: float,
    particle_ids_in_color: wp.array[wp.int32],
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    mass: wp.array[float],
    inertia: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    tri_areas: wp.array[float],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angles: wp.array[float],
    edge_rest_length: wp.array[float],
    edge_bending_properties: wp.array2d[float],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    particle_adjacency: MeshAdjacencyData,
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
    # output
    particle_displacements: wp.array[wp.vec3],
):
    # native 1.5.1 solve_elasticity_tile (debug printing left out); the guard is the last block
    tid = wp.tid()
    block_idx = tid // TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
    thread_idx = tid % TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
    particle_index = particle_ids_in_color[block_idx]

    if not particle_flags[particle_index] & ParticleFlags.ACTIVE or mass[particle_index] == 0:
        if thread_idx == 0:
            particle_displacements[particle_index] = wp.vec3(0.0)
        return

    dt_sqr_reciprocal = 1.0 / (dt * dt)
    f = wp.vec3(0.0)
    h = wp.mat33(0.0)
    batch_counter = wp.int32(0)

    if tri_indices.shape[0] > 0:
        num_adj_faces = get_vertex_num_adjacent_faces(particle_adjacency, particle_index)
        while batch_counter + thread_idx < num_adj_faces:
            adj_tri_counter = thread_idx + batch_counter
            batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
            tri_index, vertex_order = get_vertex_adjacent_face_id_order(
                particle_adjacency, particle_index, adj_tri_counter
            )
            if tri_materials[tri_index, 0] > 0.0 or tri_materials[tri_index, 1] > 0.0:
                f_tri, h_tri = evaluate_neo_hookean_membrane_force_hessian(
                    tri_index, vertex_order, pos, pos_prev, tri_indices, tri_poses[tri_index], tri_areas[tri_index],
                    tri_materials[tri_index, 0], tri_materials[tri_index, 1], tri_materials[tri_index, 2], dt,
                )
                f += f_tri
                h += h_tri

    if edge_indices.shape[0] > 0:
        batch_counter = wp.int32(0)
        num_adj_edges = get_vertex_num_adjacent_edges(particle_adjacency, particle_index)
        while batch_counter + thread_idx < num_adj_edges:
            adj_edge_counter = batch_counter + thread_idx
            batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
            nei_edge_index, vertex_order_on_edge = get_vertex_adjacent_edge_id_order(
                particle_adjacency, particle_index, adj_edge_counter
            )
            if edge_bending_properties[nei_edge_index, 0] > 0.0:
                f_edge, h_edge = evaluate_dihedral_angle_based_bending_force_hessian(
                    nei_edge_index, vertex_order_on_edge, pos, pos_prev, edge_indices, edge_rest_angles,
                    edge_rest_length, edge_bending_properties[nei_edge_index, 0],
                    edge_bending_properties[nei_edge_index, 1], dt,
                )
                f += f_edge
                h += h_edge

    if tet_indices.shape[0] > 0:
        batch_counter = wp.int32(0)
        num_adj_tets = get_vertex_num_adjacent_tets(particle_adjacency, particle_index)
        while batch_counter + thread_idx < num_adj_tets:
            adj_tet_counter = batch_counter + thread_idx
            batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
            nei_tet_index, vertex_order_on_tet = get_vertex_adjacent_tet_id_order(
                particle_adjacency, particle_index, adj_tet_counter
            )
            if tet_materials[nei_tet_index, 0] > 0.0 or tet_materials[nei_tet_index, 1] > 0.0:
                f_tet, h_tet = evaluate_volumetric_neo_hookean_force_and_hessian(
                    nei_tet_index, vertex_order_on_tet, pos_prev, pos, tet_indices, tet_poses[nei_tet_index],
                    tet_materials[nei_tet_index, 0], tet_materials[nei_tet_index, 1],
                    tet_materials[nei_tet_index, 2], dt,
                )
                f += f_tet
                h += h_tet

    f_tile = wp.tile(f, preserve_type=True)
    h_tile = wp.tile(h, preserve_type=True)
    f_total = wp.tile_reduce(wp.add, f_tile)[0]
    h_total = wp.tile_reduce(wp.add, h_tile)[0]

    if thread_idx == 0:
        h_total = (
            h_total
            + mass[particle_index] * dt_sqr_reciprocal * wp.identity(n=3, dtype=float)
            + particle_hessians[particle_index]
        )
        if abs(wp.determinant(h_total)) > 1e-8:
            h_inv = wp.inverse(h_total)
            f_total = (
                f_total
                + mass[particle_index] * (inertia[particle_index] - pos[particle_index]) * (dt_sqr_reciprocal)
                + particle_forces[particle_index]
            )
            dx = h_inv * f_total
            if tet_indices.shape[0] > 0:  # project modification: the inversion guard
                dx = _guarded_step(particle_index, dx, pos, tet_indices, tet_poses, particle_adjacency)
            particle_displacements[particle_index] = particle_displacements[particle_index] + dx


def native_source_sha256():
    return hashlib.sha256(inspect.getsource(native.solve_elasticity_tile.func).encode()).hexdigest()


def install_inversion_guard(volume_ratio):
    """Replace this process's VBD tile elasticity kernel with the guarded one (``volume_ratio``: GUARD_J), never the
    installed source files. Call after install_compression_barrier and before any VBD launch. The env var
    G1_INVERSION_GUARD (a volume ratio, or 0 to leave the native kernel) overrides the asset's value."""
    global GUARD_J, evaluate_volumetric_neo_hookean_force_and_hessian
    override = os.environ.get('G1_INVERSION_GUARD')
    if override is not None:
        volume_ratio = float(override)
    if not volume_ratio:
        return False
    if native_source_sha256() != EXPECTED_NATIVE_SHA256:
        raise RuntimeError('Newton solve_elasticity_tile changed: re-derive inversion_guard.py before using it')
    from newton._src.solvers.vbd import solver_vbd
    GUARD_J = wp.constant(float(volume_ratio))
    evaluate_volumetric_neo_hookean_force_and_hessian = native.evaluate_volumetric_neo_hookean_force_and_hessian
    solver_vbd.solve_elasticity_tile = solve_elasticity_tile_guarded
    print(f'[inversion_guard] VBD tile elasticity guarded at volume ratio {float(volume_ratio)}', flush=True)
    return True

