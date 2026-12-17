# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Pinned Newton 1.5.1 bending function with a periodic elastic residual.

Project modification: wrap theta minus rest angle, as the upstream function
already does for damping. Derivatives and the positive Hessian are unchanged.
Adapter is source-hash guarded, installed before any VBD graph capture.
G1_PERIODIC_BENDING=0 preserves the unmodified baseline for process-isolated A/B tests.
Original: newton/_src/solvers/vbd/particle_vbd_kernels.py at installed 1.5.1.
"""
import hashlib
import inspect
import warp as wp
from newton._src.solvers.vbd import particle_vbd_kernels as native
from newton._src.solvers.vbd.particle_vbd_kernels import (
    compute_normalized_vector_derivative, compute_angle_derivative,
)

@wp.func
def evaluate_periodic_bending(
    bending_index: int,
    v_order: int,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angle: wp.array[float],
    edge_rest_length: wp.array[float],
    stiffness: float,
    damping: float,
    dt: float,
):
    # Skip invalid edges (boundary edges with missing opposite vertices)
    if edge_indices[bending_index, 0] == -1 or edge_indices[bending_index, 1] == -1:
        return wp.vec3(0.0), wp.mat33(0.0)

    eps = 1.0e-6

    vi0 = edge_indices[bending_index, 0]
    vi1 = edge_indices[bending_index, 1]
    vi2 = edge_indices[bending_index, 2]
    vi3 = edge_indices[bending_index, 3]

    x0 = pos[vi0]  # opposite 0
    x1 = pos[vi1]  # opposite 1
    x2 = pos[vi2]  # edge start
    x3 = pos[vi3]  # edge end

    # Compute edge vectors
    x02 = x2 - x0
    x03 = x3 - x0
    x13 = x3 - x1
    x12 = x2 - x1
    e = x3 - x2

    # Compute normals
    n1 = wp.cross(x02, x03)
    n2 = wp.cross(x13, x12)

    n1_norm = wp.length(n1)
    n2_norm = wp.length(n2)
    e_norm = wp.length(e)

    # Early exit for degenerate cases
    if n1_norm < eps or n2_norm < eps or e_norm < eps:
        return wp.vec3(0.0), wp.mat33(0.0)

    n1_hat = n1 / n1_norm
    n2_hat = n2 / n2_norm
    e_hat = e / e_norm

    sin_theta = wp.dot(wp.cross(n1_hat, n2_hat), e_hat)
    cos_theta = wp.dot(n1_hat, n2_hat)
    theta = wp.atan2(sin_theta, cos_theta)

    k = stiffness * edge_rest_length[bending_index]
    angle_error = theta - edge_rest_angle[bending_index]
    angle_error = wp.atan2(wp.sin(angle_error), wp.cos(angle_error))
    dE_dtheta = k * angle_error

    # Pre-compute skew matrices (shared across all angle derivative computations)
    skew_e = wp.skew(e)
    skew_x03 = wp.skew(x03)
    skew_x02 = wp.skew(x02)
    skew_x13 = wp.skew(x13)
    skew_x12 = wp.skew(x12)
    skew_n1 = wp.skew(n1_hat)
    skew_n2 = wp.skew(n2_hat)

    # Compute the derivatives of unit normals with respect to each vertex; required for computing angle derivatives
    dn1hat_dx0 = compute_normalized_vector_derivative(n1_norm, n1_hat, skew_e)
    dn2hat_dx0 = wp.mat33(0.0)

    dn1hat_dx1 = wp.mat33(0.0)
    dn2hat_dx1 = compute_normalized_vector_derivative(n2_norm, n2_hat, -skew_e)

    dn1hat_dx2 = compute_normalized_vector_derivative(n1_norm, n1_hat, -skew_x03)
    dn2hat_dx2 = compute_normalized_vector_derivative(n2_norm, n2_hat, skew_x13)

    dn1hat_dx3 = compute_normalized_vector_derivative(n1_norm, n1_hat, skew_x02)
    dn2hat_dx3 = compute_normalized_vector_derivative(n2_norm, n2_hat, -skew_x12)

    # Compute all angle derivatives (required for damping)
    dtheta_dx0 = compute_angle_derivative(
        n1_hat, n2_hat, e_hat, dn1hat_dx0, dn2hat_dx0, sin_theta, cos_theta, skew_n1, skew_n2
    )
    dtheta_dx1 = compute_angle_derivative(
        n1_hat, n2_hat, e_hat, dn1hat_dx1, dn2hat_dx1, sin_theta, cos_theta, skew_n1, skew_n2
    )
    dtheta_dx2 = compute_angle_derivative(
        n1_hat, n2_hat, e_hat, dn1hat_dx2, dn2hat_dx2, sin_theta, cos_theta, skew_n1, skew_n2
    )
    dtheta_dx3 = compute_angle_derivative(
        n1_hat, n2_hat, e_hat, dn1hat_dx3, dn2hat_dx3, sin_theta, cos_theta, skew_n1, skew_n2
    )

    # Use float masks for branch-free selection
    mask0 = float(v_order == 0)
    mask1 = float(v_order == 1)
    mask2 = float(v_order == 2)
    mask3 = float(v_order == 3)

    # Select the derivative for the current vertex without branching
    dtheta_dx = dtheta_dx0 * mask0 + dtheta_dx1 * mask1 + dtheta_dx2 * mask2 + dtheta_dx3 * mask3

    # Compute elastic force and hessian
    bending_force = -dE_dtheta * dtheta_dx
    bending_hessian = k * wp.outer(dtheta_dx, dtheta_dx)

    if damping > 0.0:
        inv_dt = 1.0 / dt
        x_prev0 = pos_anchor[vi0]
        x_prev1 = pos_anchor[vi1]
        x_prev2 = pos_anchor[vi2]
        x_prev3 = pos_anchor[vi3]

        x02_prev = x_prev2 - x_prev0
        x03_prev = x_prev3 - x_prev0
        x13_prev = x_prev3 - x_prev1
        x12_prev = x_prev2 - x_prev1
        e_prev = x_prev3 - x_prev2

        n1_prev_raw = wp.cross(x02_prev, x03_prev)
        n2_prev_raw = wp.cross(x13_prev, x12_prev)
        n1_prev_norm = wp.length(n1_prev_raw)
        n2_prev_norm = wp.length(n2_prev_raw)
        e_prev_norm = wp.length(e_prev)
        if n1_prev_norm < eps or n2_prev_norm < eps or e_prev_norm < eps:
            return bending_force, bending_hessian

        n1_prev = n1_prev_raw / n1_prev_norm
        n2_prev = n2_prev_raw / n2_prev_norm
        e_hat_prev = e_prev / e_prev_norm

        sin_theta_prev = wp.dot(wp.cross(n1_prev, n2_prev), e_hat_prev)
        cos_theta_prev = wp.dot(n1_prev, n2_prev)
        theta_prev = wp.atan2(sin_theta_prev, cos_theta_prev)

        dtheta = theta - theta_prev
        if dtheta > 3.141592653589793:
            dtheta = dtheta - 6.283185307179586
        elif dtheta < -3.141592653589793:
            dtheta = dtheta + 6.283185307179586

        dtheta_dt = dtheta * inv_dt

        rest_len = edge_rest_length[bending_index]
        damping_force = -damping * rest_len * dtheta_dt * dtheta_dx
        damping_hessian = damping * rest_len * inv_dt * wp.outer(dtheta_dx, dtheta_dx)

        bending_force = bending_force + damping_force
        bending_hessian = bending_hessian + damping_hessian

    return bending_force, bending_hessian


def install_periodic_bending():
    """Patch only this process's Python binding, never installed source files."""
    current = native.evaluate_dihedral_angle_based_bending_force_hessian
    if current is evaluate_periodic_bending:
        return
    digest = hashlib.sha256(inspect.getsource(current.func).encode()).hexdigest()
    if digest != 'a6e8091360943a93f1086b399d4884e52efdbd30056ec9e2dc87cce9f15ecdb0':
        raise RuntimeError('Periodic bending adapter requires the verified Newton 1.5.1 function')
    native.evaluate_dihedral_angle_based_bending_force_hessian = evaluate_periodic_bending
    # The new callee must participate in Warp's source/dependency hash. Call
    # before solver construction/capture, not against a running simulation.
    wp.get_module(native.__name__).mark_modified()
