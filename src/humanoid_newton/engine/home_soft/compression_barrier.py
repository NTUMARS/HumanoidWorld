# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Pinned Newton 1.5.1 volumetric stable Neo-Hookean tetrahedron with a densification barrier.

A soft fill (task b4's cushion: 250 Pa) has no compression limit in the stable Neo-Hookean energy: a palm on the
cushion top crushed tetrahedra under it to zero volume and turned them over. Real fibre fill densifies and then barely
compresses. Project modification: the
energy 0.5 * BARRIER_STIFFNESS_PA * (BARRIER_J0 - J)^2 per rest volume for J < BARRIER_J0 (J the volume ratio), C1 at
J0, its force and the Hessian term k cof cof^T (SPD); above J0 the function is the native one, so tests and tasks that
never compress a tetrahedron by more than 1 - J0 are unchanged. Applies to every VBD tetrahedron of the process.

Asset opt-in (physics `compression_barrier`: {volume_ratio, stiffness_pa}, which must equal the constants here),
installed by SoftVolumeSolver before any graph capture; source-hash guarded as periodic_bending.py.
G1_COMPRESSION_BARRIER=0 keeps the unmodified energy for process-isolated A/B tests.
Original: newton/_src/solvers/vbd/particle_vbd_kernels.py at installed 1.5.1.
"""
import hashlib
import inspect
import os

import warp as wp
from newton._src.solvers.vbd import particle_vbd_kernels as native
from newton._src.solvers.vbd.particle_vbd_kernels import assemble_tet_vertex_force_and_hessian, compute_cofactor, vec9

BARRIER_J0 = wp.constant(0.2)  # fill densified below 20 % of its rest volume (15 % still let a carry turn seam cells over)
BARRIER_STIFFNESS_PA = wp.constant(20000000.)  # 20 MPa: 40 MPa and more made runs blow up (nonfinite state); 2.5 MPa let the INSPIRE pinch turn seam cells over
# G1_COMPRESSION_BARRIER_AB='<volume ratio>,<stiffness Pa>': other constants for a process-isolated A/B test (the asset's
# values are then not checked against them); never in production
_AB = os.environ.get('G1_COMPRESSION_BARRIER_AB')
if _AB:
    BARRIER_J0 = wp.constant(float(_AB.split(',')[0]))
    BARRIER_STIFFNESS_PA = wp.constant(float(_AB.split(',')[1]))
NATIVE_SHA256 = 'c87901269d01dc610a7abb7d4a3a75faffaf445dfae8d9c65e36365d5bbe6d88'


@wp.func
def evaluate_neo_hookean_with_compression_barrier(
    tet_id: int,
    v_order: int,
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    tet_indices: wp.array2d[wp.int32],
    Dm_inv: wp.mat33,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
) -> tuple[wp.vec3, wp.mat33]:
    # ============ Get Vertices ============
    v0 = pos[tet_indices[tet_id, 0]]
    v1 = pos[tet_indices[tet_id, 1]]
    v2 = pos[tet_indices[tet_id, 2]]
    v3 = pos[tet_indices[tet_id, 3]]

    # ============ Compute rest volume from Dm_inv ============
    rest_volume = 1.0 / (wp.determinant(Dm_inv) * 6.0)

    # ============ Deformation Gradient ============
    Ds = wp.matrix_from_cols(v1 - v0, v2 - v0, v3 - v0)
    F = Ds * Dm_inv

    # ============ Flatten F to vec9 ============
    f = vec9(
        F[0, 0],
        F[1, 0],
        F[2, 0],
        F[0, 1],
        F[1, 1],
        F[2, 1],
        F[0, 2],
        F[1, 2],
        F[2, 2],
    )

    # ============ Useful Quantities ============
    J = wp.determinant(F)
    # Convert Lamé parameters to stable Neo-Hookean parameters per Smith et al.
    # 2018, §3.4 (eq. 13): the symbols (mu, lambda) appearing in the NH energy
    # are not directly the Lamé parameters; matching the small-strain limit
    # gives mu_NH = mu_Lamé, lambda_NH = lambda_Lamé + mu_Lamé.
    mu_nh = mu
    lmbd_nh = lmbd + mu
    # Guard against division by zero in lambda_NH
    lmbd_safe = wp.sign(lmbd_nh) * wp.max(wp.abs(lmbd_nh), 1e-6)
    alpha = 1.0 + mu_nh / lmbd_safe
    # Compute cofactor (adjugate) matrix directly for numerical stability when J ≈ 0
    cof = compute_cofactor(F)

    cof_vec = vec9(
        cof[0, 0],
        cof[1, 0],
        cof[2, 0],
        cof[0, 1],
        cof[1, 1],
        cof[2, 1],
        cof[0, 2],
        cof[1, 2],
        cof[2, 2],
    )

    # ============ Stress ============
    s = lmbd_nh * (J - alpha)
    # Project modification: the densification barrier 0.5 k (J0 - J)^2 for J < J0 (dPsi/dF = -k (J0 - J) cof).
    if J < BARRIER_J0:
        s = s - BARRIER_STIFFNESS_PA * (BARRIER_J0 - J)
    P_vec = rest_volume * (mu_nh * f + s * cof_vec)

    # ============ Hessian ============
    # The full elastic Hessian also has an s * d^2 J / dF^2 term, but its
    # contribution to VBD's per-vertex 3x3 block is identically zero:
    # the Levi-Civita tensor in d^2 J / dF^2 contracts against (m^a x m^a),
    # which vanishes. Drop it; the remaining two terms are SPD by inspection.
    H = mu_nh * wp.identity(n=9, dtype=float) + lmbd_nh * wp.outer(cof_vec, cof_vec)
    if J < BARRIER_J0:  # its Hessian k cof cof^T: SPD as the lambda term
        H = H + BARRIER_STIFFNESS_PA * wp.outer(cof_vec, cof_vec)
    H = rest_volume * H

    # ============ Assemble Pointwise Force ============
    if v_order == 0:
        m = wp.vec3(
            -(Dm_inv[0, 0] + Dm_inv[1, 0] + Dm_inv[2, 0]),
            -(Dm_inv[0, 1] + Dm_inv[1, 1] + Dm_inv[2, 1]),
            -(Dm_inv[0, 2] + Dm_inv[1, 2] + Dm_inv[2, 2]),
        )
    elif v_order == 1:
        m = wp.vec3(Dm_inv[0, 0], Dm_inv[0, 1], Dm_inv[0, 2])
    elif v_order == 2:
        m = wp.vec3(Dm_inv[1, 0], Dm_inv[1, 1], Dm_inv[1, 2])
    else:
        m = wp.vec3(Dm_inv[2, 0], Dm_inv[2, 1], Dm_inv[2, 2])

    force, hessian = assemble_tet_vertex_force_and_hessian(P_vec, H, m[0], m[1], m[2])

    # ============ Damping ============
    if damping > 0.0:
        inv_dt = 1.0 / dt

        v0_prev = pos_prev[tet_indices[tet_id, 0]]
        v1_prev = pos_prev[tet_indices[tet_id, 1]]
        v2_prev = pos_prev[tet_indices[tet_id, 2]]
        v3_prev = pos_prev[tet_indices[tet_id, 3]]

        Ds_prev = wp.matrix_from_cols(v1_prev - v0_prev, v2_prev - v0_prev, v3_prev - v0_prev)
        F_prev = Ds_prev * Dm_inv

        f0 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
        f1 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
        f2 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])
        f0_prev = wp.vec3(F_prev[0, 0], F_prev[1, 0], F_prev[2, 0])
        f1_prev = wp.vec3(F_prev[0, 1], F_prev[1, 1], F_prev[2, 1])
        f2_prev = wp.vec3(F_prev[0, 2], F_prev[1, 2], F_prev[2, 2])

        c00_rate = (wp.dot(f0, f0) - wp.dot(f0_prev, f0_prev)) * inv_dt
        c01_rate = (wp.dot(f0, f1) - wp.dot(f0_prev, f1_prev)) * inv_dt
        c02_rate = (wp.dot(f0, f2) - wp.dot(f0_prev, f2_prev)) * inv_dt
        c11_rate = (wp.dot(f1, f1) - wp.dot(f1_prev, f1_prev)) * inv_dt
        c12_rate = (wp.dot(f1, f2) - wp.dot(f1_prev, f2_prev)) * inv_dt
        c22_rate = (wp.dot(f2, f2) - wp.dot(f2_prev, f2_prev)) * inv_dt

        dc00_dx = 2.0 * m[0] * f0
        dc01_dx = m[0] * f1 + m[1] * f0
        dc02_dx = m[0] * f2 + m[2] * f0
        dc11_dx = 2.0 * m[1] * f1
        dc12_dx = m[1] * f2 + m[2] * f1
        dc22_dx = 2.0 * m[2] * f2

        f_damp = (
            c00_rate * dc00_dx
            + 2.0 * c01_rate * dc01_dx
            + 2.0 * c02_rate * dc02_dx
            + c11_rate * dc11_dx
            + 2.0 * c12_rate * dc12_dx
            + c22_rate * dc22_dx
        )
        force = force - rest_volume * damping * f_damp
        hessian = hessian + rest_volume * damping * inv_dt * (
            wp.outer(dc00_dx, dc00_dx)
            + 2.0 * wp.outer(dc01_dx, dc01_dx)
            + 2.0 * wp.outer(dc02_dx, dc02_dx)
            + wp.outer(dc11_dx, dc11_dx)
            + 2.0 * wp.outer(dc12_dx, dc12_dx)
            + wp.outer(dc22_dx, dc22_dx)
        )

    return force, hessian


def install_compression_barrier(volume_ratio, stiffness_pa):
    """Patch only this process's Python binding, never installed source files."""
    if not _AB and (float(volume_ratio), float(stiffness_pa)) != (float(BARRIER_J0), float(BARRIER_STIFFNESS_PA)):
        raise ValueError(f'compression_barrier {volume_ratio}, {stiffness_pa} differs from the adapter\'s '
                         f'{float(BARRIER_J0)}, {float(BARRIER_STIFFNESS_PA)}')
    if os.environ.get('G1_COMPRESSION_BARRIER') == '0':  # the unmodified baseline, for process-isolated A/B tests
        return
    current = native.evaluate_volumetric_neo_hookean_force_and_hessian
    if current is evaluate_neo_hookean_with_compression_barrier:
        return
    digest = hashlib.sha256(inspect.getsource(current.func).encode()).hexdigest()
    if digest != NATIVE_SHA256:
        raise RuntimeError('Compression barrier adapter requires the verified Newton 1.5.1 function')
    native.evaluate_volumetric_neo_hookean_force_and_hessian = evaluate_neo_hookean_with_compression_barrier
    # The new callee must participate in Warp's source/dependency hash: before solver construction and capture.
    wp.get_module(native.__name__).mark_modified()
