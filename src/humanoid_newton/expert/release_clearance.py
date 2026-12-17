"""Measured separation of a complete hand envelope and a finite handle OBB.

Proof: the complete hand convex envelope lies on one side of a plane normal
opposite to the actual initial hand exit direction, and the handle OBB lies
on the other. A nonnegative gap is sufficient for geometric disjointness.
The caller supplies an existing executor allowance; this is not task success.
"""
import numpy as np


def measured_exit_clearance(hand_vertices_h, hand_position_world, hand_rotation_world,
                            bar_position_world, bar_rotation_world, bar_half_m,
                            exit_world, executor_endpoint_allowance_m, *, clear_exit_axes='initial_exit'):
    if clear_exit_axes not in ('initial_exit', 'measured'):
        raise ValueError('Clear exit axes must be initial_exit or measured')
    vertices = np.asarray(hand_vertices_h, dtype=float)
    hp, hr = np.asarray(hand_position_world, float), np.asarray(hand_rotation_world, float)
    bp, br = np.asarray(bar_position_world, float), np.asarray(bar_rotation_world, float)
    half, exit_axis = np.asarray(bar_half_m, float), np.asarray(exit_world, float)
    allowance = float(executor_endpoint_allowance_m)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices)
            or hp.shape != (3,) or bp.shape != (3,) or half.shape != (3,)
            or hr.shape != (3, 3) or br.shape != (3, 3) or exit_axis.shape != (3,)):
        raise ValueError('Expected hand vertices Nx3, positions/half/exit XYZ, and rotations 3x3')
    if not all(np.isfinite(a).all() for a in (vertices, hp, hr, bp, br, half, exit_axis)):
        raise ValueError('Measured geometry must be finite')
    if not np.isfinite(allowance) or allowance < 0. or np.any(half < 0.):
        raise ValueError('Half extents and existing executor allowance must be nonnegative')
    for rotation in (hr, br):
        if not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) <= 0.:
            raise ValueError('Measured rotations must be proper rotation matrices')
    norm = np.linalg.norm(exit_axis)
    if norm < 1e-10:
        raise ValueError('Actual initial exit direction must be nonzero')
    # Do not mutate the originally measured exit direction or reproject it.
    entry_axis_h = -hr.T@(exit_axis/norm)
    center_h = hr.T@(bp-hp)
    bar_near = float(entry_axis_h@center_h-np.abs(entry_axis_h@hr.T@br)@half)
    hand_far = float(np.max(vertices@entry_axis_h))
    gap = bar_near-hand_far
    result = dict(clear=bool(gap >= allowance), separation_gap_m=gap,
                executor_endpoint_allowance_m=allowance,
                hand_extent_entry_axis_m=hand_far, bar_near_entry_axis_m=bar_near,
                entry_axis_hand=entry_axis_h.tolist())

    if clear_exit_axes == 'initial_exit':
        return result
    # Each additional unit axis gives a sufficient separating-plane proof.
    # Both directions are checked; no intersection is inferred when none pass.
    proofs = [dict(name='initial_exit', axis_world=(-exit_axis/norm).tolist(),
        gap_bar_after_hand_m=gap, gap_hand_after_bar_m=None,
        separation_gap_m=gap, proof_axis_world=(-exit_axis/norm).tolist())]
    for prefix, rotation in (('hand', hr), ('bar', br)):
        for i, suffix in enumerate(('x', 'y', 'z')):
            axis = rotation[:, i].copy()
            axis /= np.linalg.norm(axis)
            axis_h = hr.T@axis
            hand_projection = vertices@axis_h
            bar_center = float(axis_h@center_h)
            bar_radius = float(np.abs(axis_h@hr.T@br)@half)
            forward = float(bar_center-bar_radius-hand_projection.max())
            reverse = float(hand_projection.min()-bar_center-bar_radius)
            proof_axis = axis if forward >= reverse else -axis
            proofs.append(dict(name=f'{prefix}_{suffix}', axis_world=axis.tolist(),
                gap_bar_after_hand_m=forward, gap_hand_after_bar_m=reverse,
                separation_gap_m=max(forward, reverse), proof_axis_world=proof_axis.tolist()))
    best = max(proofs, key=lambda proof: proof['separation_gap_m'])
    clear = bool(best['separation_gap_m'] >= allowance)
    # Keep separation_gap_m and the entry-axis extent fields describing the
    # original exit projection. proof_gap_m describes the selected best axis.
    result.update(clear=clear, clear_exit_axes=clear_exit_axes, axis_proofs=proofs,
        proof_gap_m=best['separation_gap_m'], best_axis_name=best['name'],
        selected_proof_axis=best['name'] if clear else None,
        selected_proof_axis_world=best['proof_axis_world'] if clear else None)
    return result
