"""GPU (Warp) per-frame garment splat transforms for the live robot cameras (eai_robot_camera_live.py), one CUDA graph.

`LiveGarmentSplats.matrices` computes, per frame and garment, on the CPU (numpy, float64): the coarse cloth's fine mesh
(garment_coarse.CoarseGarment.fine) plus the top anchoring, the package binding (newton_clothes.Garment.deform: the
section fit, then FoldBinding.deform with RelativeScanBinding and the hook contact), the rigid fit of every vertex chunk
and of every fit cell to its bound splats (eai_route_walk_render.cell_fits), and the hand dent
(eai_route_walk_render.hand_hit, cell_plane, column_scale, footprint_scale, the causal fade). That took 190-470 ms per frame, most of it in the dent against the hands' 62k hull planes.
This module runs the same algorithms, step by step, as Warp kernels in float64 and captures each frame's sequence in a
CUDA graph; per frame only the coarse positions, three scalars per garment and the hand bodies' poses go up, and the
prim matrices stay on the GPU for the renderer's transform binding.

Same algorithms, not approximations: the deform's input and output are rounded to float32 where the package rounds
them; 3x3 SVDs (wp.svd3) are brought to numpy's convention (non-negative, descending singular values) before numpy's
formulas (Kabsch with the determinant fix, singular-value clipping); the cubic splines (natural, scipy.interpolate) and
the rotation spline (scipy.spatial.transform.RotationSpline: its angular-rate iteration, MAX_ITER 10, TOL 1e-9) are
solved in a single thread by tridiagonal / block-tridiagonal elimination (diagonally dominant: LAPACK's partial pivoting
swaps nothing there); the dent's culls skip only hulls that cannot change a result (bounding spheres, as hand_hit and
column_scale already do), and float32 prefilters only skip what clears a threshold by more than their error bound (the
test is repeated in float64 otherwise). Checked by garment_splats_gpu_check.py: the bound splats equal a
float64 run of the package's own code exactly; the CPU path differs from that by up to 3 um (the package computes its
section fits on float32 arrays); the prim matrices differ from the CPU path's by at most 4.4e-5, and the live frames by
the renderer's own noise (mean 1.75-1.82 of 255 against 1.81 between two CPU renders).
"""
import numpy as np
import warp as wp

F = wp.float64
# float32 prefilters decide only where the float32 value clears a threshold by more than this; within it the test is
# repeated in float64 (world coordinates within 4 m: the float32 error of n.p + b or of a coordinate difference is
# under 4e-6 m)
F32_MARGIN = wp.constant(wp.float32(2e-5))
V3 = wp.vec3d
V4 = wp.vec4d
M3 = wp.mat33d
M4 = wp.mat44d


# ---------------------------------------------------------------------------------------------------------------- funcs
@wp.func
def svd_np(A: M3):
    """A = U diag(s) V^T with s >= 0 and descending (numpy's convention)."""
    U = M3()
    s = V3()
    V = M3()
    wp.svd3(A, U, s, V)
    for i in range(3):
        if s[i] < F(0.0):
            s[i] = -s[i]
            for r in range(3):
                U[r, i] = -U[r, i]
    for _pass in range(2):
        for i in range(2):
            if s[i] < s[i + 1]:
                t = s[i]
                s[i] = s[i + 1]
                s[i + 1] = t
                for r in range(3):
                    tu = U[r, i]
                    U[r, i] = U[r, i + 1]
                    U[r, i + 1] = tu
                    tv = V[r, i]
                    V[r, i] = V[r, i + 1]
                    V[r, i + 1] = tv
    return U, s, V


@wp.func
def rot_np(A: M3):
    """numpy: u, _, vh = svd(A); r = vh.T @ u.T; if det(r) < 0: vh[-1] *= -1; r = vh.T @ u.T."""
    U, s, V = svd_np(A)
    r = V @ wp.transpose(U)
    if wp.determinant(r) < F(0.0):
        for k in range(3):
            V[k, 2] = -V[k, 2]
        r = V @ wp.transpose(U)
    return r


@wp.func
def affine_np(A: M3, lo: F, hi: F):
    """numpy: u, s, vh = svd(A); (u * clip(s, lo, hi)[None]) @ vh."""
    U, s, V = svd_np(A)
    d = M3()
    for i in range(3):
        d[i, i] = wp.clamp(s[i], lo, hi)
    return U @ d @ wp.transpose(V)


@wp.func
def f32(x: F):
    return F(wp.float32(x))


@wp.func
def round3(v: V3):
    return V3(f32(v[0]), f32(v[1]), f32(v[2]))


@wp.func
def quat_normalize(q: V4):
    n = wp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    return V4(q[0] / n, q[1] / n, q[2] / n, q[3] / n)


@wp.func
def quat_mul(p: V4, q: V4):
    """scipy compose_quat (xyzw), then normalized as Rotation(normalize=True)."""
    cx = p[1] * q[2] - p[2] * q[1]
    cy = p[2] * q[0] - p[0] * q[2]
    cz = p[0] * q[1] - p[1] * q[0]
    r = V4(p[3] * q[0] + q[3] * p[0] + cx, p[3] * q[1] + q[3] * p[1] + cy, p[3] * q[2] + q[3] * p[2] + cz,
           p[3] * q[3] - p[0] * q[0] - p[1] * q[1] - p[2] * q[2])
    return quat_normalize(r)


@wp.func
def quat_from_matrix(m: M3):
    """scipy _from_matrix_orthogonal (the frames here are orthonormal by construction)."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    choice = int(0)
    best = m[0, 0]
    if m[1, 1] > best:
        choice = 1
        best = m[1, 1]
    if m[2, 2] > best:
        choice = 2
        best = m[2, 2]
    if tr > best:
        choice = 3
    q = V4()
    if choice == 0:
        q = V4(F(1.0) - tr + F(2.0) * m[0, 0], m[1, 0] + m[0, 1], m[2, 0] + m[0, 2], m[2, 1] - m[1, 2])
    elif choice == 1:
        q = V4(m[1, 0] + m[0, 1], F(1.0) - tr + F(2.0) * m[1, 1], m[2, 1] + m[1, 2], m[0, 2] - m[2, 0])
    elif choice == 2:
        q = V4(m[2, 0] + m[0, 2], m[2, 1] + m[1, 2], F(1.0) - tr + F(2.0) * m[2, 2], m[1, 0] - m[0, 1])
    else:
        q = V4(m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], F(1.0) + tr)
    return quat_normalize(q)


@wp.func
def quat_to_matrix(q: V4):
    x = q[0]
    y = q[1]
    z = q[2]
    w = q[3]
    x2 = x * x
    y2 = y * y
    z2 = z * z
    w2 = w * w
    return M3(x2 - y2 - z2 + w2, F(2.0) * (x * y - z * w), F(2.0) * (x * z + y * w),
              F(2.0) * (x * y + z * w), -x2 + y2 - z2 + w2, F(2.0) * (y * z - x * w),
              F(2.0) * (x * z - y * w), F(2.0) * (y * z + x * w), -x2 - y2 + z2 + w2)


@wp.func
def quat_to_rotvec(q: V4):
    """scipy as_rotvec (canonical quaternion, small-angle series)."""
    flip = q[3] < F(0.0)
    if q[3] == F(0.0):
        if q[0] < F(0.0):
            flip = True
        elif q[0] == F(0.0):
            if q[1] < F(0.0):
                flip = True
            elif q[1] == F(0.0):
                if q[2] < F(0.0):
                    flip = True
    if flip:
        q = V4(-q[0], -q[1], -q[2], -q[3])
    ax = wp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
    angle = F(2.0) * wp.atan2(ax, q[3])
    scale = F(0.0)
    if angle <= F(1e-3):
        a2 = angle * angle
        scale = F(2.0) + a2 / F(12.0) + F(7.0) * a2 * a2 / F(2880.0)
    else:
        scale = angle / wp.sin(angle / F(2.0))
    return V3(scale * q[0], scale * q[1], scale * q[2])


@wp.func
def rotvec_to_quat(rv: V3):
    """scipy from_rotvec, normalized as Rotation(normalize=True)."""
    angle = wp.length(rv)
    scale = F(0.0)
    if angle <= F(1e-3):
        a2 = angle * angle
        scale = F(0.5) - a2 / F(48.0) + a2 * a2 / F(3840.0)
    else:
        scale = wp.sin(angle / F(2.0)) / angle
    return quat_normalize(V4(rv[0] * scale, rv[1] * scale, rv[2] * scale, wp.cos(angle / F(2.0))))


@wp.func
def skew(x: V3):
    return M3(F(0.0), -x[2], x[1], x[2], F(0.0), -x[0], -x[1], x[0], F(0.0))


@wp.func
def rate_to_rvdot(rv: V3):
    """scipy _angular_rate_to_rotvec_dot_matrix."""
    nm = wp.length(rv)
    k = F(0.0)
    if nm > F(1e-4):
        k = (F(1.0) - F(0.5) * nm / wp.tan(F(0.5) * nm)) / (nm * nm)
    else:
        k = F(1.0) / F(12.0) + F(1.0) / F(720.0) * nm * nm
    s = skew(rv)
    return wp.identity(3, dtype=F) + F(0.5) * s + k * (s @ s)


@wp.func
def rvdot_to_rate(rv: V3):
    """scipy _rotvec_dot_to_angular_rate_matrix."""
    nm = wp.length(rv)
    k1 = F(0.0)
    k2 = F(0.0)
    if nm > F(1e-4):
        k1 = (F(1.0) - wp.cos(nm)) / (nm * nm)
        k2 = (nm - wp.sin(nm)) / (nm * nm * nm)
    else:
        k1 = F(0.5) - nm * nm / F(24.0)
        k2 = F(1.0) / F(6.0) - nm * nm / F(120.0)
    s = skew(rv)
    return wp.identity(3, dtype=F) - k1 * s + k2 * (s @ s)


@wp.func
def accel_nonlinear(rv: V3, rvd: V3):
    """scipy _angular_acceleration_nonlinear_term."""
    nm = wp.length(rv)
    dp = wp.dot(rv, rvd)
    cp = wp.cross(rv, rvd)
    ccp = wp.cross(rv, cp)
    dccp = wp.cross(rvd, cp)
    k1 = F(0.0)
    k2 = F(0.0)
    k3 = F(0.0)
    if nm > F(1e-4):
        sn = wp.sin(nm)
        cs = wp.cos(nm)
        k1 = (-nm * sn - F(2.0) * (cs - F(1.0))) / (nm * nm * nm * nm)
        k2 = (-F(2.0) * nm + F(3.0) * sn - nm * cs) / (nm * nm * nm * nm * nm)
        k3 = (nm - sn) / (nm * nm * nm)
    else:
        k1 = F(1.0) / F(12.0) - nm * nm / F(180.0)
        k2 = -F(1.0) / F(60.0) + nm * nm / F(12604.0)
        k3 = F(1.0) / F(6.0) - nm * nm / F(120.0)
    return dp * (k1 * cp + k2 * ccp) + k3 * dccp


@wp.func
def ppoly_value(c0: V3, c1: V3, c2: V3, c3: V3, s: F):
    """scipy PPoly evaluation order (res accumulated with z = s, s*s, s*s*s)."""
    res = V3()
    z = F(1.0)
    res = res + c3 * z
    z = z * s
    res = res + c2 * z
    z = z * s
    res = res + c1 * z
    z = z * s
    res = res + c0 * z
    return res


@wp.func
def interval(z: wp.array(dtype=F), K: int, x: F):
    """searchsorted(z, x, side='right') - 1, clipped to the K-1 segments."""
    lo = int(0)
    hi = K
    while lo < hi:
        mid = (lo + hi) // 2
        if z[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    i = lo - 1
    if i < 0:
        i = 0
    if i > K - 2:
        i = K - 2
    return i


@wp.func
def quat_rotation(q: V4):
    """scipy Rotation.from_quat(q).as_matrix() (normalized)."""
    return quat_to_matrix(quat_normalize(q))


@wp.func
def cell_plane(x: wp.array(dtype=V3), face: wp.vec3i, bary: V3, reference: V3):
    """eai_route_walk_render.cell_plane: bound point and the triangle normal turned to `reference`."""
    a = x[face[0]]
    b = x[face[1]]
    c = x[face[2]]
    n = wp.cross(b - a, c - a)
    n = n / wp.max(wp.length(n), F(1e-12))
    foot = bary[0] * a + bary[1] * b + bary[2] * c
    if wp.dot(n, reference) < F(0.0):
        n = -n
    return foot, n


# -------------------------------------------------------------------------------------------------------------- kernels
@wp.kernel
def k_fine(x: wp.array(dtype=V3), faces: wp.array(dtype=wp.vec3i), tri: wp.array(dtype=wp.int32),
           weights: wp.array(dtype=V3), offset: wp.array(dtype=F), anchor: wp.array(dtype=V3),
           params: wp.array(dtype=F), R: M3, T: V3, v: wp.array(dtype=V3), v_cloth: wp.array(dtype=V3)):
    """coarse.fine(x) + w*anchor (w = params[1], eai_route_walk_render.top_anchor_weight), to the stand frame
    ((fine - T) @ R), rounded to float32; `v_cloth`: the same without the anchoring, unrounded (SurfaceFit)."""
    i = wp.tid()
    if params[0] != F(0.0):
        return
    face = faces[tri[i]]
    a = x[face[0]]
    b = x[face[1]]
    c = x[face[2]]
    n = wp.cross(b - a, c - a)
    n = n / wp.max(wp.length(n), F(1e-12))
    w = weights[i]
    fine = w[0] * a + w[1] * b + w[2] * c + offset[i] * n
    v_cloth[i] = wp.transpose(R) @ (fine - T)
    fine = fine + params[1] * anchor[i]
    v[i] = round3(wp.transpose(R) @ (fine - T))


@wp.kernel
def k_fit_delta(params: wp.array(dtype=F), v_cloth: wp.array(dtype=V3), corners: wp.array(dtype=wp.vec3i),
                local: wp.array(dtype=V3), R: M3, T: V3, dst: wp.array(dtype=V3), delta: wp.array(dtype=V3)):
    """SurfaceFit: per splat, its triangle binding on the cloth's fine mesh (newton_clothes.frames) minus the bound
    position (world)."""
    n = wp.tid()
    if params[0] != F(0.0):
        return
    c = corners[n]
    a0 = v_cloth[c[0]]
    e1 = v_cloth[c[1]] - a0
    e2 = v_cloth[c[2]] - a0
    nrm = wp.cross(e1, e2)
    nrm = nrm / wp.max(wp.length(nrm), F(1e-12))
    loc = local[n]
    p = a0 + e1 * loc[0] + e2 * loc[1] + nrm * loc[2]
    delta[n] = (R @ p + T) - dst[n]


@wp.kernel
def k_fit_gather(params: wp.array(dtype=F), indptr: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32),
                 weights: wp.array(dtype=F), delta: wp.array(dtype=V3), dv: wp.array(dtype=V3)):
    """SurfaceFit.gather: per fine vertex the weighted mean difference of the splats bound to its triangles."""
    j = wp.tid()
    if params[0] != F(0.0):
        return
    acc = V3()
    for k in range(indptr[j], indptr[j + 1]):
        acc = acc + weights[k] * delta[indices[k]]
    dv[j] = acc


@wp.kernel
def k_fit_smooth(params: wp.array(dtype=F), smooth: wp.array2d(dtype=F), nv: int, top: wp.array(dtype=F),
                 dv: wp.array(dtype=V3), ds: wp.array(dtype=V3)):
    """SurfaceFit.correction: the smoothing matrix applied, faded where the top anchoring shows the package's hang."""
    j = wp.tid()
    if params[0] != F(0.0):
        return
    acc = V3()
    for k in range(nv):
        acc = acc + smooth[j, k] * dv[k]
    ds[j] = acc * (F(1.0) - params[1] * top[j])


@wp.kernel
def k_fit_apply(params: wp.array(dtype=F), corners: wp.array(dtype=wp.vec3i), bary: wp.array(dtype=V3),
                ds: wp.array(dtype=V3), dst: wp.array(dtype=V3)):
    """SurfaceFit.apply: each splat moved by its triangle's barycentric blend of the vertex corrections."""
    n = wp.tid()
    if params[0] != F(0.0):
        return
    c = corners[n]
    b = bary[n]
    dst[n] = dst[n] + b[0] * ds[c[0]] + b[1] * ds[c[1]] + b[2] * ds[c[2]]


@wp.func
def _in_tube(x: V3, a: V3, b: V3, r: F):
    axis = b - a
    u = wp.clamp(wp.dot(x - a, axis) / wp.dot(axis, axis), F(0.0), F(1.0))
    return wp.length(x - (a + u * axis)) < r


@wp.kernel
def k_tube_column(params: wp.array(dtype=F), v_cloth: wp.array(dtype=V3), corners: wp.array(dtype=wp.vec3i),
                  bary: wp.array(dtype=V3), top: wp.array(dtype=F), R: M3, T: V3, tube_a: wp.array(dtype=V3),
                  tube_b: wp.array(dtype=V3), tube_r: wp.array(dtype=F), clear: F, steps: int, bisect: int,
                  dst: wp.array(dtype=V3)):
    """eai_cloth_runtime.display_tube_column on each bound splat whose display follows the simulated cloth
    (SurfaceFit.apply): its column from its foot on the cloth stops at the first tube it comes within radius + clear of."""
    n = wp.tid()
    if params[0] != F(0.0):
        return
    c = corners[n]
    w = bary[n]
    if (w[0] * top[c[0]] + w[1] * top[c[1]] + w[2] * top[c[2]]) * params[1] >= F(0.5):
        return
    foot = R @ (w[0] * v_cloth[c[0]] + w[1] * v_cloth[c[1]] + w[2] * v_cloth[c[2]]) + T
    p0 = dst[n]
    out = p0
    reach = wp.length(p0 - foot)
    for j in range(tube_r.shape[0]):
        a = tube_a[j]
        b = tube_b[j]
        g = tube_r[j] + clear
        if _in_tube(foot, a, b, tube_r[j]):
            continue
        axis = b - a
        u = wp.clamp(wp.dot(p0 - a, axis) / wp.dot(axis, axis), F(0.0), F(1.0))
        if not (wp.length(p0 - (a + u * axis)) < g + reach):
            continue
        d = out - foot
        first = int(-1)
        for k in range(steps):
            if first < 0:
                if _in_tube(foot + (F(k + 1) / F(steps)) * d, a, b, g):
                    first = k
        if first < 0:
            continue
        lo = F(first) / F(steps)
        hi = F(first + 1) / F(steps)
        for _ in range(bisect):
            mid = (lo + hi) / F(2.0)
            if _in_tube(foot + mid * d, a, b, g):
                hi = mid
            else:
                lo = mid
        out = foot + lo * d
    dst[n] = out


@wp.func
def _bag_local(x: V3, centre: V3, rot: M3):
    return wp.transpose(rot) @ (x - centre)  # ecr.bag_offset's bag frame (`rotation`: bag frame -> world)


@wp.func
def _bag_offset(lx: V3, angles: wp.array(dtype=F), radii: wp.array2d(dtype=F), levels: wp.array(dtype=F)):
    """eai_cloth_runtime.bag_offset of a hamper-frame point."""
    n = angles.shape[0]
    two_pi = F(6.283185307179586)
    theta = wp.atan2(lx[1], lx[0]) - angles[0]
    theta = theta - two_pi * wp.floor(theta / two_pi) + angles[0]
    k = int(0)
    for j in range(n - 1):
        if angles[j] <= theta:
            k = j
    wa = (theta - angles[k]) / (angles[k + 1] - angles[k])
    nl = levels.shape[0]
    z = wp.clamp(lx[2], levels[0], levels[nl - 1])
    m = int(0)
    for j in range(nl - 1):
        if levels[j] <= z:
            m = j
    m = wp.min(m, nl - 2)
    wz = (z - levels[m]) / (levels[m + 1] - levels[m])
    r0 = radii[m, k] * (F(1.0) - wa) + radii[m, k + 1] * wa
    r1 = radii[m + 1, k] * (F(1.0) - wa) + radii[m + 1, k + 1] * wa
    return wp.sqrt(lx[0] * lx[0] + lx[1] * lx[1]) - (r0 * (F(1.0) - wz) + r1 * wz)


@wp.func
def _in_bag_wall(lx: V3, angles: wp.array(dtype=F), radii: wp.array2d(dtype=F), levels: wp.array(dtype=F), clear: F,
                 wall: F, top: F):
    if lx[2] < levels[0] or lx[2] > top:
        return False
    d = _bag_offset(lx, angles, radii, levels)
    return d > -clear and d < wall + clear


@wp.kernel
def k_bag_column(params: wp.array(dtype=F), v_cloth: wp.array(dtype=V3), corners: wp.array(dtype=wp.vec3i),
                 bary: wp.array(dtype=V3), top_w: wp.array(dtype=F), R: M3, T: V3, angles: wp.array(dtype=F),
                 radii: wp.array2d(dtype=F), levels: wp.array(dtype=F), bag_c: wp.array(dtype=V3), bag_rot: wp.array(dtype=M3), top: F, wall: F, clear: F,
                 steps: int, bisect: int, dst: wp.array(dtype=V3)):
    """eai_cloth_runtime.display_bag_column on each bound splat whose display follows the simulated cloth."""
    centre = bag_c[0]  # the hamper as it stands now (GpuGarment.stage_props)
    yaw = bag_rot[0]  # the bag frame's rotation (ecr.display_hamper `rotation`)
    n = wp.tid()
    if params[0] != F(0.0):
        return
    c = corners[n]
    w = bary[n]
    if (w[0] * top_w[c[0]] + w[1] * top_w[c[1]] + w[2] * top_w[c[2]]) * params[1] >= F(0.5):
        return
    foot = R @ (w[0] * v_cloth[c[0]] + w[1] * v_cloth[c[1]] + w[2] * v_cloth[c[2]]) + T
    lf = _bag_local(foot, centre, yaw)
    if lf[2] > top or lf[2] < levels[0]:
        return
    p = dst[n]
    df = _bag_offset(lf, angles, radii, levels)
    dp = _bag_offset(_bag_local(p, centre, yaw), angles, radii, levels)
    if not ((df < F(0.0) and dp > -clear) or (df > wall and dp < wall + clear)):
        return
    d = p - foot
    first = int(-1)
    for k in range(steps):
        if first < 0:
            if _in_bag_wall(_bag_local(foot + (F(k + 1) / F(steps)) * d, centre, yaw), angles, radii, levels, clear,
                            wall, top):
                first = k
    if first < 0:
        return
    lo = F(first) / F(steps)
    hi = F(first + 1) / F(steps)
    for _ in range(bisect):
        mid = (lo + hi) / F(2.0)
        if _in_bag_wall(_bag_local(foot + mid * d, centre, yaw), angles, radii, levels, clear, wall, top):
            hi = mid
        else:
            lo = mid
    dst[n] = foot + lo * d


@wp.kernel
def k_bag_side(params: wp.array(dtype=F), v_cloth: wp.array(dtype=V3), corners: wp.array(dtype=wp.vec3i),
               bary: wp.array(dtype=V3), top_w: wp.array(dtype=F), R: M3, T: V3, angles: wp.array(dtype=F),
               radii: wp.array2d(dtype=F), levels: wp.array(dtype=F), bag_c: wp.array(dtype=V3), bag_rot: wp.array(dtype=M3), top: F, wall: F, clear: F,
               dst: wp.array(dtype=V3)):
    """eai_cloth_runtime.display_bag_side on each bound splat whose display follows the simulated cloth."""
    centre = bag_c[0]  # the hamper as it stands now (GpuGarment.stage_props)
    yaw = bag_rot[0]  # the bag frame's rotation (ecr.display_hamper `rotation`)
    n = wp.tid()
    if params[0] != F(0.0):
        return
    c = corners[n]
    w = bary[n]
    if (w[0] * top_w[c[0]] + w[1] * top_w[c[1]] + w[2] * top_w[c[2]]) * params[1] >= F(0.5):
        return
    foot = R @ (w[0] * v_cloth[c[0]] + w[1] * v_cloth[c[1]] + w[2] * v_cloth[c[2]]) + T
    lf = _bag_local(foot, centre, yaw)
    p = dst[n]
    lp = _bag_local(p, centre, yaw)
    if lp[2] > top or lp[2] < levels[0] or lf[2] < levels[0]:
        return
    df = _bag_offset(lf, angles, radii, levels)
    dp = _bag_offset(lp, angles, radii, levels)
    target = -clear
    if df >= F(0.0):
        target = clear
        if dp >= clear:
            return
    elif dp <= -clear:
        return
    if lf[2] > top:  # a foot above the top: only if its column meets the outline below the top (not over the rim)
        lo = F(0.0)
        hi = F(1.0)
        for _ in range(12):
            mid = (lo + hi) / F(2.0)
            dm = _bag_offset(_bag_local(foot + mid * (p - foot), centre, yaw), angles, radii, levels)
            if (dm >= F(0.0)) == (df >= F(0.0)):
                lo = mid
            else:
                hi = mid
        if _bag_local(foot + ((lo + hi) / F(2.0)) * (p - foot), centre, yaw)[2] > top:
            return
    r = wp.sqrt(lp[0] * lp[0] + lp[1] * lp[1])
    if r < F(1e-9):
        return
    k = (target - dp) / r
    mx = lp[0] * k
    my = lp[1] * k
    dst[n] = p + yaw @ V3(mx, my, F(0.0))


SECTION_BLOCK = 64  # vertices per partial sum of the section fit


@wp.kernel
def ks_centers(v: wp.array(dtype=V3), vw: wp.array2d(dtype=F), n_vert: int, params: wp.array(dtype=F),
               part: wp.array2d(dtype=V3)):
    """Section centres (vw @ v), partial sums over blocks of SECTION_BLOCK vertices."""
    s, blk = wp.tid()
    if params[0] != F(0.0):
        return
    c = V3()
    for n in range(blk * SECTION_BLOCK, wp.min((blk + 1) * SECTION_BLOCK, n_vert)):
        c = c + vw[s, n] * v[n]
    part[s, blk] = c


@wp.kernel
def ks_centers_sum(n_blk: int, params: wp.array(dtype=F), part: wp.array2d(dtype=V3), centers: wp.array(dtype=V3)):
    s = wp.tid()
    if params[0] != F(0.0):
        return
    c = V3()
    for blk in range(n_blk):
        c = c + part[s, blk]
    centers[s] = c


@wp.kernel
def ks_h(v: wp.array(dtype=V3), vw: wp.array2d(dtype=F), rest_rel: wp.array2d(dtype=V3),
         rd_rel: wp.array2d(dtype=V3), centers: wp.array(dtype=V3), n_vert: int, params: wp.array(dtype=F),
         part_h: wp.array2d(dtype=M3), part_r: wp.array2d(dtype=M3)):
    """The section fits' cross-covariances against the rest shape (Garment) and the reference (RelativeScanBinding),
    partial sums over blocks of SECTION_BLOCK vertices."""
    s, blk = wp.tid()
    if params[0] != F(0.0):
        return
    c = centers[s]
    h = M3()
    hr = M3()
    for n in range(blk * SECTION_BLOCK, wp.min((blk + 1) * SECTION_BLOCK, n_vert)):
        rel = v[n] - c
        h = h + vw[s, n] * wp.outer(rest_rel[s, n], rel)
        hr = hr + vw[s, n] * wp.outer(rd_rel[s, n], rel)
    part_h[s, blk] = h
    part_r[s, blk] = hr


@wp.kernel
def ks_fit(n_blk: int, part_h: wp.array2d(dtype=M3), part_r: wp.array2d(dtype=M3), inv_cov: wp.array(dtype=M3),
           rd_inverse: wp.array(dtype=M3), reg: F, affine: F, params: wp.array(dtype=F), r_out: wp.array(dtype=M3),
           rd_out: wp.array(dtype=M3)):
    """Garment.deform's section fit (rotation, regularized affine with clipped singular values) and the same fit of
    RelativeScanBinding against its reference."""
    s = wp.tid()
    if params[0] != F(0.0):
        return
    h = M3()
    hr = M3()
    for blk in range(n_blk):
        h = h + part_h[s, blk]
        hr = hr + part_r[s, blk]
    r = rot_np(h)
    a = affine_np((wp.transpose(h) + reg * r) @ inv_cov[s], F(0.3), F(1.65))
    r_out[s] = r * (F(1.0) - affine) + a * affine
    rr = rot_np(hr)
    rd_out[s] = affine_np((wp.transpose(hr) + reg * rr) @ rd_inverse[s], F(0.3), F(1.65))


@wp.kernel
def kf_rings(v: wp.array(dtype=V3), ring: int, params: wp.array(dtype=F), centers: wp.array(dtype=V3)):
    """FoldBinding: ring centres (grid.mean(1))."""
    k = wp.tid()
    if params[0] != F(0.0):
        return
    c = V3()
    for j in range(ring):
        c = c + v[k * ring + j]
    centers[k] = c / F(ring)


@wp.kernel
def kf_smooth(centers: wp.array(dtype=V3), gauss: wp.array(dtype=F), K: int, params: wp.array(dtype=F),
              smooth: wp.array(dtype=V3)):
    """gaussian_filter1d(centers, sigma, axis=0, mode='nearest') with the symmetric weights gauss[0..r]."""
    k = wp.tid()
    if params[0] != F(0.0):
        return
    nr = gauss.shape[0] - 1
    acc = gauss[0] * centers[k]
    for j in range(1, nr + 1):
        acc = acc + gauss[j] * (centers[wp.min(k + j, K - 1)] + centers[wp.max(k - j, 0)])
    smooth[k] = acc


@wp.kernel
def kf_spline(z: wp.array(dtype=F), smooth: wp.array(dtype=V3), K: int, params: wp.array(dtype=F),
              cp: wp.array(dtype=F), dp: wp.array(dtype=V3), slope_s: wp.array(dtype=V3)):
    """One thread: natural CubicSpline (bc (2, 0) both ends), the tridiagonal system for the knot slopes."""
    if params[0] != F(0.0):
        return
    cpk = F(0.0)
    dpk = V3()
    for k in range(K):
        sub = F(0.0)
        diag = F(0.0)
        sup = F(0.0)
        b = V3()
        if k == 0:
            dx0 = z[1] - z[0]
            diag = F(2.0) * dx0
            sup = dx0
            b = F(3.0) * (smooth[1] - smooth[0])
        elif k == K - 1:
            dxl = z[K - 1] - z[K - 2]
            sub = dxl
            diag = F(2.0) * dxl
            b = F(3.0) * (smooth[K - 1] - smooth[K - 2])
        else:
            dxa = z[k] - z[k - 1]
            dxb = z[k + 1] - z[k]
            sa = (smooth[k] - smooth[k - 1]) / dxa
            sb = (smooth[k + 1] - smooth[k]) / dxb
            sub = dxb
            diag = F(2.0) * (dxa + dxb)
            sup = dxa
            b = F(3.0) * (dxb * sa + dxa * sb)
        if k == 0:
            cpk = sup / diag
            dpk = b / diag
        else:
            m = diag - sub * cpk
            cpk = sup / m
            dpk = (b - sub * dpk) / m
        cp[k] = cpk
        dp[k] = dpk
    sk = dpk
    slope_s[K - 1] = sk
    for kk in range(K - 1):
        k = K - 2 - kk
        sk = dp[k] - cp[k] * sk
        slope_s[k] = sk


@wp.kernel
def kf_frames(v: wp.array(dtype=V3), z: wp.array(dtype=F), cosw: wp.array(dtype=F), smooth: wp.array(dtype=V3),
              slope_s: wp.array(dtype=V3), K: int, ring: int, params: wp.array(dtype=F),
              curve_c: wp.array2d(dtype=V3), quats: wp.array(dtype=V4)):
    """Per knot: the spline's piece (CubicHermiteSpline coefficients), the knot tangent (curve(z, 1)) and the ring's
    frame (x from the cosine moment, orthogonal to the tangent; columns x, y, tangent) as a quaternion."""
    k = wp.tid()
    if params[0] != F(0.0):
        return
    if k < K - 1:
        dx = z[k + 1] - z[k]
        sl = (smooth[k + 1] - smooth[k]) / dx
        tcoef = (slope_s[k] + slope_s[k + 1] - F(2.0) * sl) / dx
        curve_c[k, 0] = tcoef / dx
        curve_c[k, 1] = (sl - slope_s[k]) / dx - tcoef
        curve_c[k, 2] = slope_s[k]
        curve_c[k, 3] = smooth[k]
    tan = V3()
    if k < K - 1:
        tan = slope_s[k]
    else:
        dx = z[K - 1] - z[K - 2]
        sl = (smooth[K - 1] - smooth[K - 2]) / dx
        tcoef = (slope_s[K - 2] + slope_s[K - 1] - F(2.0) * sl) / dx
        c0 = tcoef / dx
        c1 = (sl - slope_s[K - 2]) / dx - tcoef
        tan = slope_s[K - 2] * F(1.0) + c1 * dx * F(2.0) + c0 * (dx * dx) * F(3.0)
    tan = tan / wp.length(tan)
    xv = V3()
    for j in range(ring):
        xv = xv + cosw[j] * (v[k * ring + j] - smooth[k])
    xv = xv - wp.dot(xv, tan) * tan
    xv = xv / wp.max(wp.length(xv), F(1e-12))
    yv = wp.cross(tan, xv)
    quats[k] = quat_from_matrix(M3(xv[0], yv[0], tan[0], xv[1], yv[1], tan[1], xv[2], yv[2], tan[2]))


@wp.kernel
def kf_rotvec(z: wp.array(dtype=F), quats: wp.array(dtype=V4), params: wp.array(dtype=F), rv: wp.array(dtype=V3),
              rates: wp.array(dtype=V3), A: wp.array(dtype=M3), Ai: wp.array(dtype=M3)):
    """RotationSpline: rotation vectors between consecutive knots, initial rates and the rate/rotvec-dot matrices."""
    k = wp.tid()
    if params[0] != F(0.0):
        return
    qi = V4(-quats[k][0], -quats[k][1], -quats[k][2], quats[k][3])
    r = quat_to_rotvec(quat_mul(qi, quats[k + 1]))
    rv[k] = r
    rates[k] = r / (z[k + 1] - z[k])
    A[k] = rate_to_rvdot(r)
    Ai[k] = rvdot_to_rate(r)


@wp.kernel
def kf_factor(z: wp.array(dtype=F), K: int, params: wp.array(dtype=F), rv: wp.array(dtype=V3),
              rates: wp.array(dtype=V3), A: wp.array(dtype=M3), Ai: wp.array(dtype=M3), b0: wp.array(dtype=V3),
              Dinv: wp.array(dtype=M3), fac: wp.array(dtype=M3), first: wp.array(dtype=V3),
              done: wp.array(dtype=wp.int32)):
    """One thread: RotationSpline._solve_for_angular_rates' right-hand side b0 and the block-tridiagonal matrix (d*I
    diagonal blocks, 2*Ai/dt below and 2*A/dt above, from the interior knots), which the iterations share, eliminated
    once: inverse pivot blocks and the elimination factors."""
    done[0] = 0
    if params[0] != F(0.0):
        done[0] = 1
        return
    f0 = rates[0]
    first[0] = f0
    nb = K - 2
    for j in range(nb):
        dta = z[j + 1] - z[j]
        dtb = z[j + 2] - z[j + 1]
        b0[j] = F(6.0) * (rv[j] / (dta * dta) + rv[j + 1] / (dtb * dtb))
    b0[0] = b0[0] - F(2.0) / (z[1] - z[0]) * (Ai[0] @ f0)
    b0[nb - 1] = b0[nb - 1] - F(2.0) / (z[K - 1] - z[K - 2]) * (A[K - 2] @ rates[K - 2])
    di = M3()
    for j in range(nb):
        d = F(4.0) * (F(1.0) / (z[j + 1] - z[j]) + F(1.0) / (z[j + 2] - z[j + 1]))
        D = d * wp.identity(3, dtype=F)
        if j > 0:
            f = (F(2.0) * Ai[j] / (z[j + 1] - z[j])) @ di
            fac[j] = f
            D = D - f @ (F(2.0) * A[j] / (z[j + 1] - z[j]))
        di = wp.inverse(D)
        Dinv[j] = di


@wp.kernel
def kf_nonlinear(K: int, done: wp.array(dtype=wp.int32), rv: wp.array(dtype=V3), rates: wp.array(dtype=V3),
                 A: wp.array(dtype=M3), b0: wp.array(dtype=V3), rhs: wp.array(dtype=V3)):
    """One iteration, per interior knot: b = b0 - nonlinear(rv[:-1], (A @ rates)[:-1])."""
    j = wp.tid()
    if done[0] != 0:
        return
    rhs[j] = b0[j] - accel_nonlinear(rv[j], A[j] @ rates[j])


@wp.kernel
def kf_eliminate(z: wp.array(dtype=F), K: int, done: wp.array(dtype=wp.int32), A: wp.array(dtype=M3),
                 Dinv: wp.array(dtype=M3), fac: wp.array(dtype=M3), rhs: wp.array(dtype=V3), new: wp.array(dtype=V3),
                 rates: wp.array(dtype=V3)):
    """One thread, one iteration: forward and back substitution, the convergence test (|new - old| < TOL (1 + |new|)
    everywhere ends the iterations, as scipy's break), the rates updated."""
    if done[0] != 0:
        return
    nb = K - 2
    prev = rhs[0]  # the chains carry the previous value in registers (no store-then-load per step)
    for j in range(1, nb):
        cur = rhs[j] - fac[j] @ prev
        rhs[j] = cur
        prev = cur
    nxt = Dinv[nb - 1] @ prev
    new[nb - 1] = nxt
    for jj in range(nb - 1):
        j = nb - 2 - jj
        nxt = Dinv[j] @ (rhs[j] - (F(2.0) * A[j + 1] / (z[j + 2] - z[j + 1])) @ nxt)
        new[j] = nxt
    conv = int(1)
    for j in range(nb):
        for ci in range(3):
            dlt = wp.abs(new[j][ci] - rates[j][ci])
            if not (dlt < F(1e-9) * (F(1.0) + wp.abs(new[j][ci]))):
                conv = 0
        rates[j] = new[j]
    if conv == 1:
        done[0] = 1


@wp.kernel
def kf_rvdot(params: wp.array(dtype=F), A: wp.array(dtype=M3), rates: wp.array(dtype=V3), rvdot: wp.array(dtype=V3)):
    k = wp.tid()
    if params[0] != F(0.0):
        return
    rvdot[k] = A[k] @ rates[k]


@wp.kernel
def kf_coeff(z: wp.array(dtype=F), K: int, params: wp.array(dtype=F), rv: wp.array(dtype=V3),
             rates: wp.array(dtype=V3), rvdot: wp.array(dtype=V3), first: wp.array(dtype=V3),
             rv_c: wp.array2d(dtype=V3)):
    """RotationSpline's PPoly coefficients per segment (start rate: first, then rates shifted by one)."""
    k = wp.tid()
    if params[0] != F(0.0):
        return
    ar = first[0]
    if k > 0:
        ar = rates[k - 1]
    dt = z[k + 1] - z[k]
    rv_c[k, 0] = (F(-2.0) * rv[k] + dt * ar + dt * rvdot[k]) / (dt * dt * dt)
    rv_c[k, 1] = (F(3.0) * rv[k] - F(2.0) * dt * ar - dt * rvdot[k]) / (dt * dt)
    rv_c[k, 2] = ar
    rv_c[k, 3] = V3()


@wp.kernel
def kf_crown(v: wp.array(dtype=V3), ring: int, crown: wp.array(dtype=wp.int32), crown_ref: wp.array(dtype=V3),
             crown_rc: V3, hook_start: V3, hook_end: V3, params: wp.array(dtype=F), misc_m: wp.array(dtype=M3),
             misc_v: wp.array(dtype=V3), misc_f: wp.array(dtype=F)):
    """One thread: RelativeScanBinding's rigid fit of the crown vertices and the hook proximity of the last ring."""
    if params[0] != F(0.0):
        return
    nc = crown.shape[0]
    cc = V3()
    for i in range(nc):
        cc = cc + v[crown[i]]
    cc = cc / F(nc)
    H = M3()
    for i in range(nc):
        H = H + wp.outer(crown_ref[i] - crown_rc, v[crown[i]] - cc)
    misc_m[0] = rot_np(H)
    misc_v[0] = cc
    # vertices[-24:].mean(0) of the package's float32 input: numpy sums the rows in float32 and divides in float32
    n_v = v.shape[0]
    c32 = wp.vec3f()
    for j in range(ring):
        q = v[n_v - ring + j]
        c32 = c32 + wp.vec3f(wp.float32(q[0]), wp.float32(q[1]), wp.float32(q[2]))
    c32 = c32 / wp.float32(ring)
    centre = V3(F(c32[0]), F(c32[1]), F(c32[2]))
    axis = hook_end - hook_start
    length = wp.length(axis)
    axis = axis / length
    nearest = hook_start + wp.clamp(wp.dot(centre - hook_start, axis), F(0.0), length) * axis
    t = wp.clamp((wp.length(centre - nearest) - F(0.04)) / F(0.14), F(0.0), F(1.0))
    misc_f[0] = F(1.0) - t * t * (F(3.0) - F(2.0) * t)


@wp.kernel
def k_splat(params: wp.array(dtype=F), n_sec: int, K: int, gw: wp.array2d(dtype=F), pos0: wp.array(dtype=V3),
            rest_c: wp.array(dtype=V3), cov0: wp.array(dtype=M3), centers: wp.array(dtype=V3),
            r_sec: wp.array(dtype=M3), rd_sec: wp.array(dtype=M3), rd_c: wp.array(dtype=V3),
            z: wp.array(dtype=F), sample_z: wp.array(dtype=F), relative: wp.array(dtype=V3),
            orig_cov: wp.array(dtype=M3), fold_w: wp.array(dtype=F), curve_c: wp.array2d(dtype=V3),
            rv_c: wp.array2d(dtype=V3), quats: wp.array(dtype=V4), target: wp.array(dtype=V3),
            target_cov: wp.array(dtype=M3), crown_w: wp.array(dtype=F), crown_rc: V3, misc_m: wp.array(dtype=M3),
            misc_v: wp.array(dtype=V3), misc_f: wp.array(dtype=F), hook_start: V3, hook_end: V3, hook_radius: F,
            R: M3, T: V3, dst: wp.array(dtype=V3)):
    """Per splat: Garment.deform's transport, FoldBinding's frame transport and blend, RelativeScanBinding's blends,
    the hook contact (covariance chain only where it can act), float32 rounding, back to the world frame."""
    n = wp.tid()
    if params[0] != F(0.0):
        return
    p = V3()
    a = M3()
    tr = V3()
    ard = M3()
    for s in range(n_sec):
        w = gw[n, s]
        p = p + w * (r_sec[s] @ (pos0[n] - rest_c[s]) + centers[s])
        a = a + w * r_sec[s]
        tr = tr + w * (rd_sec[s] @ (target[n] - rd_c[s]) + centers[s])
        ard = ard + w * rd_sec[s]
    zq = sample_z[n]
    i = interval(z, K, zq)
    d = zq - z[i]
    curve = ppoly_value(curve_c[i, 0], curve_c[i, 1], curve_c[i, 2], curve_c[i, 3], d)
    rvec = ppoly_value(rv_c[i, 0], rv_c[i, 1], rv_c[i, 2], rv_c[i, 3], d)
    fm = quat_to_matrix(quat_mul(quats[i], rotvec_to_quat(rvec)))
    fw = fold_w[n]
    pts = (curve + fm @ relative[n]) * fw + p * (F(1.0) - fw)
    rot_c = misc_m[0]
    rigid = rot_c @ (target[n] - crown_rc) + misc_v[0]
    cw = crown_w[n]
    prox = misc_f[0]
    p3 = (tr * (F(1.0) - cw) + rigid * cw) * prox + pts * (F(1.0) - prox)
    if params[2] != F(0.0):
        axis = hook_end - hook_start
        length = wp.length(axis)
        axis = axis / length
        along = wp.clamp(wp.dot(p3 - hook_start, axis), F(0.0), length)
        relv = p3 - (hook_start + along * axis)
        dist = wp.length(relv)
        nrm = relv / wp.max(dist, F(1e-12))
        locality = wp.clamp((F(0.03) - dist) / F(0.01), F(0.0), F(1.0))
        if locality > F(0.0):
            cov_b = a @ cov0[n] @ wp.transpose(a)
            cov_f = fm @ orig_cov[n] @ wp.transpose(fm)
            cov = cov_f * fw + cov_b * (F(1.0) - fw)
            cov_r = ard @ target_cov[n] @ wp.transpose(ard)
            cov_g = rot_c @ target_cov[n] @ wp.transpose(rot_c)
            cov3 = (cov_r * (F(1.0) - cw) + cov_g * cw) * prox + cov * (F(1.0) - prox)
            sigma = wp.sqrt(wp.max(wp.dot(nrm, cov3 @ nrm), F(1e-12)))
            clearance = hook_radius + F(0.0015) + wp.min(F(0.75) * sigma, F(0.004))
            gap = clearance - dist
            smooth_pos = F(0.5) * (gap + wp.sqrt(gap * gap + F(0.0003) * F(0.0003)))
            p3 = p3 + nrm * (smooth_pos * locality * fw)
    dst[n] = R @ round3(p3) + T


CHUNK_BLOCK = 32  # splats per partial sum of the chunk fits


@wp.kernel
def kc_mean_part(params: wp.array(dtype=F), blk_lo: wp.array(dtype=wp.int32), blk_hi: wp.array(dtype=wp.int32),
                 members: wp.array(dtype=wp.int32), dst: wp.array(dtype=V3), part: wp.array(dtype=V3)):
    b = wp.tid()
    if params[0] != F(0.0):
        return
    c = V3()
    for k in range(blk_lo[b], blk_hi[b]):
        c = c + dst[members[k]]
    part[b] = c


@wp.kernel
def kc_mean(params: wp.array(dtype=F), bstart: wp.array(dtype=wp.int32), mstart: wp.array(dtype=wp.int32),
            part: wp.array(dtype=V3), c_dst: wp.array(dtype=V3)):
    v = wp.tid()
    if params[0] != F(0.0):
        return
    c = V3()
    for b in range(bstart[v], bstart[v + 1]):
        c = c + part[b]
    c_dst[v] = c / F(wp.max(mstart[v + 1] - mstart[v], 1))


@wp.kernel
def kc_cross_part(params: wp.array(dtype=F), blk_chunk: wp.array(dtype=wp.int32), blk_lo: wp.array(dtype=wp.int32),
                  blk_hi: wp.array(dtype=wp.int32), members: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                  c_src: wp.array(dtype=V3), dst: wp.array(dtype=V3), c_dst: wp.array(dtype=V3),
                  part: wp.array(dtype=M3)):
    b = wp.tid()
    if params[0] != F(0.0):
        return
    v = blk_chunk[b]
    H = M3()
    for k in range(blk_lo[b], blk_hi[b]):
        m = members[k]
        H = H + wp.outer(src[m] - c_src[v], dst[m] - c_dst[v])
    part[b] = H


@wp.kernel
def kc_fit(params: wp.array(dtype=F), bstart: wp.array(dtype=wp.int32), mstart: wp.array(dtype=wp.int32),
           part: wp.array(dtype=M3), c_src: wp.array(dtype=V3), c_dst: wp.array(dtype=V3), fit_inv: wp.array(dtype=M3),
           affine: int, reg: F, lo: F, hi: F, rot: wp.array(dtype=M3), shift: wp.array(dtype=V3)):
    """The transform of each vertex chunk mapping its first-frame splats to the bound ones, as LiveGarmentSplats.matrices:
    the rigid best fit (Kabsch with its determinant fix), or with `affine` the regularized affine section fit built on it
    ((H^T + reg R) fit_inv, singular values clamped to [lo, hi]); chunks of fewer than three splats only translate."""
    v = wp.tid()
    if params[0] != F(0.0):
        rot[v] = wp.identity(3, dtype=F)
        shift[v] = V3()
        return
    H = M3()
    for b in range(bstart[v], bstart[v + 1]):
        H = H + part[b]
    r = wp.identity(3, dtype=F)
    if mstart[v + 1] - mstart[v] >= 3:
        r = rot_np(H)
        if affine != 0:
            r = affine_np((wp.transpose(H) + reg * r) @ fit_inv[v], lo, hi)
    rot[v] = r
    shift[v] = c_dst[v] - r @ c_src[v]


@wp.kernel
def kp_fit(params: wp.array(dtype=F), pstart: wp.array(dtype=wp.int32), pmembers: wp.array(dtype=wp.int32),
           src: wp.array(dtype=V3), dst: wp.array(dtype=V3), c_src: wp.array(dtype=V3),
           part_chunk: wp.array(dtype=wp.int32), rot: wp.array(dtype=M3), fit_inv: wp.array(dtype=M3), affine: int,
           reg: F, lo: F, hi: F, prior: F, prot: wp.array(dtype=M3), pshift: wp.array(dtype=V3)):
    """eai_route_walk_render.cell_fits, one fit cell (prim) per thread: the Kabsch fit of its cross moment plus
    prior * count * its chunk's map^T, or with `affine` the regularized affine fit built on it
    ((H^T + reg R + mu L) fit_inv, singular values clamped to [lo, hi])."""
    k = wp.tid()
    if params[0] != F(0.0):
        prot[k] = wp.identity(3, dtype=F)
        pshift[k] = V3()
        return
    a = pstart[k]
    b = pstart[k + 1]
    cd = V3()
    for j in range(a, b):
        cd = cd + dst[pmembers[j]]
    cd = cd / F(wp.max(b - a, 1))
    cs = c_src[k]
    H = M3()
    for j in range(a, b):
        m = pmembers[j]
        H = H + wp.outer(src[m] - cs, dst[m] - cd)
    mu = prior * F(b - a)
    L = rot[part_chunk[k]]
    r = rot_np(H + mu * wp.transpose(L))
    if affine != 0:
        r = affine_np((wp.transpose(H) + reg * r + mu * L) @ fit_inv[k], lo, hi)
    prot[k] = r
    pshift[k] = cd - r @ cs


@wp.kernel
def kc_place(o_chunk: wp.array(dtype=wp.int32), o_part: wp.array(dtype=wp.int32), opaque_all: wp.array(dtype=wp.int32),
             near: wp.array(dtype=wp.int32), src: wp.array(dtype=V3), prot: wp.array(dtype=M3),
             pshift: wp.array(dtype=V3), placed: wp.array(dtype=V3)):
    """Opaque splats of chunks near a hand, as placed this frame (by their fit cells)."""
    k = wp.tid()
    v = o_chunk[k]
    if near[v] == 0:
        return
    pq = o_part[k]
    placed[k] = prot[pq] @ src[opaque_all[k]] + pshift[pq]


@wp.kernel
def kc_sphere_part(near: wp.array(dtype=wp.int32), oblk_chunk: wp.array(dtype=wp.int32),
                   oblk_lo: wp.array(dtype=wp.int32), oblk_hi: wp.array(dtype=wp.int32), placed: wp.array(dtype=V3),
                   centre: wp.array(dtype=V3), part: wp.array(dtype=V3), part_r: wp.array(dtype=F), stage: int):
    """hand_hit's chunk sphere in two passes over blocks: sums for the mean (stage 0), then the radius (stage 1)."""
    b = wp.tid()
    v = oblk_chunk[b]
    if near[v] == 0:
        return
    if stage == 0:
        c = V3()
        for k in range(oblk_lo[b], oblk_hi[b]):
            c = c + placed[k]
        part[b] = c
    else:
        r = F(0.0)
        for k in range(oblk_lo[b], oblk_hi[b]):
            r = wp.max(r, wp.length(placed[k] - centre[v]))
        part_r[b] = r


@wp.kernel
def kc_sphere(near: wp.array(dtype=wp.int32), obstart: wp.array(dtype=wp.int32), ostart: wp.array(dtype=wp.int32),
              part: wp.array(dtype=V3), part_r: wp.array(dtype=F), centre: wp.array(dtype=V3),
              reach: wp.array(dtype=F), stage: int):
    v = wp.tid()
    if near[v] == 0:
        return
    if stage == 0:
        c = V3()
        for b in range(obstart[v], obstart[v + 1]):
            c = c + part[b]
        centre[v] = c / F(ostart[v + 1] - ostart[v])
    else:
        r = F(0.0)
        for b in range(obstart[v], obstart[v + 1]):
            r = wp.max(r, part_r[b])
        reach[v] = r


@wp.kernel
def k_hands(poses_p: wp.array(dtype=V3), poses_q: wp.array(dtype=V4), plane_hull: wp.array(dtype=wp.int32),
            hull_body: wp.array(dtype=wp.int32), plane_local: wp.array(dtype=V4), planes: wp.array(dtype=V4),
            planes32: wp.array(dtype=wp.vec4f)):
    """HandHulls.world: world planes n.x + b (and a float32 copy for the prefilters)."""
    i = wp.tid()
    body = hull_body[plane_hull[i]]
    R = quat_rotation(poses_q[body])
    pl = plane_local[i]
    nw = R @ V3(pl[0], pl[1], pl[2])
    w = V4(nw[0], nw[1], nw[2], pl[3] - wp.dot(nw, poses_p[body]))
    planes[i] = w
    planes32[i] = wp.vec4f(wp.float32(w[0]), wp.float32(w[1]), wp.float32(w[2]), wp.float32(w[3]))


@wp.kernel
def k_hand_points(poses_p: wp.array(dtype=V3), poses_q: wp.array(dtype=V4), vert_hull: wp.array(dtype=wp.int32),
                  hull_body: wp.array(dtype=wp.int32), vert_local: wp.array(dtype=V3), verts: wp.array(dtype=V3),
                  verts32: wp.array(dtype=wp.vec3f)):
    """HandHulls.world_vertices (and a float32 copy)."""
    i = wp.tid()
    body = hull_body[vert_hull[i]]
    q = quat_rotation(poses_q[body]) @ vert_local[i] + poses_p[body]
    verts[i] = q
    verts32[i] = wp.vec3f(wp.float32(q[0]), wp.float32(q[1]), wp.float32(q[2]))


@wp.kernel
def k_hull_centres(poses_p: wp.array(dtype=V3), poses_q: wp.array(dtype=V4), hull_body: wp.array(dtype=wp.int32),
                   centre_local: wp.array(dtype=V3), centres: wp.array(dtype=V3)):
    h = wp.tid()
    body = hull_body[h]
    centres[h] = quat_rotation(poses_q[body]) @ centre_local[h] + poses_p[body]


@wp.kernel
def k_palms(hand_hulls: wp.array(dtype=wp.int32), centres: wp.array(dtype=V3), palms: wp.array(dtype=V3)):
    """Each hand's palm: the mean of its hull centres."""
    h = wp.tid()
    a = hand_hulls[h]
    b = hand_hulls[h + 1]
    c = V3()
    for k in range(a, b):
        c = c + centres[k]
    palms[h] = c / F(b - a)


@wp.kernel
def k_near(n_hands: int, hand_hulls: wp.array(dtype=wp.int32), palms: wp.array(dtype=V3),
           centres_h: wp.array(dtype=V3), radii: wp.array(dtype=F), rot: wp.array(dtype=M3), shift: wp.array(dtype=V3),
           c_src: wp.array(dtype=V3), reach: wp.array(dtype=F), has_opaque: wp.array(dtype=wp.int32), reach_m: F,
           near: wp.array(dtype=wp.int32), hit: wp.array(dtype=wp.int32)):
    """Per chunk, the hands within 0.3 m of their palm whose hulls' spheres come within its reach (bit mask)."""
    v = wp.tid()
    hit[v] = 0
    near[v] = 0
    if has_opaque[v] == 0:
        return
    centre = rot[v] @ c_src[v] + shift[v]
    mask = int(0)
    for h in range(n_hands):
        if wp.length(centre - palms[h]) < F(0.3):
            best = F(1e300)
            for k in range(hand_hulls[h], hand_hulls[h + 1]):
                best = wp.min(best, wp.length(centre - centres_h[k]) - radii[k])
            if best < reach[v] + reach_m:
                mask = mask | (1 << h)
    near[v] = mask


@wp.kernel
def k_hit(near: wp.array(dtype=wp.int32), o_chunk: wp.array(dtype=wp.int32), placed: wp.array(dtype=V3),
          centre: wp.array(dtype=V3),
          reach: wp.array(dtype=F), hull_hand: wp.array(dtype=wp.int32), hull_planes: wp.array(dtype=wp.int32),
          planes: wp.array(dtype=V4), planes32: wp.array(dtype=wp.vec4f), centres_h: wp.array(dtype=V3),
          radii: wp.array(dtype=F), grown_reach: wp.array(dtype=F), reach_m: F, hit: wp.array(dtype=wp.int32)):
    """hand_hit, one (opaque splat, hull of a selected hand) per thread: inside the hull by less than
    DENT_CELL_REACH_M (every plane), the hull first filtered by the chunk's sphere as hand_hit does."""
    hull, k = wp.tid()
    v = o_chunk[k]
    if (near[v] & (1 << hull_hand[hull])) == 0 or hit[v] != 0:
        return
    if not (wp.length(centres_h[hull] - centre[v]) < radii[hull] + reach[v] + reach_m):
        return
    p = placed[k]
    if wp.length(p - centres_h[hull]) >= grown_reach[hull]:  # outside the hull grown by reach_m
        return
    p32 = wp.vec3f(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2]))
    r32 = wp.float32(reach_m)
    for j in range(hull_planes[hull], hull_planes[hull + 1]):
        q = planes32[j]
        d32 = q[0] * p32[0] + q[1] * p32[1] + q[2] * p32[2] + q[3]
        if d32 < r32 - F32_MARGIN:
            continue
        if d32 > r32 + F32_MARGIN:
            return
        pl = planes[j]
        if not (pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3] < reach_m):
            return
    wp.atomic_max(hit, v, 1)


@wp.kernel
def k_cell_prep(hit: wp.array(dtype=wp.int32), cell_chunk: wp.array(dtype=wp.int32), cell_part: wp.array(dtype=wp.int32),
                cell_face: wp.array(dtype=wp.vec3i), cell_bary: wp.array(dtype=V3), cstart: wp.array(dtype=wp.int32),
                cell_opaque: wp.array(dtype=wp.int32), x: wp.array(dtype=V3), src: wp.array(dtype=V3),
                prot: wp.array(dtype=M3), pshift: wp.array(dtype=V3), n0: wp.array(dtype=V3),
                active: wp.array(dtype=wp.int32), foot0: wp.array(dtype=V3), normal: wp.array(dtype=V3),
                centre: wp.array(dtype=V3), reach: wp.array(dtype=F), fmean: wp.array(dtype=V3),
                up: wp.array(dtype=V3), extent: wp.array(dtype=F), need: wp.array(dtype=F), gap: wp.array(dtype=F),
                far: wp.array(dtype=F)):
    """Per cell of a hit chunk: its plane, its opaque splats' sphere (column_scale), their foot points' mean and
    extent and the side of the cloth they lie on (footprint_scale); the reductions start."""
    c = wp.tid()
    active[c] = 0
    need[c] = F(1.0)
    gap[c] = F(1e300)
    far[c] = F(1e300)
    v = cell_chunk[c]
    a = cstart[c]
    b = cstart[c + 1]
    if hit[v] == 0 or b == a:
        return
    pq = cell_part[c]
    foot, nn = cell_plane(x, cell_face[c], cell_bary[c], prot[pq] @ n0[v])
    cen = V3()
    fm = V3()
    om = F(0.0)
    for k in range(a, b):
        w = prot[pq] @ src[cell_opaque[k]] + pshift[pq]
        off = wp.dot(w - foot, nn)
        cen = cen + w
        fm = fm + (w - off * nn)
        om = om + off
    cnt = F(b - a)
    cen = cen / cnt
    fm = fm / cnt
    om = om / cnt
    r = F(0.0)
    e = F(0.0)
    for k in range(a, b):
        w = prot[pq] @ src[cell_opaque[k]] + pshift[pq]
        off = wp.dot(w - foot, nn)
        r = wp.max(r, wp.length(w - cen))
        e = wp.max(e, wp.length(w - off * nn - fm))
    active[c] = 1
    foot0[c] = foot
    normal[c] = nn
    centre[c] = cen
    reach[c] = r
    fmean[c] = fm
    if om >= F(0.0):
        up[c] = nn
    else:
        up[c] = -nn
    extent[c] = e


@wp.kernel
def k_cell_column(active: wp.array(dtype=wp.int32), p_cell: wp.array(dtype=wp.int32),
                  cell_opaque: wp.array(dtype=wp.int32), cell_chunk: wp.array(dtype=wp.int32),
                  cell_part: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                  prot: wp.array(dtype=M3), pshift: wp.array(dtype=V3), foot0: wp.array(dtype=V3), normal: wp.array(dtype=V3),
                  centre: wp.array(dtype=V3), reach: wp.array(dtype=F), hull_hand: wp.array(dtype=wp.int32),
                  hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4), centres_h: wp.array(dtype=V3),
                  radii: wp.array(dtype=F), grown_clear: wp.array(dtype=F), hull_verts: wp.array(dtype=wp.int32),
                  verts: wp.array(dtype=V3), verts32: wp.array(dtype=wp.vec3f), clearance: F, fp_reach: F,
                  need: wp.array(dtype=F), far: wp.array(dtype=F)):
    """One (opaque splat of an active cell, hull of a selected hand) per thread: column_scale's bound (the hull's
    entry along the splat's normal line over its height; the plane loop stops once enter >= leave, leave <= 0,
    enter >= height or enter/height cannot lower the cell's minimum: enter only grows and leave only shrinks) and the
    far test (any hand point within fp_reach of the splat's foot point)."""
    hull, k = wp.tid()
    c = p_cell[k]
    if active[c] == 0:
        return
    v = cell_chunk[c]
    if (near[v] & (1 << hull_hand[hull])) == 0:
        return
    nn = normal[c]
    pq = cell_part[c]
    w = prot[pq] @ src[cell_opaque[k]] + pshift[pq]
    off = wp.dot(w - foot0[c], nn)
    height = wp.abs(off)
    upp = nn
    if off < F(0.0):
        upp = -nn
    foot = w - off * nn
    ch = centres_h[hull]
    rh = radii[hull]
    # the entry point lies on the segment foot .. foot + height*upp and in the hull grown by clearance
    tseg = wp.clamp(wp.dot(ch - foot, upp), F(0.0), height)
    seg_ok = wp.length(foot + tseg * upp - ch) <= grown_clear[hull]
    if seg_ok and wp.length(ch - centre[c]) < rh + reach[c] + clearance:
        enter = F(-1e300)
        leave = F(1e300)
        blocked = int(0)
        for j in range(hull_planes[hull], hull_planes[hull + 1]):
            pl = planes[j]
            pn = V3(pl[0], pl[1], pl[2])
            av = wp.dot(upp, pn)
            bv = wp.dot(foot, pn) + pl[3] - clearance
            if av < F(-1e-12):
                enter = wp.max(enter, -bv / av)
            elif av > F(1e-12):
                leave = wp.min(leave, -bv / av)
            elif bv > F(0.0):
                blocked = 1
            if blocked == 1 or enter >= leave or leave <= F(0.0) or enter >= height or enter >= need[c] * height:
                blocked = 1
                break
        if blocked == 0 and enter < leave and leave > F(0.0) and enter > F(0.0) and height > enter:
            wp.atomic_min(need, c, enter / height)
    if far[c] >= fp_reach and wp.length(ch - foot) - rh < fp_reach:
        ft32 = wp.vec3f(wp.float32(foot[0]), wp.float32(foot[1]), wp.float32(foot[2]))
        fr32 = wp.float32(fp_reach) + F32_MARGIN
        for j in range(hull_verts[hull], hull_verts[hull + 1]):
            if wp.length(verts32[j] - ft32) >= fr32:
                continue
            d = wp.length(foot - verts[j])
            if d < fp_reach:
                wp.atomic_min(far, c, d)
                break


@wp.kernel
def k_cell_decide(active: wp.array(dtype=wp.int32), need: wp.array(dtype=F), far: wp.array(dtype=F), min_scale: F,
                  fp_reach: F, want_fp: wp.array(dtype=wp.int32)):
    """footprint_scale is evaluated only where the CPU path evaluates it (column above the least scale, not far)."""
    c = wp.tid()
    want_fp[c] = 0
    if active[c] == 1:
        if wp.clamp(need[c], min_scale, F(1.0)) > min_scale and far[c] < fp_reach:
            want_fp[c] = 1


@wp.kernel
def k_cell_footprint(want_fp: wp.array(dtype=wp.int32), p_cell: wp.array(dtype=wp.int32),
                     cell_opaque: wp.array(dtype=wp.int32), cell_chunk: wp.array(dtype=wp.int32),
                     cell_part: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                     prot: wp.array(dtype=M3), pshift: wp.array(dtype=V3), foot0: wp.array(dtype=V3),
                     normal: wp.array(dtype=V3),
                     fmean: wp.array(dtype=V3), up: wp.array(dtype=V3), extent: wp.array(dtype=F),
                     hull_hand: wp.array(dtype=wp.int32), centres_h: wp.array(dtype=V3), radii: wp.array(dtype=F),
                     hull_verts: wp.array(dtype=wp.int32), verts: wp.array(dtype=V3),
                     verts32: wp.array(dtype=wp.vec3f), reach_m: F, spread_m: F, fp_reach: F,
                     gap: wp.array(dtype=F)):
    """footprint_scale, one (opaque splat of a cell that needs it, hull of a selected hand) per thread: the nearest
    hand point in the band over the cloth (from the cell's foot mean along its side), projected onto the cloth plane,
    to the splat's foot point. A hull or hand point farther than reach_m + spread_m + the cell's foot extent from the
    foot mean cannot come within spread_m of a foot point (the band is at most reach_m thick): skipped."""
    hull, k = wp.tid()
    c = p_cell[k]
    if want_fp[c] == 0:
        return
    v = cell_chunk[c]
    if (near[v] & (1 << hull_hand[hull])) == 0:
        return
    fm = fmean[c]
    bound = reach_m + spread_m + extent[c] + F(1e-9)
    if wp.length(centres_h[hull] - fm) - radii[hull] > bound:
        return
    nn = normal[c]
    pq = cell_part[c]
    w = prot[pq] @ src[cell_opaque[k]] + pshift[pq]
    foot = w - wp.dot(w - foot0[c], nn) * nn
    # foot and fm lie on the cell's plane and the band is under reach_m thick: a hand point fp_reach = hypot(spread_m,
    # reach_m) or more from the foot point is more than spread_m from it across the plane
    if wp.length(centres_h[hull] - foot) - radii[hull] >= fp_reach:
        return
    upc = up[c]
    fm32 = wp.vec3f(wp.float32(fm[0]), wp.float32(fm[1]), wp.float32(fm[2]))
    up32 = wp.vec3f(wp.float32(upc[0]), wp.float32(upc[1]), wp.float32(upc[2]))
    ft32 = wp.vec3f(wp.float32(foot[0]), wp.float32(foot[1]), wp.float32(foot[2]))
    lo32 = wp.float32(-0.01) - F32_MARGIN
    hi32 = wp.float32(reach_m) + F32_MARGIN
    fr32 = wp.float32(fp_reach) + F32_MARGIN
    gmin = F(1e300)
    for j in range(hull_verts[hull], hull_verts[hull + 1]):
        q32 = verts32[j]
        h32 = wp.dot(q32 - fm32, up32)
        if h32 <= lo32 or h32 >= hi32 or wp.length(q32 - ft32) >= fr32:
            continue  # outside the band, or fp_reach or more from the foot point, beyond the float32 error
        q = verts[j]
        dq = q - fm
        hh = wp.dot(dq, upc)
        if hh > F(-0.01) and hh < reach_m:
            gmin = wp.min(gmin, wp.length(foot - (q - wp.dot(dq, nn) * nn)))
    if gmin < F(1e300):
        wp.atomic_min(gap, c, gmin)


@wp.kernel
def k_press(active: wp.array(dtype=wp.int32), want_fp: wp.array(dtype=wp.int32), need: wp.array(dtype=F),
            gap: wp.array(dtype=F), min_scale: F, spread_m: F, ramp: F, press: wp.array(dtype=F)):
    """Per cell: the raw scale (column, and the footprint where it can lower it), then the causal fade."""
    c = wp.tid()
    raw = F(1.0)
    if active[c] == 1:
        column = wp.clamp(need[c], min_scale, F(1.0))
        raw = column
        if want_fp[c] == 1:
            fp = F(1.0)
            if gap[c] < F(1e299):
                xg = wp.clamp(gap[c] / spread_m, F(0.0), F(1.0))
                fp = min_scale + (F(1.0) - min_scale) * xg * xg * (F(3.0) - F(2.0) * xg)
            raw = wp.min(column, fp)
    press[c] = wp.max(wp.min(raw, press[c] + ramp), min_scale)


@wp.kernel
def k_hook_cap(parts: wp.array(dtype=wp.int32), w: wp.array(dtype=F), st: wp.array(dtype=F),
               prot: wp.array(dtype=M3), pshift: wp.array(dtype=V3)):
    """HB_HOOK_CAP (LiveGarmentSplats.hook_cap): the listed cells' fits blended towards rest + the hook top's motion."""
    i = wp.tid()
    a = st[0]*w[i]
    if a <= F(0.):
        return
    p = parts[i]
    prot[p] = prot[p]*(F(1.)-a)+wp.identity(n=3, dtype=F)*a
    pshift[p] = pshift[p]*(F(1.)-a)+V3(st[1], st[2], st[3])*a


@wp.kernel
def k_out(part_chunk: wp.array(dtype=wp.int32), part_cell: wp.array(dtype=wp.int32), base: int,
          prot: wp.array(dtype=M3), pshift: wp.array(dtype=V3), press: wp.array(dtype=F),
          cell_face: wp.array(dtype=wp.vec3i), cell_bary: wp.array(dtype=V3), x: wp.array(dtype=V3),
          n0: wp.array(dtype=V3), out: wp.array(dtype=M4)):
    """Row-vector world matrix per prim: its fit cell's transform, a pressed cell scaled out of its cloth plane."""
    k = wp.tid()
    v = part_chunk[k]
    c = part_cell[k]
    R = prot[k]
    t = pshift[k]
    if c >= 0:
        s = press[c]
        if s < F(1.0):
            foot, nn = cell_plane(x, cell_face[c], cell_bary[c], R @ n0[v])
            A = wp.identity(3, dtype=F) - (F(1.0) - s) * wp.outer(nn, nn)
            t = A @ t + (F(1.0) - s) * wp.dot(nn, foot) * nn
            R = A @ R
    out[base + k] = M4(R[0, 0], R[1, 0], R[2, 0], F(0.0),
                       R[0, 1], R[1, 1], R[2, 1], F(0.0),
                       R[0, 2], R[1, 2], R[2, 2], F(0.0),
                       t[0], t[1], t[2], F(1.0))


@wp.func
def row_place(M: M4, q: V3):
    """A source splat placed by a row-vector prim matrix."""
    return V3(q[0] * M[0, 0] + q[1] * M[1, 0] + q[2] * M[2, 0] + M[3, 0],
              q[0] * M[0, 1] + q[1] * M[1, 1] + q[2] * M[2, 1] + M[3, 1],
              q[0] * M[0, 2] + q[1] * M[1, 2] + q[2] * M[2, 2] + M[3, 2])


@wp.kernel
def k_tube_near(centre: wp.array(dtype=V3), reach: wp.array(dtype=F), tube_a: wp.array(dtype=V3),
                tube_b: wp.array(dtype=V3), tube_r: wp.array(dtype=F), base: int, out: wp.array(dtype=M4),
                near: wp.array(dtype=wp.int64)):
    """Per prim, the tubes its splats can come within reach of (bit t of an int64, at most 64 tubes): its first-frame
    bounding sphere (`centre`, `reach`) placed and stretched by its matrix, plus 10 cm for its shifts over the rounds.
    A skip, same result."""
    k = wp.tid()
    M = out[base + k]
    cw = row_place(M, centre[k])
    stretch = wp.sqrt(wp.max(wp.max(M[0, 0] * M[0, 0] + M[0, 1] * M[0, 1] + M[0, 2] * M[0, 2],
                                    M[1, 0] * M[1, 0] + M[1, 1] * M[1, 1] + M[1, 2] * M[1, 2]),
                             M[2, 0] * M[2, 0] + M[2, 1] * M[2, 1] + M[2, 2] * M[2, 2]))
    mask = wp.int64(0)
    for t in range(tube_r.shape[0]):
        a = tube_a[t]
        axis = tube_b[t] - a
        length = wp.length(axis)
        axis = axis / length
        rel = cw - (a + wp.clamp(wp.dot(cw - a, axis), F(0.0), length) * axis)
        if wp.length(rel) < tube_r[t] + F(0.021) + F(1.7320508075688772) * stretch * reach[k] + F(0.1):
            mask = mask | (wp.int64(1) << wp.int64(t))
    near[k] = mask


@wp.kernel
def k_tube_push(rows: wp.array(dtype=wp.int32), row_part: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                sigma: wp.array(dtype=F), tube_a: wp.array(dtype=V3), tube_b: wp.array(dtype=V3),
                tube_r: wp.array(dtype=F), near: wp.array(dtype=wp.int64), base: int, out: wp.array(dtype=M4),
                push: wp.array(dtype=V3)):
    """eai_cloth_runtime.display_tube_push of one opaque prim splat placed by its prim's matrix (tube after tube,
    twice)."""
    j = wp.tid()
    k = row_part[j]
    mask = near[k]
    if mask == wp.int64(0):
        push[j] = V3()
        return
    p0 = row_place(out[base + k], src[rows[j]])
    p = p0
    for _i in range(2):
        for t in range(tube_r.shape[0]):
            if (mask & (wp.int64(1) << wp.int64(t))) == wp.int64(0):
                continue
            a = tube_a[t]
            axis = tube_b[t] - a
            length = wp.length(axis)
            axis = axis / length
            along = wp.clamp(wp.dot(p - a, axis), F(0.0), length)
            rel = p - (a + along * axis)
            dist = wp.length(rel)
            radius = tube_r[t]
            if dist < radius + F(0.021):
                nrm = rel / wp.max(dist, F(1e-12))
                gap = radius + F(0.0015) + wp.min(F(0.75) * sigma[rows[j]], F(0.004)) - dist
                amount = F(0.5) * (gap + wp.sqrt(gap * gap + F(0.0003) * F(0.0003))) * \
                    wp.clamp((radius + F(0.021) - dist) / F(0.01), F(0.0), F(1.0))
                p = p + nrm * amount
    push[j] = p - p0


@wp.kernel
def k_tube_shift(rows_start: wp.array(dtype=wp.int32), near: wp.array(dtype=wp.int64), push: wp.array(dtype=V3),
                 min_size: F, base: int, out: wp.array(dtype=M4)):
    """eai_cloth_runtime.display_part_shift: the prim translated by the push of its splat pushed furthest (none below
    DISPLAY_SHIFT_MIN_M)."""
    k = wp.tid()
    if near[k] == wp.int64(0):
        return
    best = V3()
    best_size = min_size
    for j in range(rows_start[k], rows_start[k + 1]):
        size = wp.dot(push[j], push[j])
        if size > best_size:
            best_size = size
            best = push[j]
    if best_size > min_size:
        M = out[base + k]
        out[base + k] = M4(M[0, 0], M[0, 1], M[0, 2], M[0, 3], M[1, 0], M[1, 1], M[1, 2], M[1, 3],
                           M[2, 0], M[2, 1], M[2, 2], M[2, 3], M[3, 0] + best[0], M[3, 1] + best[1],
                           M[3, 2] + best[2], M[3, 3])


@wp.kernel
def k_shift_off_tubes(rows_start: wp.array(dtype=wp.int32), rows: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                      push: wp.array(dtype=V3), min_size: F, base: int, out: wp.array(dtype=M4),
                      near: wp.array(dtype=wp.int64), tube_a: wp.array(dtype=V3), tube_b: wp.array(dtype=V3),
                      tube_r: wp.array(dtype=F)):
    """k_tube_shift for the hands' last push (LiveGarmentSplats.matrices): not where the shift puts one of the prim's
    opaque splats into a tube (`near`: k_tube_near's tubes)."""
    k = wp.tid()
    best = V3()
    best_size = min_size
    for j in range(rows_start[k], rows_start[k + 1]):
        size = wp.dot(push[j], push[j])
        if size > best_size:
            best_size = size
            best = push[j]
    if best_size <= min_size:
        return
    M = out[base + k]
    for j in range(rows_start[k], rows_start[k + 1]):
        if _in_near_tubes(row_place(M, src[rows[j]]) + best, near[k], tube_a, tube_b, tube_r) == 1:
            return
    out[base + k] = M4(M[0, 0], M[0, 1], M[0, 2], M[0, 3], M[1, 0], M[1, 1], M[1, 2], M[1, 3],
                       M[2, 0], M[2, 1], M[2, 2], M[2, 3], M[3, 0] + best[0], M[3, 1] + best[1],
                       M[3, 2] + best[2], M[3, 3])


@wp.kernel
def k_bag_part_push(params: wp.array(dtype=F), rows: wp.array(dtype=wp.int32), row_part: wp.array(dtype=wp.int32),
                    src: wp.array(dtype=V3), part_chunk: wp.array(dtype=wp.int32), x: wp.array(dtype=V3), base: int,
                    out: wp.array(dtype=M4), angles: wp.array(dtype=F), radii: wp.array2d(dtype=F),
                    levels: wp.array(dtype=F), bag_c: wp.array(dtype=V3), bag_rot: wp.array(dtype=M3), top: F, wall: F, clear: F, push: wp.array(dtype=V3)):
    """eai_cloth_runtime.display_part_bag: one opaque prim splat's radial move back to its part's vertex side of the
    bag wall (k_tube_shift then takes each part's largest)."""
    centre = bag_c[0]  # the hamper as it stands now (GpuGarment.stage_props)
    yaw = bag_rot[0]  # the bag frame's rotation (ecr.display_hamper `rotation`)
    j = wp.tid()
    push[j] = V3()
    if params[0] != F(0.0):
        return
    k = row_part[j]
    lr = _bag_local(x[part_chunk[k]], centre, yaw)
    if lr[2] > top or lr[2] < levels[0]:
        return
    lp = _bag_local(row_place(out[base + k], src[rows[j]]), centre, yaw)
    if lp[2] > top or lp[2] < levels[0]:
        return
    dr = _bag_offset(lr, angles, radii, levels)
    dp = _bag_offset(lp, angles, radii, levels)
    target = -clear
    if dr >= wall:  # the vertex beyond the wall: fabric over the rim or outside; a vertex within the wall band is
        # cloth pressed on the inner surface, which belongs inside
        target = clear
        if dp >= clear:
            return
    elif dp <= -clear:
        return
    r = wp.sqrt(lp[0] * lp[0] + lp[1] * lp[1])
    if r < F(1e-9):
        return
    g = (target - dp) / r
    push[j] = yaw @ V3(lp[0] * g, lp[1] * g, F(0.0))


@wp.kernel
def k_hand_part_push(rows: wp.array(dtype=wp.int32), row_part: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                     base: int, out: wp.array(dtype=M4), n_hulls: int, centres_h: wp.array(dtype=V3),
                     radii: wp.array(dtype=F), hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4),
                     clear: F, push: wp.array(dtype=V3)):
    """eai_cloth_runtime.display_part_hands: one opaque prim splat's move out of the hands' hulls (through each hull's
    shallowest face, the largest; k_tube_shift then takes each part's largest)."""
    j = wp.tid()
    k = row_part[j]
    p = row_place(out[base + k], src[rows[j]])
    best = V3()
    best_size = F(0.0)
    for h in range(n_hulls):
        if wp.length(p - centres_h[h]) >= radii[h] + clear:
            continue
        dmax = F(-1e30)
        nb = V3()
        for i in range(hull_planes[h], hull_planes[h + 1]):
            pl = planes[i]
            d = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3]
            if d > dmax:
                dmax = d
                nb = V3(pl[0], pl[1], pl[2])
        depth = clear - dmax
        if depth > F(0.0):
            move = nb * depth
            size = wp.dot(move, move)
            if size > best_size:
                best_size = size
                best = move
    push[j] = best


@wp.func
def _hull_dmax(p: V3, h: int, hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4)):
    """Largest plane value n.x + b of point p over hull h's planes (<= 0 inside)."""
    dmax = F(-1e30)
    for i in range(hull_planes[h], hull_planes[h + 1]):
        pl = planes[i]
        dmax = wp.max(dmax, pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3])
    return dmax


@wp.func
def _in_hulls(p: V3, n_hulls: int, centres_h: wp.array(dtype=V3), radii: wp.array(dtype=F),
              hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4), clear: F):
    """eai_cloth_runtime.inside_hulls of one point. Each hull's plane loop is its own function: with that loop nested
    in the hull loop, warp reported points outside every hull as inside (each hull alone agreed with numpy)."""
    inside = int(0)
    for h in range(n_hulls):
        if wp.length(p - centres_h[h]) < radii[h] + clear:
            if _hull_dmax(p, h, hull_planes, planes) < clear:
                inside = 1
    return inside != 0


@wp.func
def _out_of_hulls(p: V3, n_hulls: int, centres_h: wp.array(dtype=V3), radii: wp.array(dtype=F),
                  hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4), clear: F):
    """display_part_hands of one point: its largest move out of a hull through the shallowest face."""
    best = V3()
    best_size = F(0.0)
    for h in range(n_hulls):
        if wp.length(p - centres_h[h]) < radii[h] + clear:
            move = _hull_exit(p, h, hull_planes, planes, clear)
            size = wp.dot(move, move)
            if size > best_size:
                best_size = size
                best = move
    return best


@wp.func
def _hull_exit(p: V3, h: int, hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4), clear: F):
    dmax = F(-1e30)
    nb = V3()
    for i in range(hull_planes[h], hull_planes[h + 1]):
        pl = planes[i]
        d = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3]
        if d > dmax:
            dmax = d
            nb = V3(pl[0], pl[1], pl[2])
    depth = clear - dmax
    move = V3()
    if depth > F(0.0):
        move = nb * depth
    return move


@wp.func
def _in_near_tubes(p: V3, mask: wp.int64, tube_a: wp.array(dtype=V3), tube_b: wp.array(dtype=V3),
                   tube_r: wp.array(dtype=F)):
    """1 when `p` is inside one of the tubes in `mask` (k_tube_near's bits), else 0."""
    hit = int(0)
    for t in range(tube_r.shape[0]):
        if (mask & (wp.int64(1) << wp.int64(t))) != wp.int64(0):
            if _in_tube(p, tube_a[t], tube_b[t], tube_r[t]):
                hit = 1
    return hit


@wp.kernel
def k_rows_in_hulls(rows: wp.array(dtype=wp.int32), row_part: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                    base: int, out: wp.array(dtype=M4), n_hulls: int, centres_h: wp.array(dtype=V3),
                    radii: wp.array(dtype=F), hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4),
                    clear: F, near: wp.array(dtype=wp.int64), tube_a: wp.array(dtype=V3), tube_b: wp.array(dtype=V3),
                    tube_r: wp.array(dtype=F), flag: wp.array(dtype=wp.int32)):
    """Per opaque prim splat: inside a robot hull or a tube (display_part_shrink's test), one thread each."""
    j = wp.tid()
    p = row_place(out[base + row_part[j]], src[rows[j]])
    flag[j] = int(_in_hulls(p, n_hulls, centres_h, radii, hull_planes, planes, clear)) | _in_near_tubes(
        p, near[row_part[j]], tube_a, tube_b, tube_r)


@wp.kernel
def k_hand_part_shrink(rows_start: wp.array(dtype=wp.int32), rows: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                       flag: wp.array(dtype=wp.int32), part_chunk: wp.array(dtype=wp.int32),
                       part_face: wp.array(dtype=wp.vec3i), part_fbary: wp.array(dtype=V3), x: wp.array(dtype=V3),
                       base: int, out: wp.array(dtype=M4), n_hulls: int, centres_h: wp.array(dtype=V3),
                       radii: wp.array(dtype=F), hull_planes: wp.array(dtype=wp.int32), planes: wp.array(dtype=V4),
                       clear: F, push_clear: F, scales: wp.array(dtype=F), near: wp.array(dtype=wp.int64),
                       tube_a: wp.array(dtype=V3), tube_b: wp.array(dtype=V3), tube_r: wp.array(dtype=F)):
    """eai_cloth_runtime.display_part_shrink: a prim with an opaque splat still in a robot hull or a tube scaled about
    its cloth foot to the largest trial scale that takes them all out (else the least)."""
    k = wp.tid()
    M = out[base + k]
    hit = int(0)
    for j in range(rows_start[k], rows_start[k + 1]):
        hit = hit | flag[j]  # k_rows_in_hulls
    if hit == 0:
        return
    foot = x[part_chunk[k]]
    f = part_face[k]
    if f[0] >= 0:  # LiveGarmentSplats.part_feet: its cell's binding point
        w = part_fbary[k]
        foot = w[0] * x[f[0]] + w[1] * x[f[1]] + w[2] * x[f[2]]
    moved = foot + _out_of_hulls(foot, n_hulls, centres_h, radii, hull_planes, planes, push_clear)  # a foot in a hull
    if _in_near_tubes(moved, near[k], tube_a, tube_b, tube_r) == 0:  # leaves it, unless into a tube
        foot = moved
    scale = scales[scales.shape[0] - 1]
    found = int(0)
    for si in range(scales.shape[0]):
        if found == 0:
            s = scales[si]
            ok = int(1)
            for j in range(rows_start[k], rows_start[k + 1]):
                if ok == 1:
                    q = foot + s * (row_place(M, src[rows[j]]) - foot)
                    if _in_hulls(q, n_hulls, centres_h, radii, hull_planes, planes, clear):
                        ok = 0
                    elif _in_near_tubes(q, near[k], tube_a, tube_b, tube_r) == 1:
                        ok = 0
            if ok == 1:
                scale = s
                found = 1
    t = foot + scale * (V3(M[3, 0], M[3, 1], M[3, 2]) - foot)
    out[base + k] = M4(M[0, 0] * scale, M[0, 1] * scale, M[0, 2] * scale, M[0, 3],
                       M[1, 0] * scale, M[1, 1] * scale, M[1, 2] * scale, M[1, 3],
                       M[2, 0] * scale, M[2, 1] * scale, M[2, 2] * scale, M[2, 3],
                       t[0], t[1], t[2], M[3, 3])


@wp.kernel
def k_tube_part_shrink(rows_start: wp.array(dtype=wp.int32), rows: wp.array(dtype=wp.int32), src: wp.array(dtype=V3),
                       near: wp.array(dtype=wp.int64), part_chunk: wp.array(dtype=wp.int32),
                       part_face: wp.array(dtype=wp.vec3i), part_fbary: wp.array(dtype=V3), x: wp.array(dtype=V3),
                       base: int, out: wp.array(dtype=M4), tube_a: wp.array(dtype=V3), tube_b: wp.array(dtype=V3),
                       tube_r: wp.array(dtype=F), scales: wp.array(dtype=F)):
    """eai_cloth_runtime.display_part_shrink without robot hulls: a prim with an opaque splat still in a tube scaled
    about its cloth foot to the largest trial scale that takes them all out (else the least). One thread per prim;
    `near`: k_tube_near's tubes."""
    k = wp.tid()
    mask = near[k]
    if mask == wp.int64(0):
        return
    M = out[base + k]
    hit = int(0)
    for j in range(rows_start[k], rows_start[k + 1]):
        p = row_place(M, src[rows[j]])
        for t in range(tube_r.shape[0]):
            if (mask & (wp.int64(1) << wp.int64(t))) != wp.int64(0):
                if _in_tube(p, tube_a[t], tube_b[t], tube_r[t]):
                    hit = 1
    if hit == 0:
        return
    foot = x[part_chunk[k]]
    f = part_face[k]
    if f[0] >= 0:  # LiveGarmentSplats.part_feet: its cell's binding point
        w = part_fbary[k]
        foot = w[0] * x[f[0]] + w[1] * x[f[1]] + w[2] * x[f[2]]
    scale = scales[scales.shape[0] - 1]
    found = int(0)
    for si in range(scales.shape[0]):
        if found == 0:
            s = scales[si]
            ok = int(1)
            for j in range(rows_start[k], rows_start[k + 1]):
                if ok == 1:
                    q = foot + s * (row_place(M, src[rows[j]]) - foot)
                    for t in range(tube_r.shape[0]):
                        if (mask & (wp.int64(1) << wp.int64(t))) != wp.int64(0):
                            if _in_tube(q, tube_a[t], tube_b[t], tube_r[t]):
                                ok = 0
            if ok == 1:
                scale = s
                found = 1
    t_ = foot + scale * (V3(M[3, 0], M[3, 1], M[3, 2]) - foot)
    out[base + k] = M4(M[0, 0] * scale, M[0, 1] * scale, M[0, 2] * scale, M[0, 3],
                       M[1, 0] * scale, M[1, 1] * scale, M[1, 2] * scale, M[1, 3],
                       M[2, 0] * scale, M[2, 1] * scale, M[2, 2] * scale, M[2, 3],
                       t_[0], t_[1], t_[2], M[3, 3])


# -------------------------------------------------------------------------------------------------------------- host
def _csr(groups, n):
    start = np.zeros(n+1, np.int32)
    flat = []
    for i in range(n):
        g = groups.get(i, ())
        flat.extend(int(x) for x in g)
        start[i+1] = len(flat)
    return start, np.asarray(flat, np.int32)


class GpuHands:
    """Both hands' hulls (eai_route_walk_render.HandHulls, one per hand, in order) as flat device arrays."""

    def __init__(self, hands, device, offsets=()):
        """`offsets`: plane offsets (m) whose grown hulls {x: n.x + b < offset} get a bounding radius about the hull
        centre (exact: the vertices of the halfspace intersection), for the kernels' per-point culls."""
        from scipy.spatial import HalfspaceIntersection
        d = device
        bodies = sorted({b for h in hands for b, *_ in h.hulls})
        self.bodies = np.asarray(bodies, np.int64)
        slot = {b: i for i, b in enumerate(bodies)}
        hull_body, plane_local, plane_hull, hull_planes, hull_hand, grown = [], [], [], [0], [], {}
        centre_local, radii, vert_local, vert_hull, hull_verts, hand_hulls = [], [], [], [], [0], [0]
        for h in hands:
            for (body, eq, centre, radius), (vbody, v) in zip(h.hulls, h.vertices):
                assert vbody == body
                k = len(hull_body)
                hull_body.append(slot[body])
                hull_hand.append(len(hand_hulls)-1)
                plane_local.append(np.asarray(eq, float))
                plane_hull.extend([k]*len(eq))
                hull_planes.append(hull_planes[-1]+len(eq))
                centre_local.append(np.asarray(centre, float))
                radii.append(float(radius))
                for o in offsets:
                    shifted = np.asarray(eq, float).copy()
                    shifted[:, 3] -= o
                    hs = HalfspaceIntersection(shifted, np.asarray(centre, float))
                    grown.setdefault(o, []).append(float(np.linalg.norm(hs.intersections-np.asarray(centre, float),
                                                                         axis=1).max())*(1+1e-9)+1e-9)
                vert_local.append(np.asarray(v, float))
                vert_hull.extend([k]*len(v))
                hull_verts.append(hull_verts[-1]+len(v))
            hand_hulls.append(len(hull_body))
        self.n_hands = len(hands)
        arr = lambda a, t: wp.array(np.asarray(a), dtype=t, device=d)
        self.hull_body = arr(np.asarray(hull_body, np.int32), wp.int32)
        self.hull_hand = arr(np.asarray(hull_hand, np.int32), wp.int32)
        self.n_hulls = len(hull_body)
        self.plane_local = arr(np.vstack(plane_local), V4)
        self.plane_hull = arr(np.asarray(plane_hull, np.int32), wp.int32)
        self.hull_planes = arr(np.asarray(hull_planes, np.int32), wp.int32)
        self.centre_local = arr(np.asarray(centre_local), V3)
        self.radii = arr(np.asarray(radii), F)
        self.grown = {o: arr(np.asarray(r), F) for o, r in grown.items()}
        self.vert_local = arr(np.vstack(vert_local), V3)
        self.vert_hull = arr(np.asarray(vert_hull, np.int32), wp.int32)
        self.hull_verts = arr(np.asarray(hull_verts, np.int32), wp.int32)
        self.hand_hulls = arr(np.asarray(hand_hulls, np.int32), wp.int32)
        self.poses_p = wp.zeros(len(bodies), dtype=V3, device=d)
        self.poses_q = wp.zeros(len(bodies), dtype=V4, device=d)
        self.planes = wp.zeros(len(plane_hull), dtype=V4, device=d)
        self.planes32 = wp.zeros(len(plane_hull), dtype=wp.vec4f, device=d)
        self.verts = wp.zeros(len(vert_hull), dtype=V3, device=d)
        self.verts32 = wp.zeros(len(vert_hull), dtype=wp.vec3f, device=d)
        self.centres = wp.zeros(len(hull_body), dtype=V3, device=d)
        self.palms = wp.zeros(self.n_hands, dtype=V3, device=d)
        self.host_p = wp.zeros(len(bodies), dtype=V3, device='cpu', pinned=True)
        self.host_q = wp.zeros(len(bodies), dtype=V4, device='cpu', pinned=True)

    def stage(self, body_q):
        q = np.asarray(body_q, float)[self.bodies]
        self.host_p.numpy()[:] = q[:, :3]
        self.host_q.numpy()[:] = q[:, 3:7]
        wp.copy(self.poses_p, self.host_p)
        wp.copy(self.poses_q, self.host_q)

    def launch(self, device):
        wp.launch(k_hands, self.planes.shape[0], inputs=[self.poses_p, self.poses_q, self.plane_hull, self.hull_body,
                                                         self.plane_local, self.planes, self.planes32], device=device)
        wp.launch(k_hand_points, self.verts.shape[0], inputs=[self.poses_p, self.poses_q, self.vert_hull,
                                                              self.hull_body, self.vert_local, self.verts, self.verts32],
                  device=device)
        wp.launch(k_hull_centres, self.centres.shape[0], inputs=[self.poses_p, self.poses_q, self.hull_body,
                                                                 self.centre_local, self.centres], device=device)
        wp.launch(k_palms, self.n_hands, inputs=[self.hand_hulls, self.centres, self.palms], device=device)


class GpuGarment:
    """One LiveGarmentSplats on the GPU: constants, buffers and its kernel sequence."""

    def __init__(self, live, device, out, base):
        from eai_route_walk_render import (DENT_CELL_CLEARANCE_M, DENT_CELL_REACH_M, DENT_CELL_SPREAD_M,
                                           DENT_RAMP_FRAMES)
        from scipy.ndimage import _filters
        d = self.device = device
        g, fb = live.g, live.g.fold_binding
        rd = fb.relative_display
        assert fb is not None and rd is not None and g.collar_binding is None and fb.hook is not None
        self.affine = float(g.cfg.get('section_affine_blend', 0.))
        assert self.affine > 0, 'only the affine section fit is ported'
        self.live, self.out, self.base = live, out, base
        arr = lambda a, t: wp.array(np.ascontiguousarray(a), dtype=t, device=d)
        c = live.coarse
        n_v, N, S = len(live.x0), len(g.binding_v), len(g.section_z)
        self.n_v, self.N, self.S, self.M = n_v, N, S, len(g.positions0)
        self.K, self.ring = len(fb.z), 24
        assert N == self.K*self.ring
        self.faces = arr(np.asarray(c.faces, np.int32), wp.vec3i)
        self.tri = arr(np.asarray(c.triangle, np.int32), wp.int32)
        self.weights = arr(np.asarray(c.weights, float), V3)
        self.offset = arr(np.asarray(c.offset, float), F)
        self.anchor = arr(np.asarray(live.anchor, float), V3)
        self.anchor0 = np.asarray(live.anchor, float)  # HB_TOP_ANCHOR_RIGID turns it with the top
        self.R, self.T = M3(*np.asarray(live.R, float).ravel()), V3(*np.asarray(live.T, float))
        self.vw = arr(np.asarray(g.section_vertex_weights, float), F)
        self.rest_rel = arr(np.asarray(g.section_rest_relative, float), V3)
        self.inv_cov = arr(np.asarray(g.section_inv_cov, float), M3)
        self.rd_rel = arr(np.asarray(rd.rel, float), V3)
        self.rd_inverse = arr(np.asarray(rd.inverse, float), M3)
        self.reg = float(g.section_regularizer)
        self.gw = arr(np.asarray(g.section_gaussian_weights, float), F)
        self.pos0 = arr(np.asarray(g.positions0, float), V3)
        self.rest_c = arr(np.asarray(g.section_rest_centers, float), V3)
        self.cov0 = arr(np.asarray(g.cov0, float), M3)
        self.rd_c = arr(np.asarray(rd.centers, float), V3)
        self.z = arr(np.asarray(fb.z, float), F)
        self.cosw = arr(np.asarray(fb.cos, float), F)
        weights = _filters._gaussian_kernel1d(.65, 0, int(4.*.65+.5))[::-1]
        radius = len(weights)//2
        self.gauss = arr(np.asarray(weights[radius:], float), F)
        self.sample_z = arr(np.asarray(fb.sample_z, float), F)
        self.relative = arr(np.asarray(fb.relative, float), V3)
        self.orig_cov = arr(np.asarray(fb.original_cov, float), M3)
        self.fold_w = arr(np.asarray(fb.weight, float), F)
        self.target = arr(np.asarray(rd.target, float), V3)
        self.target_cov = arr(np.asarray(rd.target_cov, float), M3)
        self.crown_w = arr(np.asarray(rd.crown, float), F)
        ref = np.asarray(rd.reference, float)[rd.ids]
        self.crown = arr(np.asarray(rd.ids, np.int32), wp.int32)
        self.crown_ref = arr(ref, V3)
        self.crown_rc = V3(*ref.mean(0))
        hook = fb.hook
        self.hook_start, self.hook_end = V3(*np.asarray(hook['start'], float)), V3(*np.asarray(hook['end'], float))
        self.hook_radius = float(hook['radius_m'])
        # chunks
        self.mstart, self.members = _csr({v: live.members[v] for v in live.chunks}, n_v)
        self.mstart, self.members = arr(self.mstart, wp.int32), arr(self.members, wp.int32)
        self.src = arr(np.asarray(live.src, float), V3)
        ms = self.mstart.numpy()
        blocks = [(v, lo, min(lo+CHUNK_BLOCK, ms[v+1])) for v in range(n_v) for lo in range(ms[v], ms[v+1], CHUNK_BLOCK)]
        self.n_blocks = len(blocks)
        self.bstart = arr(np.searchsorted([bl[0] for bl in blocks], np.arange(n_v+1)).astype(np.int32), wp.int32)
        self.blk_chunk = arr(np.asarray([bl[0] for bl in blocks], np.int32), wp.int32)
        self.blk_lo = arr(np.asarray([bl[1] for bl in blocks], np.int32), wp.int32)
        self.blk_hi = arr(np.asarray([bl[2] for bl in blocks], np.int32), wp.int32)
        self.part_mean = wp.zeros(len(blocks), dtype=V3, device=d)
        self.part_cross = wp.zeros(len(blocks), dtype=M3, device=d)
        self.c_dst = wp.zeros(n_v, dtype=V3, device=d)
        self.c_src = arr(np.asarray(live.c_src, float), V3)
        self.fit_inv = arr(np.asarray(live.fit_inv, float), M3)  # the affine chunk fit (eai_robot_camera_live.CHUNK_FIT)
        mode_, reg_, (lo_, hi_) = live.chunk_fit
        self.fit_args = [int(mode_ == 'affine'), F(reg_), F(lo_), F(hi_)]
        # fit cells (eai_route_walk_render.cell_fits): every prim a cell with its own fit, pulled towards its chunk's
        from eai_route_walk_render import CELL_FIT_PRIOR_M2
        n_p = len(live.parts)
        order = np.argsort(live.part_of, kind='stable')
        self.pstart = arr(np.searchsorted(live.part_of[order], np.arange(n_p+1)).astype(np.int32), wp.int32)
        self.pmembers = arr(order.astype(np.int32), wp.int32)
        self.p_c_src = arr(np.asarray(live.part_c_src, float), V3)
        self.p_fit_inv = arr(np.asarray(live.part_fit_inv, float), M3)
        self.prior = F(CELL_FIT_PRIOR_M2)
        self.prot, self.pshift = wp.zeros(n_p, dtype=M3, device=d), wp.zeros(n_p, dtype=V3, device=d)
        cw_ = live.hook_cap_weights()  # HB_HOOK_CAP (default off): per cell weight, None when off
        self.cap_on = cw_ is not None
        if self.cap_on:
            sel_ = np.flatnonzero(cw_ > 0)
            self.cap_parts = wp.array(sel_.astype(np.int32), dtype=wp.int32, device=d)
            self.cap_w = wp.array(np.asarray(cw_[sel_], float), dtype=F, device=d)
            self.cap_state = wp.zeros(4, dtype=F, device=d)
            self.host_cap = wp.zeros(4, dtype=F, device='cpu', pinned=True)
        # dent
        self.dent = live.dent is not None
        cells, parts_cell = [], []
        if self.dent:
            min_op = live.dent['min_opacity']
            self.min_scale = float(live.dent['min_scale'])
            self.clearance = float(max(live.dent['clearance'], DENT_CELL_CLEARANCE_M))
            self.reach_m, self.spread_m = float(DENT_CELL_REACH_M), float(DENT_CELL_SPREAD_M)
            self.fp_reach = float(live.footprint_reach)
            self.ramp = 1./(DENT_RAMP_FRAMES+1)
            opaque = {v: live.members[v][live.weight[live.members[v]] >= min_op] for v in live.chunks}
            self.ostart, self.opaque = _csr(opaque, n_v)
            self.o_part = arr(np.asarray(live.part_of)[self.opaque].astype(np.int32), wp.int32)  # their fit cells
            self.has_opaque = arr(np.diff(self.ostart) > 0, wp.int32)
            self.o_chunk = arr(np.repeat(np.arange(n_v), np.diff(self.ostart)).astype(np.int32), wp.int32)
            os_ = self.ostart
            oblocks = [(v, lo, min(lo+CHUNK_BLOCK, os_[v+1])) for v in range(n_v) for lo in range(os_[v], os_[v+1], CHUNK_BLOCK)]
            self.n_oblocks = len(oblocks)
            self.obstart = arr(np.searchsorted([bl[0] for bl in oblocks], np.arange(n_v+1)).astype(np.int32), wp.int32)
            self.oblk_chunk = arr(np.asarray([bl[0] for bl in oblocks], np.int32), wp.int32)
            self.oblk_lo = arr(np.asarray([bl[1] for bl in oblocks], np.int32), wp.int32)
            self.oblk_hi = arr(np.asarray([bl[2] for bl in oblocks], np.int32), wp.int32)
            self.ostart, self.opaque = arr(self.ostart, wp.int32), arr(self.opaque, wp.int32)
            self.placed = wp.zeros(self.opaque.shape[0], dtype=V3, device=d)
            self.opart = wp.zeros(len(oblocks), dtype=V3, device=d)
            self.opart_r = wp.zeros(len(oblocks), dtype=F, device=d)
            cell_index = {}
            for v in live.chunks:
                for i_, (rows, tri, bary) in enumerate(live.cells.get(v, [])):
                    idx = live.members[v][rows]
                    cell_index[(v, i_)] = len(cells)
                    cells.append((v, idx[live.weight[idx] >= min_op], np.asarray(c.faces)[tri], bary))
            self.n_cells = len(cells)
            self.cell_chunk = arr(np.asarray([cl[0] for cl in cells], np.int32), wp.int32)
            part_of_cell = {(v, i_): k for k, (v, i_) in enumerate(live.parts)}
            self.cell_part = arr(np.asarray([part_of_cell[key] for key in sorted(cell_index, key=cell_index.get)],
                                            np.int32), wp.int32)
            self.cstart, self.cell_opaque = _csr({i: cl[1] for i, cl in enumerate(cells)}, len(cells))
            self.p_cell = arr(np.repeat(np.arange(len(cells)), np.diff(self.cstart)).astype(np.int32), wp.int32)
            self.cstart, self.cell_opaque = arr(self.cstart, wp.int32), arr(self.cell_opaque, wp.int32)
            self.cell_face = arr(np.asarray([cl[2] for cl in cells], np.int32), wp.vec3i)
            self.cell_bary = arr(np.asarray([cl[3] for cl in cells], float), V3)
            self.n0 = arr(np.asarray(live.n0, float), V3)
            self.reach = arr(np.asarray(live.reach, float), F)
            press = np.ones(len(cells))
            for (v, i_), k in cell_index.items():
                press[k] = live.press[v][i_]
            self.press = arr(press, F)
            z = lambda t, n=len(cells): wp.zeros(n, dtype=t, device=d)
            self.near, self.hit = wp.zeros(n_v, dtype=wp.int32, device=d), wp.zeros(n_v, dtype=wp.int32, device=d)
            self.o_centre, self.o_reach = wp.zeros(n_v, dtype=V3, device=d), wp.zeros(n_v, dtype=F, device=d)
            self.active, self.foot0, self.normal, self.ccentre = z(wp.int32), z(V3), z(V3), z(V3)
            self.creach, self.fmean, self.up, self.extent = z(F), z(V3), z(V3), z(F)
            self.need, self.gap, self.far, self.want_fp = z(F), z(F), z(F), z(wp.int32)
            parts_cell = [cell_index[(v, i_)] if i_ is not None else -1 for v, i_ in live.parts]
        else:
            parts_cell = [-1]*len(live.parts)
            self.n0 = wp.zeros(n_v, dtype=V3, device=d)
            self.press = wp.zeros(1, dtype=F, device=d)
            self.cell_face = wp.zeros(1, dtype=wp.vec3i, device=d)
            self.cell_bary = wp.zeros(1, dtype=V3, device=d)
        self.part_chunk = arr(np.asarray([v for v, _ in live.parts], np.int32), wp.int32)
        self.part_cell = arr(np.asarray(parts_cell, np.int32), wp.int32)
        self.n_parts = len(live.parts)
        # per frame buffers
        self.x = wp.zeros(n_v, dtype=V3, device=d)
        self.params = wp.zeros(3, dtype=F, device=d)
        self.host_x = wp.zeros(n_v, dtype=V3, device='cpu', pinned=True)
        self.host_params = wp.zeros(3, dtype=F, device='cpu', pinned=True)
        self.v = wp.zeros(N, dtype=V3, device=d)
        self.n_blk = (N+SECTION_BLOCK-1)//SECTION_BLOCK
        self.part_c = wp.zeros((S, self.n_blk), dtype=V3, device=d)
        self.part_h = wp.zeros((S, self.n_blk), dtype=M3, device=d)
        self.part_r = wp.zeros((S, self.n_blk), dtype=M3, device=d)
        self.centers, self.r_sec, self.rd_sec = (wp.zeros(S, dtype=V3, device=d), wp.zeros(S, dtype=M3, device=d),
                                                 wp.zeros(S, dtype=M3, device=d))
        K = self.K
        zz = lambda n, t: wp.zeros(max(n, 1), dtype=t, device=d)
        self.fold = dict(centers=zz(K, V3), smooth=zz(K, V3), slope_s=zz(K, V3), cp=zz(K, F), dp=zz(K, V3),
                         quats=zz(K, V4), rv=zz(K-1, V3), rates=zz(K-1, V3), A=zz(K-1, M3), Ai=zz(K-1, M3),
                         b0=zz(K-2, V3), Dinv=zz(K-2, M3), fac=zz(K-2, M3), rhs=zz(K-2, V3), new=zz(K-2, V3),
                         rvdot=zz(K-1, V3), first=zz(1, V3), done=zz(1, wp.int32))
        self.curve_c = wp.zeros((K-1, 4), dtype=V3, device=d)
        self.rv_c = wp.zeros((K-1, 4), dtype=V3, device=d)
        self.misc_m, self.misc_v, self.misc_f = zz(1, M3), zz(1, V3), zz(1, F)
        self.dst = wp.zeros(self.M, dtype=V3, device=d)
        # SurfaceFit (eai_route_walk_render): the bound splats moved onto the cloth
        fit = live.fit
        self.fit_on = fit.iterations > 0
        self.v_cloth = wp.zeros(N, dtype=V3, device=d)
        self.fit_corners = arr(fit.corners, wp.vec3i)
        self.fit_bary = arr(fit.bary, V3)
        self.fit_local = arr(np.asarray(g.local, float), V3)
        self.fit_indptr = arr(fit.gather.indptr.astype(np.int32), wp.int32)
        self.fit_indices = arr(fit.gather.indices.astype(np.int32), wp.int32)
        self.fit_weights = arr(fit.gather.data.astype(float), F)
        self.fit_smooth = arr(fit.smooth, F)
        self.fit_top = arr(fit.top, F)
        self.fit_delta, self.fit_dv, self.fit_ds = (wp.zeros(self.M, dtype=V3, device=d), wp.zeros(N, dtype=V3, device=d),
                                                    wp.zeros(N, dtype=V3, device=d))
        import eai_cloth_runtime as ecr_
        self.column_on = fit.tubes is not None  # the splats pressed against the stand's tubes (SurfaceFit.tubes)
        if self.column_on:
            self.col_a, self.col_b = arr(np.asarray(fit.tubes[0], float), V3), arr(np.asarray(fit.tubes[1], float), V3)
            self.col_r = arr(np.asarray(fit.tubes[2], float), F)
            self.col_clear, self.col_steps = F(ecr_.DISPLAY_COLUMN_CLEAR_M), int(ecr_.DISPLAY_COLUMN_STEPS)
            self.col_bisect = int(ecr_.DISPLAY_COLUMN_BISECT)
        self.side_on = getattr(fit, 'bag_side', None) is not None
        if self.side_on:
            bag = fit.bag_side
            self.bag_c, self.bag_rot = arr([bag['centre']], V3), arr([bag['rotation']], M3)  # stage_props
            self.side_args = (arr(np.asarray(bag['angles'], float), F), arr(np.asarray(bag['radii'], float), F),
                              arr(np.asarray(bag['levels'], float), F), self.bag_c, self.bag_rot, F(bag['top']),
                              F(bag['wall']))
            self.side_clear = F(ecr_.DISPLAY_COLUMN_CLEAR_M)
        self.bag_on = self.column_on and fit.bag is not None
        if self.bag_on:
            bag = fit.bag
            if not self.side_on:
                self.bag_c, self.bag_rot = arr([bag['centre']], V3), arr([bag['rotation']], M3)
            self.bag_args = (arr(np.asarray(bag['angles'], float), F), arr(np.asarray(bag['radii'], float), F),
                             arr(np.asarray(bag['levels'], float), F), self.bag_c, self.bag_rot, F(bag['top']),
                             F(bag['wall']))
        self.rot, self.shift = wp.zeros(n_v, dtype=M3, device=d), wp.zeros(n_v, dtype=V3, device=d)
        # the prims kept off the stand's tubes (LiveGarmentSplats.tube_rows / tube_part, ecr.display_part_shift)
        import eai_cloth_runtime as ecr
        self.tube_start = arr(np.searchsorted(live.tube_part, np.arange(len(live.parts)+1)).astype(np.int32), wp.int32)
        self.tube_rows = arr(np.asarray(live.tube_rows, np.int32), wp.int32)
        self.sigma = arr(np.asarray(live.sigma, float), F)
        self.tube_a, self.tube_b = arr(np.asarray(live.tubes[0], float), V3), arr(np.asarray(live.tubes[1], float), V3)
        self.tube_r = arr(np.asarray(live.tubes[2], float), F)
        self.tube_rounds, self.tube_min_size = int(ecr.DISPLAY_SHIFT_ROUNDS), F(ecr.DISPLAY_SHIFT_MIN_M**2)
        self.prop_cycles = int(ecr.DISPLAY_PROP_CYCLES)
        src_np, start_np = np.asarray(live.src, float), np.searchsorted(live.tube_part, np.arange(len(live.parts)+1))
        centre_np, reach_np = np.zeros((len(live.parts), 3)), np.zeros(len(live.parts))
        for k_ in range(len(live.parts)):
            pts_ = src_np[live.tube_rows[start_np[k_]:start_np[k_+1]]]
            if len(pts_):
                centre_np[k_] = pts_.mean(0)
                reach_np[k_] = np.linalg.norm(pts_-centre_np[k_], axis=1).max()
        self.tube_centre, self.tube_reach = arr(centre_np, V3), arr(reach_np, F)
        self.tube_row_part = arr(np.asarray(live.tube_part, np.int32), wp.int32)
        assert len(live.tubes[2]) <= 64, 'k_tube_near keeps the near tubes as int64 bits'
        self.tube_near = wp.zeros(len(live.parts), dtype=wp.int64, device=d)  # 16 stand tubes + 26 hamper frames
        self.tube_push = wp.zeros(len(live.tube_rows), dtype=V3, device=d)
        self.bag_push = wp.zeros(len(live.tube_rows), dtype=V3, device=d)  # ecr.display_part_bag
        self.hand_push = wp.zeros(len(live.tube_rows), dtype=V3, device=d)  # ecr.display_part_hands
        self.hand_rounds, self.hand_clear = int(ecr.DISPLAY_HAND_ROUNDS), F(ecr.DISPLAY_HAND_CLEAR_M)
        self.shrink_scales = wp.array(np.asarray(ecr.DISPLAY_SHRINK_SCALES, float), dtype=F, device=d)
        self.shrink_test = F(ecr.DISPLAY_SHRINK_TEST_M)
        self.shrink_flag = wp.zeros(len(live.tube_rows), dtype=wp.int32, device=d)
        faces_, fbary_ = [], []  # per prim its cell's binding triangle and weights (LiveGarmentSplats.part_feet)
        for v, i_ in live.parts:
            _, tri_, bary_ = live.cells[v][i_]
            faces_.append(np.asarray(live.faces)[tri_] if tri_ is not None else (-1, -1, -1))
            fbary_.append(np.asarray(bary_, float) if tri_ is not None else np.zeros(3))
        self.part_face = wp.array(np.asarray(faces_, np.int32), dtype=wp.vec3i, device=d)
        self.part_fbary = wp.array(np.asarray(fbary_, float), dtype=V3, device=d)
        self.bag_near = wp.array(np.ones(len(live.parts), np.int64), dtype=wp.int64, device=d)  # every part

    def stage(self, x, t, free_at):
        """Host part of a frame: coarse positions and the three scalars (frozen, anchoring weight, hook contact on)."""
        from eai_route_walk_render import top_anchor_weight
        x = np.asarray(x, float)
        x = self.live.hook_lock(x, t, free_at)  # HB_HOOK_LOCK (default off)
        self.host_x.numpy()[:] = x
        if __import__('os').environ.get('HB_TOP_ANCHOR_RIGID'):  # default off
            from eai_route_walk_render import top_anchor_rigid, top_anchor_weight_moved
            rm_, _, res_ = top_anchor_rigid(x, self.live.x0, self.live.carriers)
            w_ = top_anchor_weight_moved(t, free_at, res_)
            if __import__("os").environ.get("HB_HOOK_LOCK_DEBUG"):
                print(f"anchor t={t:.2f} w={w_:.2f} res={res_*100:.1f} cm", flush=True)
            self.anchor.assign(self.anchor0@rm_.T)
        else:
            w_ = top_anchor_weight(t, free_at, x, self.live.x0, self.live.carriers)
        self.host_params.numpy()[:] = (1. if np.array_equal(x, self.live.x0) else 0., w_,
                                       1. if t < free_at else 0.)
        wp.copy(self.x, self.host_x)
        wp.copy(self.params, self.host_params)
        if self.cap_on:  # HB_HOOK_CAP
            cap_ = self.live.hook_cap(x, t, free_at)
            self.host_cap.numpy()[:] = (0., 0., 0., 0.) if cap_ is None else (cap_[0], *cap_[1])
            wp.copy(self.cap_state, self.host_cap)

    def _tube_rounds(self):
        d = self.device
        for _ in range(self.tube_rounds):
            wp.launch(k_tube_push, self.tube_rows.shape[0],
                      inputs=[self.tube_rows, self.tube_row_part, self.src, self.sigma, self.tube_a, self.tube_b,
                              self.tube_r, self.tube_near, self.base, self.out, self.tube_push], device=d)
            wp.launch(k_tube_shift, self.n_parts, inputs=[self.tube_start, self.tube_near, self.tube_push,
                                                          self.tube_min_size, self.base, self.out], device=d)

    def stage_props(self):
        """Host part of a frame: the tubes and the bag where the props stand now (LiveGarmentSplats.move_props)."""
        live = self.live
        self.tube_a.assign(np.asarray(live.tubes[0], float))
        self.tube_b.assign(np.asarray(live.tubes[1], float))
        if self.column_on:
            self.col_a.assign(np.asarray(live.fit.tubes[0], float))
            self.col_b.assign(np.asarray(live.fit.tubes[1], float))
        bag = live.fit.bag_side if self.side_on else live.fit.bag if self.bag_on else None
        if bag is not None:
            self.bag_c.assign(np.asarray([bag['centre']], float))
            self.bag_rot.assign(np.asarray([bag['rotation']], float))

    def launch(self, hands, body=None):
        d, f = self.device, self.fold
        wp.launch(k_fine, self.N, inputs=[self.x, self.faces, self.tri, self.weights, self.offset, self.anchor,
                                          self.params, self.R, self.T, self.v, self.v_cloth], device=d)
        nb_ = self.n_blk
        wp.launch(ks_centers, (self.S, nb_), inputs=[self.v, self.vw, self.N, self.params, self.part_c], device=d)
        wp.launch(ks_centers_sum, self.S, inputs=[nb_, self.params, self.part_c, self.centers], device=d)
        wp.launch(ks_h, (self.S, nb_), inputs=[self.v, self.vw, self.rest_rel, self.rd_rel, self.centers, self.N,
                                               self.params, self.part_h, self.part_r], device=d)
        wp.launch(ks_fit, self.S, inputs=[nb_, self.part_h, self.part_r, self.inv_cov, self.rd_inverse, self.reg,
                                          self.affine, self.params, self.r_sec, self.rd_sec], device=d)
        K, pr = self.K, self.params
        wp.launch(kf_rings, K, inputs=[self.v, self.ring, pr, f['centers']], device=d)
        wp.launch(kf_smooth, K, inputs=[f['centers'], self.gauss, K, pr, f['smooth']], device=d)
        wp.launch(kf_spline, 1, inputs=[self.z, f['smooth'], K, pr, f['cp'], f['dp'], f['slope_s']], device=d)
        wp.launch(kf_frames, K, inputs=[self.v, self.z, self.cosw, f['smooth'], f['slope_s'], K, self.ring, pr,
                                        self.curve_c, f['quats']], device=d)
        wp.launch(kf_rotvec, K-1, inputs=[self.z, f['quats'], pr, f['rv'], f['rates'], f['A'], f['Ai']], device=d)
        wp.launch(kf_factor, 1, inputs=[self.z, K, pr, f['rv'], f['rates'], f['A'], f['Ai'], f['b0'], f['Dinv'],
                                        f['fac'], f['first'], f['done']], device=d)
        for _ in range(10):  # RotationSpline.MAX_ITER; the remaining ones return at once after convergence
            wp.launch(kf_nonlinear, K-2, inputs=[K, f['done'], f['rv'], f['rates'], f['A'], f['b0'], f['rhs']], device=d)
            wp.launch(kf_eliminate, 1, inputs=[self.z, K, f['done'], f['A'], f['Dinv'], f['fac'], f['rhs'], f['new'],
                                               f['rates']], device=d)
        wp.launch(kf_rvdot, K-1, inputs=[pr, f['A'], f['rates'], f['rvdot']], device=d)
        wp.launch(kf_coeff, K-1, inputs=[self.z, K, pr, f['rv'], f['rates'], f['rvdot'], f['first'], self.rv_c],
                  device=d)
        wp.launch(kf_crown, 1, inputs=[self.v, self.ring, self.crown, self.crown_ref, self.crown_rc, self.hook_start,
                                       self.hook_end, pr, self.misc_m, self.misc_v, self.misc_f], device=d)
        wp.launch(k_splat, self.M, inputs=[self.params, self.S, self.K, self.gw, self.pos0, self.rest_c, self.cov0,
                                           self.centers, self.r_sec, self.rd_sec, self.rd_c, self.z, self.sample_z,
                                           self.relative, self.orig_cov, self.fold_w, self.curve_c, self.rv_c,
                                           f['quats'], self.target, self.target_cov, self.crown_w, self.crown_rc,
                                           self.misc_m, self.misc_v, self.misc_f, self.hook_start, self.hook_end,
                                           self.hook_radius, self.R, self.T, self.dst], device=d)
        if self.fit_on:
            wp.launch(k_fit_delta, self.M, inputs=[self.params, self.v_cloth, self.fit_corners, self.fit_local, self.R,
                                                   self.T, self.dst, self.fit_delta], device=d)
            wp.launch(k_fit_gather, self.N, inputs=[self.params, self.fit_indptr, self.fit_indices, self.fit_weights,
                                                    self.fit_delta, self.fit_dv], device=d)
            wp.launch(k_fit_smooth, self.N, inputs=[self.params, self.fit_smooth, self.N, self.fit_top, self.fit_dv,
                                                    self.fit_ds], device=d)
            wp.launch(k_fit_apply, self.M, inputs=[self.params, self.fit_corners, self.fit_bary, self.fit_ds, self.dst],
                      device=d)
        if self.column_on:  # SurfaceFit.apply's column press (ecr.display_tube_column)
            wp.launch(k_tube_column, self.M, inputs=[self.params, self.v_cloth, self.fit_corners, self.fit_bary,
                                                     self.fit_top, self.R, self.T, self.col_a, self.col_b, self.col_r,
                                                     self.col_clear, self.col_steps, self.col_bisect, self.dst], device=d)
        if self.bag_on:  # then ecr.display_bag_column
            b = self.bag_args
            wp.launch(k_bag_column, self.M, inputs=[self.params, self.v_cloth, self.fit_corners, self.fit_bary,
                                                    self.fit_top, self.R, self.T, *b, self.col_clear, self.col_steps,
                                                    self.col_bisect, self.dst], device=d)
        if self.side_on:  # then ecr.display_bag_side (SurfaceFit.apply's last step)
            wp.launch(k_bag_side, self.M, inputs=[self.params, self.v_cloth, self.fit_corners, self.fit_bary,
                                                  self.fit_top, self.R, self.T, *self.side_args, self.side_clear,
                                                  self.dst], device=d)
        wp.launch(kc_mean_part, self.n_blocks, inputs=[self.params, self.blk_lo, self.blk_hi, self.members, self.dst,
                                                       self.part_mean], device=d)
        wp.launch(kc_mean, self.n_v, inputs=[self.params, self.bstart, self.mstart, self.part_mean, self.c_dst], device=d)
        wp.launch(kc_cross_part, self.n_blocks, inputs=[self.params, self.blk_chunk, self.blk_lo, self.blk_hi,
                                                        self.members, self.src, self.c_src, self.dst, self.c_dst,
                                                        self.part_cross], device=d)
        wp.launch(kc_fit, self.n_v, inputs=[self.params, self.bstart, self.mstart, self.part_cross, self.c_src,
                                            self.c_dst, self.fit_inv, *self.fit_args, self.rot, self.shift], device=d)
        wp.launch(kp_fit, self.n_parts, inputs=[self.params, self.pstart, self.pmembers, self.src, self.dst, self.p_c_src,
                                                self.part_chunk, self.rot, self.p_fit_inv, *self.fit_args, self.prior,
                                                self.prot, self.pshift], device=d)
        if self.cap_on:  # HB_HOOK_CAP
            wp.launch(k_hook_cap, self.cap_parts.shape[0], inputs=[self.cap_parts, self.cap_w, self.cap_state,
                                                                   self.prot, self.pshift], device=d)
        if self.dent:
            hh = hands
            wp.launch(k_near, self.n_v, inputs=[hh.n_hands, hh.hand_hulls, hh.palms, hh.centres, hh.radii, self.rot,
                                                self.shift, self.c_src, self.reach, self.has_opaque, self.reach_m,
                                                self.near, self.hit], device=d)
            wp.launch(kc_place, self.opaque.shape[0], inputs=[self.o_chunk, self.o_part, self.opaque, self.near, self.src,
                                                              self.prot, self.pshift, self.placed], device=d)
            for stage in (0, 1):
                wp.launch(kc_sphere_part, self.n_oblocks, inputs=[self.near, self.oblk_chunk, self.oblk_lo, self.oblk_hi,
                                                                  self.placed, self.o_centre, self.opart, self.opart_r,
                                                                  stage], device=d)
                wp.launch(kc_sphere, self.n_v, inputs=[self.near, self.obstart, self.ostart, self.opart, self.opart_r,
                                                       self.o_centre, self.o_reach, stage], device=d)
            wp.launch(k_hit, (hh.n_hulls, self.opaque.shape[0]),
                      inputs=[self.near, self.o_chunk, self.placed, self.o_centre,
                              self.o_reach, hh.hull_hand, hh.hull_planes, hh.planes, hh.planes32, hh.centres,
                              hh.radii, hh.grown[self.reach_m], self.reach_m, self.hit], device=d)
            wp.launch(k_cell_prep, self.n_cells, inputs=[self.hit, self.cell_chunk, self.cell_part, self.cell_face,
                                                         self.cell_bary, self.cstart, self.cell_opaque, self.x, self.src,
                                                         self.prot, self.pshift, self.n0, self.active, self.foot0, self.normal,
                                                         self.ccentre, self.creach, self.fmean, self.up, self.extent,
                                                         self.need, self.gap, self.far], device=d)
            n_p = self.cell_opaque.shape[0]
            wp.launch(k_cell_column, (hh.n_hulls, n_p),
                      inputs=[self.active, self.p_cell, self.cell_opaque, self.cell_chunk, self.cell_part, self.near,
                              self.src, self.prot, self.pshift, self.foot0, self.normal, self.ccentre, self.creach,
                              hh.hull_hand,
                              hh.hull_planes, hh.planes, hh.centres, hh.radii, hh.grown[self.clearance],
                              hh.hull_verts, hh.verts, hh.verts32, self.clearance, self.fp_reach, self.need, self.far],
                      device=d)
            wp.launch(k_cell_decide, self.n_cells, inputs=[self.active, self.need, self.far, self.min_scale,
                                                           self.fp_reach, self.want_fp], device=d)
            wp.launch(k_cell_footprint, (hh.n_hulls, n_p),
                      inputs=[self.want_fp, self.p_cell, self.cell_opaque, self.cell_chunk, self.cell_part, self.near,
                              self.src, self.prot, self.pshift, self.foot0, self.normal, self.fmean, self.up, self.extent,
                              hh.hull_hand, hh.centres, hh.radii, hh.hull_verts, hh.verts, hh.verts32, self.reach_m,
                              self.spread_m, self.fp_reach, self.gap], device=d)
            wp.launch(k_press, self.n_cells, inputs=[self.active, self.want_fp, self.need, self.gap, self.min_scale,
                                                     self.spread_m, self.ramp, self.press], device=d)
        wp.launch(k_out, self.n_parts, inputs=[self.part_chunk, self.part_cell, self.base, self.prot, self.pshift,
                                               self.press, self.cell_face, self.cell_bary, self.x, self.n0, self.out],
                  device=d)
        # the prims kept off the stand's tubes (ecr.display_part_shift, DISPLAY_SHIFT_ROUNDS times)
        wp.launch(k_tube_near, self.n_parts, inputs=[self.tube_centre, self.tube_reach, self.tube_a, self.tube_b,
                                                     self.tube_r, self.base, self.out, self.tube_near], device=d)
        self._tube_rounds()
        for cycle in range(self.prop_cycles if self.side_on else 0):  # then off the bag wall (ecr.display_part_bag)
            if cycle:  # and again off the tubes, then the wall (LiveGarmentSplats.matrices)
                self._tube_rounds()
            wp.launch(k_bag_part_push, self.tube_rows.shape[0],
                      inputs=[self.params, self.tube_rows, self.tube_row_part, self.src, self.part_chunk, self.x,
                              self.base, self.out, *self.side_args, self.side_clear, self.bag_push], device=d)
            wp.launch(k_tube_shift, self.n_parts, inputs=[self.tube_start, self.bag_near, self.bag_push,
                                                          self.tube_min_size, self.base, self.out], device=d)
        push_hulls = body if body is not None else hands
        # then out of the robot's hulls, last (LiveGarmentSplats.matrices; ecr.display_part_hands, DISPLAY_HAND_ROUNDS
        # times), and the prims still in a hull or a tube shrunk onto their cloth foot (ecr.display_part_shrink)
        if push_hulls is not None:
            hands_ = push_hulls
            for _ in range(self.hand_rounds):
                wp.launch(k_hand_part_push, self.tube_rows.shape[0],
                          inputs=[self.tube_rows, self.tube_row_part, self.src, self.base, self.out, hands_.n_hulls,
                                  hands_.centres, hands_.radii, hands_.hull_planes, hands_.planes, self.hand_clear,
                                  self.hand_push], device=d)
                wp.launch(k_tube_shift, self.n_parts, inputs=[self.tube_start, self.bag_near, self.hand_push,
                                                              self.tube_min_size, self.base, self.out], device=d)
            wp.launch(k_rows_in_hulls, self.tube_rows.shape[0],
                      inputs=[self.tube_rows, self.tube_row_part, self.src, self.base, self.out, hands_.n_hulls,
                              hands_.centres, hands_.radii, hands_.hull_planes, hands_.planes, self.shrink_test,
                              self.tube_near, self.tube_a, self.tube_b, self.tube_r, self.shrink_flag], device=d)
            wp.launch(k_hand_part_shrink, self.n_parts,
                      inputs=[self.tube_start, self.tube_rows, self.src, self.shrink_flag, self.part_chunk, self.part_face,
                              self.part_fbary,
                              self.x, self.base, self.out, hands_.n_hulls, hands_.centres, hands_.radii,
                              hands_.hull_planes, hands_.planes, self.shrink_test, self.hand_clear, self.shrink_scales,
                              self.tube_near, self.tube_a, self.tube_b, self.tube_r], device=d)
            for _ in range(self.hand_rounds):  # then the pushes once more, not into a tube (LiveGarmentSplats.matrices)
                wp.launch(k_hand_part_push, self.tube_rows.shape[0],
                          inputs=[self.tube_rows, self.tube_row_part, self.src, self.base, self.out, hands_.n_hulls,
                                  hands_.centres, hands_.radii, hands_.hull_planes, hands_.planes, self.hand_clear,
                                  self.hand_push], device=d)
                wp.launch(k_shift_off_tubes, self.n_parts,
                          inputs=[self.tube_start, self.tube_rows, self.src, self.hand_push, self.tube_min_size,
                                  self.base, self.out, self.tube_near, self.tube_a, self.tube_b, self.tube_r], device=d)
            if self.side_on:  # and the bag wall once more, not into a tube: the hand's pushes at the release put parts
                # of the falling garment through the wall
                wp.launch(k_bag_part_push, self.tube_rows.shape[0],
                          inputs=[self.params, self.tube_rows, self.tube_row_part, self.src, self.part_chunk, self.x,
                                  self.base, self.out, *self.side_args, self.side_clear, self.bag_push], device=d)
                wp.launch(k_shift_off_tubes, self.n_parts,
                          inputs=[self.tube_start, self.tube_rows, self.src, self.bag_push, self.tube_min_size,
                                  self.base, self.out, self.tube_near, self.tube_a, self.tube_b, self.tube_r], device=d)
        else:  # no robot: the prims still in a tube shrunk onto their cloth foot
            wp.launch(k_tube_part_shrink, self.n_parts,
                      inputs=[self.tube_start, self.tube_rows, self.src, self.tube_near, self.part_chunk, self.part_face,
                              self.part_fbary, self.x, self.base, self.out, self.tube_a, self.tube_b, self.tube_r,
                              self.shrink_scales], device=d)


class GpuGarmentSplats:
    """Every garment of a LiveRobotCameras on the GPU, one CUDA graph per frame. `out`: (prims, 4, 4) float64
    row-vector matrices in the garments' prim order (LiveRobotCameras.chunk_paths)."""

    def __init__(self, garments, hands, device='cuda:0', graph=True, body=None):
        self.device = wp.get_device(device)
        n = sum(len(g.parts) for g in garments)
        self.out = wp.zeros(n, dtype=M4, device=self.device)
        self.gpus, base = [], 0
        for g in garments:
            self.gpus.append(GpuGarment(g, self.device, self.out, base))
            base += len(g.parts)
        from eai_route_walk_render import DENT_CELL_CLEARANCE_M, DENT_CELL_REACH_M
        clear = max(garments[0].dent['clearance'], DENT_CELL_CLEARANCE_M) if garments[0].dent else DENT_CELL_CLEARANCE_M
        self.hands = (GpuHands(hands, self.device, offsets=(float(DENT_CELL_REACH_M), float(clear)))
                      if hands is not None else None)
        # every robot link's hulls (HandHulls with prefix ''): the parts are taken out of them (k_hand_part_push)
        self.body = GpuHands([body], self.device) if body is not None else None
        self.use_graph, self.graph = graph and self.device.is_cuda, None
        self.stream = wp.get_stream(self.device)
        # independent garments run side by side: one stream each (fork after the hands, join before returning)
        self.streams = [self.stream]+[wp.Stream(self.device) for _ in self.gpus[1:]] if self.device.is_cuda else []

    def _launch(self):
        if self.hands is not None:
            self.hands.launch(self.device)
        if self.body is not None:
            self.body.launch(self.device)
        if not self.streams:
            for g in self.gpus:
                g.launch(self.hands, self.body)
            return
        for st in self.streams[1:]:
            st.wait_stream(self.stream)
        for g, st in zip(self.gpus, self.streams):
            with wp.ScopedStream(st):
                g.launch(self.hands, self.body)
        for st in self.streams[1:]:
            self.stream.wait_stream(st)

    def frame(self, body_q, xs, t, free_ats, props=None):
        """Stage the inputs and run the frame (graph replay); returns `out` (device). `props`: the (stand, hamper)
        ecr.prop_move maps since the first frame (LiveGarmentSplats.move_props), or None for the layout poses."""
        with wp.ScopedDevice(self.device):
            if props is not None:
                for g in self.gpus:
                    g.live.move_props(*props)
                    g.stage_props()
            if self.hands is not None:
                self.hands.stage(body_q)
            if self.body is not None:
                self.body.stage(body_q)
            for g, x, free_at in zip(self.gpus, xs, free_ats):
                g.stage(x, t, free_at)
            if not self.use_graph:
                self._launch()
            elif self.graph is None:
                self._launch()  # the first frame runs uncaptured (and compiles the kernels) ...
                with wp.ScopedCapture(device=self.device) as capture:
                    self._launch()  # ... then the same sequence is recorded, not run
                self.graph = capture.graph
            else:
                wp.capture_launch(self.graph)
        return self.out
