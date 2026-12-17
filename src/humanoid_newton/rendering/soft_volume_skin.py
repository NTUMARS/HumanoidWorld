"""Display tetrahedral props using their source affine skin, without changing physics state.

Particles are already in world coordinates. The caller resets the display mesh transform to identity;
the original source UVs/materials stay on that mesh. Source vertex normals follow the inverse transpose
of the current tetrahedral deformation gradient. Surface-normal reconstruction is a fallback for assets
without differential binding data.
"""
from __future__ import annotations

import numpy as np
import warp as wp


def _binding_arrays(binding, particle_count):
    indices = np.asarray(binding['indices'])
    weights = np.asarray(binding['weights'], dtype=np.float32)
    faces = np.asarray(binding['faces'])
    if (indices.ndim != 2 or indices.shape[1] != 4 or indices.shape != weights.shape or not len(indices)
            or not np.issubdtype(indices.dtype, np.integer) or indices.min() < 0
            or indices.max() >= particle_count or not np.isfinite(weights).all()
            or not np.allclose(weights.sum(1), 1., rtol=0., atol=1e-5)
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(indices)):
        raise ValueError('Invalid tetrahedral visual binding')
    return indices.astype(np.int32), weights, faces.astype(np.int32)


def _differential_arrays(binding, count):
    values = [binding.get(key) for key in ('rest_normals', 'bind_tet_ids', 'tet_inverse')]
    if any(value is None for value in values):
        return None
    normals, tet_ids, inverse = map(np.asarray, values)
    if (normals.shape != (count, 3) or tet_ids.shape != (count,)
            or not np.issubdtype(tet_ids.dtype, np.integer) or tet_ids.min() < 0
            or inverse.ndim != 3 or inverse.shape[1:] != (3, 3) or tet_ids.max() >= len(inverse)
            or not np.isfinite(normals).all() or not np.isfinite(inverse).all()):
        raise ValueError('Invalid tetrahedral visual normal binding')
    return normals.astype(np.float32), inverse[tet_ids].astype(np.float32)


def _normalize(normals):
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 1e-12)


def skin_geometry(particles, binding):
    """Return world-space visual points/normals for a volume-local particle slice, on the CPU.

    Negative source barycentric weights are valid extrapolation and are retained. No rigid transform
    is applied again: the particle slice already includes the task's placement and current deformation.
    """
    particles = np.asarray(particles, dtype=np.float32)
    if particles.ndim != 2 or particles.shape[1] != 3 or not np.isfinite(particles).all():
        raise ValueError('Visual skin needs finite particle positions')
    indices, weights, faces = _binding_arrays(binding, len(particles))
    tetrahedra = particles[indices]
    points = (tetrahedra * weights[..., None]).sum(1)
    differential = _differential_arrays(binding, len(indices))
    if differential is not None:
        rest_normals, inverse = differential
        current = np.stack([tetrahedra[:, i] - tetrahedra[:, 0] for i in (1, 2, 3)], axis=2)
        gradients = current @ inverse
        valid = np.abs(np.linalg.det(gradients)) > 1e-12
        normals = np.zeros_like(points)
        normals[valid] = np.linalg.solve(np.swapaxes(gradients[valid], 1, 2), rest_normals[valid, :, None])[..., 0]
    else:
        valid = np.zeros(len(points), dtype=bool)
        normals = np.zeros_like(points)
    if not valid.all():
        fallback = np.zeros_like(points)
        triangles = points[faces]
        area_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        for corner in range(3):
            np.add.at(fallback, faces[:, corner], area_normals)
        normals[~valid] = fallback[~valid]
    return points, _normalize(normals)


@wp.kernel
def _skin_points(particles: wp.array(dtype=wp.vec3), start: int,
                 indices: wp.array(dtype=wp.vec4i), weights: wp.array(dtype=wp.vec4),
                 points: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    ids, values = indices[i], weights[i]
    points[i] = (particles[start+ids[0]]*values[0] + particles[start+ids[1]]*values[1]
                 + particles[start+ids[2]]*values[2] + particles[start+ids[3]]*values[3])


@wp.kernel
def _transport_normals(particles: wp.array(dtype=wp.vec3), start: int,
                       indices: wp.array(dtype=wp.vec4i), inverse: wp.array(dtype=wp.mat33),
                       rest_normals: wp.array(dtype=wp.vec3), fallback: wp.array(dtype=wp.vec3),
                       normals: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    ids = indices[i]
    p0 = particles[start+ids[0]]
    current = wp.matrix_from_cols(particles[start+ids[1]]-p0,
                                  particles[start+ids[2]]-p0, particles[start+ids[3]]-p0)
    gradient = current * inverse[i]
    normal = fallback[i]
    if wp.abs(wp.determinant(gradient)) > 1.e-12:
        normal = wp.transpose(wp.inverse(gradient)) * rest_normals[i]
    normals[i] = wp.normalize(normal)


@wp.kernel
def _face_normals(points: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
                  normals: wp.array(dtype=wp.vec3)):
    face = faces[wp.tid()]
    normal = wp.cross(points[face[1]]-points[face[0]], points[face[2]]-points[face[0]])
    wp.atomic_add(normals, face[0], normal)
    wp.atomic_add(normals, face[1], normal)
    wp.atomic_add(normals, face[2], normal)


@wp.kernel
def _unit_normals(normals: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    normals[i] = wp.normalize(normals[i])


class SoftVolumeSkin:
    """Persistent display buffers updated from the current Newton state once per rendered frame."""

    def __init__(self, volume, device):
        self.prim_path = volume.visual_binding['prim_path']
        self.start, self.stop = volume.start, volume.stop
        if self.start < 0 or self.stop <= self.start:
            raise ValueError('Visual volume has an invalid particle interval')
        indices, weights, faces = _binding_arrays(volume.visual_binding, self.stop-self.start)
        self.device = wp.get_device(device)
        self.indices = wp.array(indices, dtype=wp.vec4i, device=self.device)
        self.weights = wp.array(weights, dtype=wp.vec4, device=self.device)
        self.faces = wp.array(faces, dtype=wp.vec3i, device=self.device)
        self.points = wp.empty(len(indices), dtype=wp.vec3, device=self.device)
        self.normals = wp.empty(len(indices), dtype=wp.vec3, device=self.device)
        differential = _differential_arrays(volume.visual_binding, len(indices))
        self.inverse = self.rest_normals = None
        if differential is not None:
            rest_normals, inverse = differential
            self.inverse = wp.array(inverse, dtype=wp.mat33, device=self.device)
            self.rest_normals = wp.array(rest_normals, dtype=wp.vec3, device=self.device)
        # The area-weighted surface normal is used only for missing/singular source differential data.
        self.fallback_normals = wp.empty_like(self.normals)

    def update(self, state):
        particles = getattr(state, 'particle_q', None)
        if particles is None or len(particles) < self.stop:
            raise RuntimeError('Current Newton state does not cover a visual soft volume')
        wp.launch(_skin_points, len(self.points), inputs=[particles, self.start, self.indices, self.weights],
                  outputs=[self.points], device=self.device)
        self.fallback_normals.zero_()
        wp.launch(_face_normals, len(self.faces), inputs=[self.points, self.faces],
                  outputs=[self.fallback_normals], device=self.device)
        if self.inverse is not None:
            wp.launch(_transport_normals, len(self.normals),
                      inputs=[particles, self.start, self.indices, self.inverse, self.rest_normals,
                              self.fallback_normals], outputs=[self.normals], device=self.device)
        else:
            wp.copy(self.normals, self.fallback_normals)
            wp.launch(_unit_normals, len(self.normals), inputs=[self.normals], device=self.device)
