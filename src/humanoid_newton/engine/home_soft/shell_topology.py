"""Sparse equivalent of Newton 1.5.1's two-ring self-contact exclusions.

This changes construction cost, not contact coverage. Definitions match
build_vertex_n_ring_tris_collision_filter and build_edge_n_ring_edge_collision_filter
in the pinned Newton tri_mesh_collision.py (Apache-2.0).
"""
import numpy as np
from scipy import sparse


def two_ring_filters(particle_count, triangles, edges):
    triangles, edges = np.asarray(triangles), np.asarray(edges)
    def incidence(corners):
        columns = np.repeat(np.arange(len(corners)), corners.shape[1])
        rows = corners.ravel()
        valid = rows >= 0
        return sparse.csr_matrix((np.ones(valid.sum(), dtype=bool), (rows[valid], columns[valid])),
                                 shape=(particle_count, len(corners)))
    endpoints = incidence(edges[:, 2:4])
    all_hinge_vertices = incidence(edges)
    incident_triangles = incidence(triangles)
    adjacency = endpoints @ endpoints.T
    adjacency.setdiag(False)
    adjacency.eliminate_zeros()
    vertex_filter = adjacency @ incident_triangles
    edge_filter = endpoints.T @ adjacency @ endpoints
    # Incident triangles and every hinge containing either edge endpoint are
    # already excluded by the geometric kernels; omit them from the extra map.
    vertex_filter = vertex_filter.astype(np.int8) - vertex_filter.multiply(incident_triangles).astype(np.int8)
    excluded_edges = endpoints.T @ all_hinge_vertices
    edge_filter = edge_filter.astype(np.int8) - edge_filter.multiply(excluded_edges).astype(np.int8)
    output = []
    for matrix in (vertex_filter, edge_filter):
        matrix = matrix.tocsr()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        output.append((matrix.indices.astype(np.int32), matrix.indptr.astype(np.int32)))
    return output
