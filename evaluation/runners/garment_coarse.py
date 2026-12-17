"""Coarse physics mesh for a scanned garment, keeping the package's fine mesh (and its splat binding) for display.

Seeds are chosen by farthest-point sampling with geodesic (mesh-edge) distance on the rest mesh, every fine vertex
joins its geodesically nearest seed, and fine faces whose corners fall in three different clusters become the
coarse faces. Geodesic clusters never merge the touching layers of a folded garment, as Euclidean voxels would.
Each fine vertex keeps barycentric coordinates and a normal offset on a coarse rest triangle, so `fine()` rebuilds
the fine vertex positions from simulated coarse ones for `Garment.deform` (unchanged display path).
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def _graph(v, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.linalg.norm(v[e[:, 0]]-v[e[:, 1]], axis=1)
    n = len(v)
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def _normals(x, faces):
    n = np.cross(x[faces[:, 1]]-x[faces[:, 0]], x[faces[:, 2]]-x[faces[:, 0]])
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


@dataclass
class CoarseGarment:
    cluster: np.ndarray      # fine vertex -> coarse vertex
    faces: np.ndarray        # coarse triangles
    triangle: np.ndarray     # fine vertex -> coarse triangle used for reconstruction
    weights: np.ndarray      # barycentric coordinates on that triangle (rest)
    offset: np.ndarray       # signed distance along the triangle normal (rest)
    pins: np.ndarray         # coarse vertices holding the package's pinned fine vertices

    def coarse(self, fine_points):
        """Cluster means of fine points (rest shape, reference shape or a settled state)."""
        count = np.bincount(self.cluster, minlength=self.cluster.max()+1)[:, None]
        out = np.zeros((len(count), 3))
        np.add.at(out, self.cluster, fine_points)
        return out/count

    def fine(self, coarse_points):
        x = np.asarray(coarse_points, float)
        tri = self.faces[self.triangle]
        normal = _normals(x, self.faces)[self.triangle]
        return np.einsum('nk,nkd->nd', self.weights, x[tri])+self.offset[:, None]*normal


def build(rest, faces, pins, target=250, pin_radius=.03):
    """`pins`: the package's pinned fine vertices; every coarse vertex owning a fine vertex within `pin_radius` of
    them (rest shape) is pinned, so the gathered top does not swing about a single coarse point."""
    rest = np.asarray(rest, float)
    graph = _graph(rest, faces)
    seeds = [int(np.argmax(rest[:, 2]))]
    distance = dijkstra(graph, indices=seeds[0])
    for _ in range(target-1):
        seeds.append(int(np.argmax(distance)))
        distance = np.minimum(distance, dijkstra(graph, indices=seeds[-1]))
    labels = np.full(len(rest), -1)  # geodesically nearest seed
    best = np.full(len(rest), np.inf)
    for k, s in enumerate(seeds):
        d = dijkstra(graph, indices=s)
        closer = d < best
        best[closer], labels[closer] = d[closer], k
    mapped = labels[faces]
    keep = (mapped[:, 0] != mapped[:, 1]) & (mapped[:, 1] != mapped[:, 2]) & (mapped[:, 0] != mapped[:, 2])
    coarse_faces, seen, edge_count = [], set(), {}
    for tri in mapped[keep]:
        key = tuple(sorted(tri))
        if key in seen:
            continue
        edges = [tuple(sorted(e)) for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))]
        if any(edge_count.get(e, 0) >= 2 for e in edges):  # keep the coarse mesh manifold
            continue
        seen.add(key)
        for e in edges:
            edge_count[e] = edge_count.get(e, 0)+1
        coarse_faces.append(tri)
    coarse_faces = np.array(coarse_faces, np.int32)
    garment = CoarseGarment(labels.astype(np.int32), coarse_faces, None, None, None,
                            None)
    near = np.linalg.norm(rest[:, None]-rest[np.asarray(pins)][None], axis=2).min(1) <= pin_radius
    garment.pins = np.unique(labels[near]).astype(np.int32)
    x = garment.coarse(rest)
    # reconstruction: the coarse triangle (among those touching the vertex's cluster) closest at rest
    normals = _normals(x, coarse_faces)
    touching = [[] for _ in range(len(x))]
    for i, tri in enumerate(coarse_faces):
        for c in tri:
            touching[c].append(i)
    triangle, weights, offset = np.zeros(len(rest), np.int32), np.zeros((len(rest), 3)), np.zeros(len(rest))
    for n, p in enumerate(rest):
        best = None
        for i in touching[labels[n]] or range(len(coarse_faces)):
            a, b, c = x[coarse_faces[i]]
            d = np.dot(p-a, normals[i])
            q = p-d*normals[i]
            m = np.array([b-a, c-a]).T
            uv = np.linalg.lstsq(m, q-a, rcond=None)[0]
            w = np.array([1-uv.sum(), uv[0], uv[1]])
            outside = np.clip(-w, 0, None).sum()
            score = outside+abs(d)
            if best is None or score < best[0]:
                best = (score, i, w, d)
        _, triangle[n], weights[n], offset[n] = best
    garment.triangle, garment.weights, garment.offset = triangle, weights, offset
    return garment
