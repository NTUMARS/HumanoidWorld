"""Segment the hanging plush dog from the 1101_dog_sit scan (LOD0).

Usage: python -I segment_dog_sit.py SOURCE_POINT_CLOUD_PLY OUT_DIR

Output is a bitwise subset of the source splats in the scan frame, plus their source indices:
  1. box around the dog, below the hanger clip (z < CLIP_Z);
  2. in the band where the metal clip grips the tail, drop grey or dark splats (jaws; the fur is saturated beige);
  3. opaque splats (alpha > 0.3): radius-graph connected components, keep the largest (the body);
  4. every other candidate is kept if it lies inside the body's convex hull (interior and concave folds)
     or within HALO_M of the body (fur fringe); the rest are floaters.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsply

src, out = sys.argv[1], sys.argv[2]
BOX = np.array([[-0.30, 0.25], [-0.80, -0.35], [-0.66, 0.0]])
CLIP_Z, JAW_Z, JAW_LUM, JAW_CHROMA, JAW_REL_CHROMA = -0.114, -0.165, 0.3, 0.10, 0.15
OPAQUE, LINK_M, HALO_M = 0.3, 0.008, 0.020

header, d = gsply.read(src)
p, c, a = gsply.xyz(d), gsply.rgb(d), gsply.alpha(d)
lum = c @ [0.299, 0.587, 0.114]
cand = np.all((p >= BOX[:, 0]) & (p <= BOX[:, 1]), 1) & (p[:, 2] < CLIP_Z)
chroma = c.max(1) - c.min(1)
grey = (chroma < JAW_CHROMA) | (chroma < JAW_REL_CHROMA * c.max(1))
jaw = cand & (p[:, 2] > JAW_Z) & ((lum < JAW_LUM) | grey)
cand &= ~jaw

op = np.flatnonzero(cand & (a > OPAQUE))
pairs = cKDTree(p[op]).query_pairs(LINK_M, output_type="ndarray")
g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(op), len(op)))
n, lab = connected_components(g, directed=False)
sizes = np.bincount(lab)
body = op[lab == sizes.argmax()]
print("candidates", cand.sum(), "jaw dropped", jaw.sum(), "opaque", len(op), "components", n,
      "largest", sorted(sizes)[-5:][::-1])

rest = np.setdiff1d(np.flatnonzero(cand), body)
dist, _ = cKDTree(p[body]).query(p[rest], distance_upper_bound=HALO_M)
inside = Delaunay(p[body][ConvexHull(p[body]).vertices]).find_simplex(p[rest]) >= 0
halo = rest[np.isfinite(dist) | inside]
keep = np.sort(np.concatenate([body, halo]))
print("body", len(body), "halo/interior", len(halo), "kept", len(keep), "dropped in box", cand.sum() - len(keep))

q = p[keep]
lo, hi = q.min(0), q.max(0)
print("bbox min", lo.round(4), "max", hi.round(4), "size mm", ((hi - lo) * 1000).round(1))
gsply.write(f"{out}/dog_sit_gaussians.ply", header, d[keep])
np.save(f"{out}/source_indices.npy", keep.astype(np.int32))
json.dump({
    "source": "gdrive:Humanoid_benchmark/interactive_assets/1101_dog_sit.zip, output/ply-result/point_cloud/iteration_100/point_cloud.ply (LOD0)",
    "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(),
    "source_splats": int(len(d)), "kept_splats": int(len(keep)), "body_opaque": int(len(body)), "halo_or_interior": int(len(halo)),
    "frame": "original scan frame (metres, Z up); splat values bitwise unchanged",
    "bbox_min_m": lo.round(5).tolist(), "bbox_max_m": hi.round(5).tolist(),
    "rules": {"box_m": BOX.tolist(), "clip_z_m": CLIP_Z, "jaw_band_z_m": [JAW_Z, CLIP_Z], "jaw_lum_below": JAW_LUM,
              "jaw_chroma_below": JAW_CHROMA, "jaw_relative_chroma_below": JAW_REL_CHROMA,
              "opaque_alpha": OPAQUE, "link_m": LINK_M, "halo_m": HALO_M},
}, open(f"{out}/segmentation.json", "w"), indent=2)
