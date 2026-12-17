"""Build the A3 aligned household visual dependency from the pinned kosmo scan."""
from __future__ import annotations

import argparse
import hashlib
import math
import shutil
from pathlib import Path

import numpy as np

SOURCE_SHA256 = "248cbf5bb6e194f0b396e9102f6218217c407b8cbc3ca3c57f9eef474ce54000"
MASK_COUNT = 22406
POSITION = np.array([1.888, 2.539, 0.])
YAW_DEG = -101.
MASK_MIN = np.array([-.568, -.272, .058])
MASK_MAX = np.array([.037, .268, 1.633])
GAUSSIANS = "/kosmo_home_crossroom_001/Static/Gaussians"


def inside_fridge(points):
    theta = math.radians(YAW_DEG)
    axes = np.array([[math.cos(theta), math.sin(theta), 0.],
                     [-math.sin(theta), math.cos(theta), 0.], [0., 0., 1.]])
    local = (points - POSITION) @ axes.T
    return np.all((local >= MASK_MIN) & (local <= MASK_MAX), axis=-1)


def build(source, destination, expected_hash=SOURCE_SHA256, expected_count=MASK_COUNT):
    """Create missing visual dependencies; never overwrite existing assets."""
    from pxr import Usd, UsdGeom, Vt

    source, destination = Path(source).resolve(), Path(destination).resolve()
    with source.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected_hash:
        raise ValueError(f"unexpected source SHA-256: {actual}")
    if not destination.is_dir():
        raise FileNotFoundError(f"scene directory does not exist: {destination}")
    background = destination / "background.usdc"
    overlay = destination / "background_without_scanned_fridge.usdc"
    if background.exists() or overlay.exists():
        raise FileExistsError("visual dependencies already exist; refusing to overwrite")
    stage = Usd.Stage.Open(str(source))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError("source USD has no default prim")
    gaussian = stage.GetPrimAtPath(GAUSSIANS)
    if not gaussian:
        raise ValueError("source USD has no expected Gaussian prim")
    positions = np.asarray(gaussian.GetAttribute("positions").Get())
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(gaussian))
    world = positions @ matrix[:3, :3] + matrix[3, :3]
    inside = inside_fridge(world)
    count = int(inside.sum())
    if count != expected_count:
        raise ValueError(f"unexpected masked Gaussian count: {count}, expected {expected_count}")
    values = np.asarray(gaussian.GetAttribute("opacities").Get()).copy()
    if len(values) != len(positions):
        raise ValueError("Gaussian positions and opacity lengths differ")
    values[inside] = 0.
    shutil.copyfile(source, background)
    out = Usd.Stage.CreateNew(str(overlay))
    out.GetRootLayer().subLayerPaths = ["./background.usdc"]
    out.SetDefaultPrim(out.GetPrimAtPath("/kosmo_home_crossroom_001"))
    UsdGeom.SetStageUpAxis(out, "Z")
    UsdGeom.SetStageMetersPerUnit(out, 1.)
    out.GetPrimAtPath(GAUSSIANS).GetAttribute("opacities").Set(Vt.FloatArray.FromNumpy(values))
    out.GetRootLayer().Save()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path,
                        help="pinned kosmo_home_crossroom_001/background.usdc")
    parser.add_argument("--destination", required=True, type=Path,
                        help="installed kosmo_b7_aligned_001 scene directory")
    args = parser.parse_args()
    print(f"Masked {build(args.source, args.destination)} scan Gaussians; runtime validation is still required")


if __name__ == "__main__":
    main()
