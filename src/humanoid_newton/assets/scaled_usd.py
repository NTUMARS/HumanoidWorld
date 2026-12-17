"""Uniformly scaled copy of a self-contained prop USD (physics and display alike).

Used for the optional ``scale`` field of a task instance (``add_prop_instances``). A uniform scale s
about the asset origin is baked into the geometry instead of authored as a scale op, because the
Newton USD importer and the live renderer both take body poses as rigid transforms: every
translation (xform ops, joint anchors, centres of mass) and every geometric size (gprim size /
radius / height, mesh points, extents, Gaussian splat positions and scales) is multiplied by s;
rotations, authored masses and materials are unchanged (a bigger trolley is not heavier), and
authored diagonal inertia is multiplied by s^2 to stay consistent with the authored mass.

The copy is cached under ``cache/scaled_assets`` keyed by the source bytes and the scale, and
written atomically, so concurrent rollouts can share it. ``scale == 1`` returns the source path.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

ALGORITHM = 'uniform_scaled_usd_v1'
_LENGTH_ATTRS = {'size', 'radius', 'height', 'width', 'length', 'radius0', 'radius1',
                 'physics:localPos0', 'physics:localPos1', 'physics:centerOfMass',
                 'points', 'positions', 'scales', 'extent'}


def _scale_value(value, s):
    from pxr import Gf, Vt
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return type(value)(value * s) if isinstance(value, float) else value * s
    if isinstance(value, (Gf.Vec3f, Gf.Vec3d, Gf.Vec2f, Gf.Vec2d)):
        return type(value)(*(v * s for v in value))
    if isinstance(value, (Vt.Vec3fArray, Vt.Vec3dArray, Vt.FloatArray, Vt.DoubleArray)):
        import numpy as np
        return type(value).FromNumpy(np.asarray(value) * s)
    raise TypeError(f'cannot scale {type(value).__name__}')


def bake_scaled_usd(source, destination, s):
    """Write ``source`` scaled by ``s`` about its origin to ``destination`` (single flattened layer)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    flat = Usd.Stage.Open(str(source)).Flatten()
    stage = Usd.Stage.Open(flat)
    s = float(s)
    for prim in stage.TraverseAll():
        if prim.IsA(UsdGeom.Xformable):
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                kind = op.GetOpType()
                for time in [Usd.TimeCode.Default(), *op.GetTimeSamples()]:
                    value = op.Get(time)
                    if value is None:
                        continue
                    if kind in (UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeTranslateX,
                                UsdGeom.XformOp.TypeTranslateY, UsdGeom.XformOp.TypeTranslateZ):
                        op.Set(_scale_value(value, s), time)
                    elif kind == UsdGeom.XformOp.TypeTransform:
                        matrix = Gf.Matrix4d(value)
                        matrix.SetTranslateOnly(matrix.ExtractTranslation() * s)
                        op.Set(matrix, time)
        for attr in prim.GetAuthoredAttributes():
            name = attr.GetName()
            if name in _LENGTH_ATTRS:
                for time in [Usd.TimeCode.Default(), *attr.GetTimeSamples()]:
                    value = attr.Get(time)
                    if value is not None:
                        attr.Set(_scale_value(value, s), time)
            elif name == 'physics:diagonalInertia':
                value = attr.Get()
                if value is not None:
                    attr.Set(_scale_value(value, s * s))
            elif name in ('physics:lowerLimit', 'physics:upperLimit') and prim.IsA(UsdPhysics.PrismaticJoint):
                value = attr.Get()
                if value is not None:
                    attr.Set(value * s)
    layer = stage.GetRootLayer()
    data = dict(layer.customLayerData)
    data['humanoid_scaled_usd'] = dict(algorithm=ALGORITHM, scale=s, source=str(source))
    layer.customLayerData = data
    layer.Export(str(destination))


def scaled_usd(source, s, cache_dir=None):
    """Path of ``source`` uniformly scaled by ``s`` (baked once, then reused)."""
    s = float(s)
    if s == 1.:
        return Path(source)
    if not s > 0:
        raise ValueError(f'scale must be positive: {s}')
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    source = Path(source).resolve()
    digest = hashlib.sha256(f'{ALGORITHM}/{s!r}/'.encode() + source.read_bytes()).hexdigest()[:20]
    cache = Path(cache_dir) if cache_dir is not None else Path(REPO_ROOT) / 'cache/scaled_assets'
    destination = cache / f'{source.stem}_x{s:g}_{digest}{source.suffix}'
    if destination.is_file():
        return destination
    cache.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + destination.stem, suffix=source.suffix, dir=cache)
    os.close(fd)
    try:
        bake_scaled_usd(source, temporary, s)
        os.chmod(temporary, 0o644)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination
