"""Experimental exact-subset authoring for one static native Gaussian field.

The parent capture remains read-only. All selected per-particle values, including
quaternions and SH coefficients, retain their original bit patterns. The residual
room is a small reference layer with zero opacity only at selected indices.
"""
from pathlib import Path
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt


PARTICLE_ATTRIBUTES = (
    'positions', 'orientations', 'scales', 'opacities',
    'radiance:sphericalHarmonicsCoefficients',
)


def read_field(source: Path):
    stage = Usd.Stage.Open(str(source.resolve()))
    fields = [p for p in stage.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat']
    if len(fields) != 1:
        raise ValueError('Expected exactly one native Gaussian field')
    field = fields[0]
    for name in PARTICLE_ATTRIBUTES:
        if field.GetAttribute(name).GetNumTimeSamples():
            raise ValueError('Only static captures are supported')
    return stage, field


def write_subset(source, field, indices, output: Path):
    """Write an exact selected field, retaining its authored source transform."""
    if output.exists():
        raise FileExistsError(output)
    indices = np.asarray(indices, dtype=np.int64)
    if not len(indices) or not np.all(np.diff(indices) > 0):
        raise ValueError('Subset indices must be nonempty, unique and increasing')
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    root = UsdGeom.Xform.Define(stage, '/GaussianScene')
    stage.SetDefaultPrim(root.GetPrim())
    result = stage.DefinePrim('/GaussianScene/Splats', field.GetTypeName())
    count = len(field.GetAttribute('positions').Get())
    bands = (int(field.GetAttribute('radiance:sphericalHarmonicsDegree').Get()) + 1) ** 2
    for attr in field.GetAuthoredAttributes():
        value = attr.Get()
        if attr.GetName() in PARTICLE_ATTRIBUTES:
            array = np.asarray(value)
            if attr.GetName() == 'radiance:sphericalHarmonicsCoefficients':
                array = array.reshape(count, bands, 3)[indices].reshape(-1, 3)
            else:
                array = array[indices]
            value = type(value).FromNumpy(np.ascontiguousarray(array))
        elif attr.GetName() == 'extent':
            position = np.asarray(field.GetAttribute('positions').Get())[indices]
            value = Vt.Vec3fArray.FromNumpy(np.stack([position.min(0), position.max(0)]))
        result.CreateAttribute(attr.GetName(), attr.GetTypeName(),
            custom=attr.IsCustom(), variability=attr.GetVariability()).Set(value)
    stage.GetRootLayer().Save()


def write_residual(source, field, selected, output: Path):
    """Reference the unchanged capture and hide precisely the selected particles."""
    if output.exists():
        raise FileExistsError(output)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    root = stage.DefinePrim(source.GetDefaultPrim().GetPath())
    root.GetReferences().AddReference(os.path.relpath(source.GetRootLayer().realPath, output.parent))
    stage.SetDefaultPrim(root)
    opacity = np.asarray(field.GetAttribute('opacities').Get()).copy()
    opacity[selected] = 0.
    stage.GetPrimAtPath(field.GetPath()).GetAttribute('opacities').Set(Vt.FloatArray.FromNumpy(opacity))
    stage.GetRootLayer().Save()


def source_to_local_matrix(position, rotation, body_offset):
    """Map unchanged source-frame centres to an asset/body-local frame.

    `rotation` maps asset-local columns to source-frame columns. USD/Gf uses
    row-vector matrices, so transpose the mathematical affine matrix on output.
    """
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.T
    matrix[:3, 3] = -rotation.T @ np.asarray(position) - np.asarray(body_offset)
    return Gf.Matrix4d(*matrix.T.ravel().tolist())
