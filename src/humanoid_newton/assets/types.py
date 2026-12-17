"""Immutable data records for offline asset inspection; no simulator handles."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any


def freeze(value: Any) -> Any:
    """Copy JSON-shaped data into recursively immutable containers."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def as_json(value: Any) -> Any:
    """Convert public records to JSON-compatible values without mutable aliases."""
    if is_dataclass(value):
        return {field.name: as_json(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {key: as_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_json(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value


@dataclass(frozen=True)
class AssetFileRef:
    asset_id: str
    field: str
    prim_path: str | None = None


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    repo_root: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: Mapping

    def __post_init__(self):
        object.__setattr__(self, "manifest", freeze(self.manifest))


@dataclass(frozen=True)
class AssetContract:
    asset_id: str
    path: Path
    sha256: str
    data: Mapping

    def __post_init__(self):
        object.__setattr__(self, "data", freeze(self.data))


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    check: str = "metadata"
    asset_id: str | None = None
    instance_id: str | None = None
    file: str | None = None
    field: str | None = None


@dataclass(frozen=True)
class DependencyFile:
    path: str
    size_bytes: int
    mtime_ns: int
    ctime_ns: int
    device: int
    inode: int


@dataclass(frozen=True)
class DependencyEdge:
    source: str
    authored: str
    resolved: str | None
    kind: str


@dataclass(frozen=True)
class DependencyReport:
    entries: tuple[str, ...]
    files: tuple[DependencyFile, ...]
    edges: tuple[DependencyEdge, ...]
    issues: tuple[ValidationIssue, ...]
    complete: bool
    context: Mapping

    def __post_init__(self):
        for name in ("entries", "files", "edges", "issues"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "context", freeze(self.context))


@dataclass(frozen=True)
class AssetFingerprint:
    schema_version: int
    scope: str
    asset_id: str
    complete: bool
    entries: tuple[str, ...]
    files: tuple[Mapping, ...]
    context: Mapping
    digest: str

    def __post_init__(self):
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "files", freeze(self.files))
        object.__setattr__(self, "context", freeze(self.context))


@dataclass(frozen=True)
class AnnotationFrame:
    name: str
    parent_body: str
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    semantic_role: str
    evidence: Mapping
    embodiment: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "position_m", tuple(self.position_m))
        object.__setattr__(self, "quaternion_xyzw", tuple(self.quaternion_xyzw))
        object.__setattr__(self, "evidence", freeze(self.evidence))


@dataclass(frozen=True)
class AnnotationSet:
    asset_id: str
    contract_revision: int
    representation: str
    frames: tuple[AnnotationFrame, ...]
    pending_annotations: tuple[Mapping, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "frames", tuple(self.frames))
        object.__setattr__(self, "pending_annotations", freeze(self.pending_annotations))


@dataclass(frozen=True)
class AssetSnapshot:
    """One coherent CPU snapshot. Body rows are world metres + xyzw.

    Joint q ranges are explicit [start, end) pairs in joint_labels order.
    snapshot_id/step_id/timestamp_s describe all arrays together.
    """
    snapshot_id: str
    step_id: int
    timestamp_s: float
    body_labels: tuple[str, ...]
    body_poses_xyzw: tuple[tuple[float, ...], ...]
    joint_labels: tuple[str, ...] = ()
    joint_q: tuple[float, ...] = ()
    joint_q_ranges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        import numpy as np
        for name in ("body_poses_xyzw", "joint_q"):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple, np.ndarray)):
                raise ValueError("Snapshots accept explicit CPU arrays or sequences only")
            array = np.asarray(value)
            if array.dtype.kind not in "fi" or not np.isfinite(array).all():
                raise ValueError("Snapshot coordinates must be finite real numbers")
            if name == "body_poses_xyzw" and (array.ndim != 2 or array.shape[1] != 7):
                raise ValueError("Snapshot body poses must have shape [N,7]")
            if name == "joint_q" and array.ndim != 1:
                raise ValueError("Snapshot joint positions must be one-dimensional")
            object.__setattr__(self, name, freeze(array.astype(float).tolist()))
        for name in ("body_labels", "joint_labels", "joint_q_ranges"):
            if not isinstance(getattr(self, name), (list, tuple)):
                raise ValueError("Snapshot labels and ranges require explicit sequences")
            object.__setattr__(self, name, freeze(getattr(self, name)))


@dataclass(frozen=True)
class SupportSurface:
    name: str
    center_xy_m: tuple[float, float]
    half_extents_xy_m: tuple[float, float]
    height_m: float
    source_box: str
    exclusions_xy_m: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self):
        for name in ("center_xy_m", "half_extents_xy_m", "exclusions_xy_m"):
            object.__setattr__(self, name, freeze(getattr(self, name)))


@dataclass(frozen=True)
class CollisionBounds:
    """Verified conservative body-local collision AABB, in metres."""
    asset_id: str
    contract_revision: int
    representation: str
    minimum_m: tuple[float, float, float]
    maximum_m: tuple[float, float, float]
    evidence: Mapping

    def __post_init__(self):
        object.__setattr__(self, "minimum_m", tuple(self.minimum_m))
        object.__setattr__(self, "maximum_m", tuple(self.maximum_m))
        object.__setattr__(self, "evidence", freeze(self.evidence))


@dataclass(frozen=True)
class PlacementProposal:
    asset_id: str
    contract_revision: int
    representation: str
    support_name: str
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    clearance_m: float
    scope: str = "conservative_geometry_only"

    def __post_init__(self):
        object.__setattr__(self, "position_m", tuple(self.position_m))
        object.__setattr__(self, "quaternion_xyzw", tuple(self.quaternion_xyzw))


@dataclass(frozen=True)
class RequirementReport:
    ready: bool
    issues: tuple[ValidationIssue, ...]

    def __post_init__(self):
        object.__setattr__(self, "issues", tuple(self.issues))
