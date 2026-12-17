"""Exact instance bindings queried only against a caller-owned CPU snapshot."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from humanoid_newton.engine.model_index import ModelIndex
from .annotations import world_frame_pose
from .types import AnnotationSet, AssetContract, AssetSnapshot, freeze
from .validation import SLUG, quaternion


@dataclass(frozen=True)
class AssetInstanceView:
    instance_id: str
    contract: AssetContract
    annotations: AnnotationSet
    body_bindings: Mapping[str, str]
    joint_bindings: Mapping[str, str]
    body_labels: tuple[str, ...]
    joint_labels: tuple[str, ...] = ()
    joint_q_ranges: tuple[tuple[int, int], ...] = ()
    model_index: ModelIndex | None = None

    def __post_init__(self):
        if not isinstance(self.instance_id, str) or not SLUG.fullmatch(self.instance_id):
            raise ValueError("Invalid instance_id")
        if (self.annotations.asset_id != self.contract.asset_id or
                self.annotations.contract_revision != self.contract.data["contract_revision"]):
            raise ValueError("Instance annotation identity/revision mismatch")
        representation = self.contract.data["representations"][self.annotations.representation]
        for field in ("body_bindings", "joint_bindings", "body_labels", "joint_labels", "joint_q_ranges"):
            object.__setattr__(self, field, freeze(getattr(self, field)))
        for bindings, labels, declared in (
                (self.body_bindings, self.body_labels, representation["body_names"]),
                (self.joint_bindings, self.joint_labels, representation["joint_names"])):
            if not isinstance(bindings, Mapping) or len(set(labels)) != len(labels) or any(not isinstance(label, str) or not label for label in labels):
                raise ValueError("Invalid or duplicate published labels")
            if any(name not in declared or label not in labels for name, label in bindings.items()):
                raise ValueError("Unknown source/native binding")
            if len(set(bindings.values())) != len(bindings):
                raise ValueError("Multiple source names bound to the same native element")
        if any(frame.parent_body not in self.body_bindings for frame in self.annotations.frames):
            raise ValueError("Annotation parent has no explicit native body binding")
        self._validate_ranges()
        if self.model_index is not None:
            if dict(self.model_index.body_by_name) != dict(zip(self.body_labels, range(len(self.body_labels)))):
                raise ValueError("ModelIndex body ordering differs")
            if dict(self.model_index.joint_by_name) != dict(zip(self.joint_labels, range(len(self.joint_labels)))):
                raise ValueError("ModelIndex joint ordering differs")

    def _validate_ranges(self):
        if len(self.joint_q_ranges) != len(self.joint_labels):
            raise ValueError("Each joint requires an explicit q range")
        previous = 0
        for pair in self.joint_q_ranges:
            if (len(pair) != 2 or any(type(value) is not int for value in pair) or
                    pair[0] != previous or pair[1] < pair[0]):
                raise ValueError("Joint q ranges must be contiguous ordered [start,end) pairs")
            previous = pair[1]
        for label in self.joint_bindings.values():
            start, end = self.joint_q_ranges[self.joint_labels.index(label)]
            if end == start:
                raise ValueError("A queryable joint requires at least one position coordinate")

    def _check_snapshot(self, snapshot: AssetSnapshot, expected_step_id: int | None):
        if (not isinstance(snapshot.snapshot_id, str) or not snapshot.snapshot_id or
                type(snapshot.step_id) is not int or snapshot.step_id < 0 or
                type(snapshot.timestamp_s) not in (int, float) or not math.isfinite(snapshot.timestamp_s) or snapshot.timestamp_s < 0):
            raise ValueError("Invalid snapshot identity/time")
        if expected_step_id is not None and snapshot.step_id != expected_step_id:
            raise ValueError("Snapshot step mismatch")
        if snapshot.body_labels != self.body_labels or snapshot.joint_labels != self.joint_labels or snapshot.joint_q_ranges != self.joint_q_ranges:
            raise ValueError("Snapshot labels or joint layout differ from the bound model")
        if len(snapshot.body_poses_xyzw) != len(self.body_labels):
            raise ValueError("Snapshot body count mismatch")
        for pose in snapshot.body_poses_xyzw:
            if len(pose) != 7 or any(type(value) not in (float, int) or not math.isfinite(value) for value in pose):
                raise ValueError("Invalid snapshot body pose")
            quaternion(pose[3:])
        count = self.joint_q_ranges[-1][1] if self.joint_q_ranges else 0
        if len(snapshot.joint_q) != count or any(type(value) not in (float, int) or not math.isfinite(value) for value in snapshot.joint_q):
            raise ValueError("Snapshot joint coordinate count/value mismatch")

    def get_frame_pose(self, name: str, snapshot: AssetSnapshot, *, expected_step_id: int | None = None):
        self._check_snapshot(snapshot, expected_step_id)
        frame = next((frame for frame in self.annotations.frames if frame.name == name), None)
        if frame is None:
            raise KeyError(f"Unknown annotation: {name}")
        label = self.body_bindings[frame.parent_body]
        index = self.model_index.body_by_name[label] if self.model_index else self.body_labels.index(label)
        return world_frame_pose(frame, snapshot.body_poses_xyzw[index])

    def get_joint_position(self, name: str, snapshot: AssetSnapshot, *, expected_step_id: int | None = None):
        import numpy as np
        self._check_snapshot(snapshot, expected_step_id)
        if name not in self.joint_bindings:
            raise KeyError(f"Joint has no explicit native binding: {name}")
        label = self.joint_bindings[name]
        index = self.model_index.joint_by_name[label] if self.model_index else self.joint_labels.index(label)
        start, end = self.joint_q_ranges[index]
        return np.array(snapshot.joint_q[start:end], dtype=float)
