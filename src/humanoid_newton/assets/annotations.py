"""Body-local semantic frames with explicit metre/xyzw conventions."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .catalog import read_json
from .types import AnnotationFrame, AnnotationSet, AssetContract
from .validation import SLUG, evidence_valid, quaternion, vector


def load_annotations(path: Path, contract: AssetContract) -> AnnotationSet:
    data, _ = read_json(path)
    required = {"schema_version", "asset_id", "contract_revision", "representation", "frames", "pending_annotations"}
    if set(data) != required or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Invalid annotation version/fields")
    if data["asset_id"] != contract.asset_id or data["asset_id"] != contract.data.get("asset_id"):
        raise ValueError("Annotation asset identity mismatch")
    if type(data["contract_revision"]) is not int or data["contract_revision"] != contract.data.get("contract_revision"):
        raise ValueError("Annotation contract revision mismatch")
    representation = data["representation"]
    if not isinstance(representation, str) or representation not in contract.data["representations"]:
        raise ValueError("Unknown annotation representation")
    bodies = contract.data["representations"][representation]["body_names"]
    if not isinstance(data["frames"], list) or not isinstance(data["pending_annotations"], list):
        raise ValueError("frames and pending_annotations must be lists")
    frames, names = [], set()
    for value in data["frames"]:
        keys = {"name", "parent_body", "position_m", "quaternion_xyzw", "semantic_role", "evidence"}
        if not isinstance(value, dict) or not keys.issubset(value) or set(value) - keys - {"embodiment"}:
            raise ValueError("Invalid annotation frame fields")
        name = value["name"]
        role = value["semantic_role"]
        if not isinstance(name, str) or not SLUG.fullmatch(name) or name in names:
            raise ValueError("Invalid or duplicate annotation name")
        if not isinstance(role, str) or not SLUG.fullmatch(role):
            raise ValueError(f"Invalid semantic role: {name}")
        if value["parent_body"] not in bodies:
            raise ValueError(f"Unknown parent body: {value['parent_body']}")
        if not evidence_valid(value["evidence"]):
            raise ValueError(f"Annotation lacks source evidence: {name}")
        if role in ("grasp", "placement", "contact") and not evidence_valid(value["evidence"], verified=True):
            raise ValueError(f"Interaction annotation requires measured fingerprint/environment/check evidence: {name}")
        embodiment = value.get("embodiment")
        if embodiment is not None and (not isinstance(embodiment, str) or not SLUG.fullmatch(embodiment)):
            raise ValueError(f"Invalid embodiment: {name}")
        frames.append(AnnotationFrame(name, value["parent_body"], vector(value["position_m"], 3),
                                      quaternion(value["quaternion_xyzw"]), role, value["evidence"], embodiment))
        names.add(name)
    pending_names = set()
    for pending in data["pending_annotations"]:
        if (not isinstance(pending, dict) or not isinstance(pending.get("name"), str) or
                not SLUG.fullmatch(pending["name"]) or pending["name"] in names | pending_names or
                not isinstance(pending.get("reason"), str) or not pending["reason"].strip() or
                "position_m" in pending or "quaternion_xyzw" in pending):
            raise ValueError("Pending annotations require unique names and reasons, without placeholder poses")
        pending_names.add(pending["name"])
    return AnnotationSet(contract.asset_id, data["contract_revision"], representation,
                         tuple(frames), tuple(data["pending_annotations"]))


def rotation_matrix(quaternion_xyzw):
    """Return a column-vector 3x3 rotation; no SciPy or simulator dependency."""
    import numpy as np
    x, y, z, w = quaternion(tuple(quaternion_xyzw))
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]], dtype=float)


def world_frame_pose(annotation: AnnotationFrame, body_pose_xyzw):
    """Return a new world [x,y,z,qx,qy,qz,qw] array from one body pose."""
    import numpy as np
    pose = np.asarray(body_pose_xyzw)
    if pose.shape != (7,) or pose.dtype.kind not in "fi":
        raise ValueError("Body pose must be seven finite real numbers")
    values = vector(tuple(float(value) for value in pose), 7)
    body_quat = quaternion(values[3:])
    local_quat = quaternion(annotation.quaternion_xyzw)
    local_position = vector(annotation.position_m, 3)
    position = np.array(values[:3]) + rotation_matrix(body_quat) @ np.array(local_position)
    a, b = np.array(body_quat[:3]), np.array(local_quat[:3])
    orientation = np.concatenate((body_quat[3] * b + local_quat[3] * a + np.cross(a, b),
                                  [body_quat[3] * local_quat[3] - np.dot(a, b)]))
    return np.concatenate((position, orientation))
