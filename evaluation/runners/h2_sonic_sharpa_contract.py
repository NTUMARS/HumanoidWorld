"""CPU joint contract for SONIC body control with independent Sharpa fingers.

This prototype reads both pinned upstream contracts rather than making another
robot model. SONIC's 31 motor slots include the head; the policy's 29 output
slots exclude it. Sharpa's 44 finger targets remain in the i4h manifest order.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np
import yaml


def _literal_assignment(path: Path, name: str):
    """Read a source constant without importing DDS or initializing a device."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing {name} in {path}")


def _finite_vector(value, count: int, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (count,) or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite vector with {count} values")
    return array


@dataclass(frozen=True)
class BodyHandContract:
    """Named partition of one combined robot, with no shared target ownership."""

    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    hand_names: tuple[str, ...]
    default_body_position: np.ndarray
    body_effort_limit: np.ndarray

    def __post_init__(self):
        if len(self.joint_names) != len(set(self.joint_names)):
            raise ValueError("Articulation joint names must be unique")
        if len(self.body_names) != 31 or len(set(self.body_names)) != 31:
            raise ValueError("The native H2 body contract requires 31 unique motor names")
        if len(self.hand_names) != 44 or len(set(self.hand_names)) != 44:
            raise ValueError("The Sharpa contract requires 44 unique finger names")
        if set(self.body_names) & set(self.hand_names):
            raise ValueError("SONIC and Sharpa must own disjoint joints")
        if set(self.joint_names) != set(self.body_names) | set(self.hand_names):
            raise ValueError("Articulation joints do not match the combined upstream contracts")
        _finite_vector(self.default_body_position, 31, "Default body positions")
        limits = _finite_vector(self.body_effort_limit, 31, "Body effort limits")
        if np.any(limits <= 0):
            raise ValueError("Body effort limits must be positive")

    @property
    def body_indices(self) -> np.ndarray:
        """Articulation indices in native DDS motor order, including head last."""
        names = {name: index for index, name in enumerate(self.joint_names)}
        return np.asarray([names[name] for name in self.body_names], dtype=np.int64)

    @property
    def hand_indices(self) -> np.ndarray:
        """Articulation indices in the existing independent i4h finger order."""
        names = {name: index for index, name in enumerate(self.joint_names)}
        return np.asarray([names[name] for name in self.hand_names], dtype=np.int64)

    def body_state(self, position, velocity) -> tuple[np.ndarray, np.ndarray]:
        count = len(self.joint_names)
        position = _finite_vector(position, count, "Articulation positions")
        velocity = _finite_vector(velocity, count, "Articulation velocities")
        indices = self.body_indices
        return position[indices], velocity[indices]

    def hand_state(self, position) -> np.ndarray:
        return _finite_vector(position, len(self.joint_names), "Articulation positions")[self.hand_indices]

    def body_pd_effort(self, position, velocity, command_fields) -> np.ndarray:
        """Apply the upstream LowCmd expression, returning 31 DDS-ordered efforts.

        ``command_fields`` has shape (31, 5), with q, dq, kp, kd and tau in
        each row. Saturation belongs to the articulation actuator configured
        with its source effort limits, as in the native simulator. This method
        writes neither positions nor finger targets and adds no second PD loop.
        """
        fields = np.asarray(command_fields, dtype=np.float64)
        if fields.shape != (31, 5) or not np.isfinite(fields).all():
            raise ValueError("Body command fields must have finite shape (31, 5)")
        q, dq = self.body_state(position, velocity)
        q_des, dq_des, kp, kd, tau = fields.T
        return tau + kp * (q_des - q) + kd * (dq_des - dq)


@dataclass(frozen=True)
class NewtonBodyHandContract:
    """Scalar joint coordinate addresses in the existing floating Newton model."""

    source: BodyHandContract
    body_joint_indices: np.ndarray
    hand_joint_indices: np.ndarray
    body_q_indices: np.ndarray
    body_qd_indices: np.ndarray
    hand_q_indices: np.ndarray
    hand_qd_indices: np.ndarray

    def body_state(self, position, velocity) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(position, dtype=np.float64)[self.body_q_indices]
        dq = np.asarray(velocity, dtype=np.float64)[self.body_qd_indices]
        return _finite_vector(q, 31, "Body positions"), _finite_vector(dq, 31, "Body velocities")

    def hand_state(self, position) -> np.ndarray:
        return _finite_vector(np.asarray(position)[self.hand_q_indices], 44, "Finger positions")

    def body_pd_effort(self, position, velocity, command_fields) -> np.ndarray:
        fields = np.asarray(command_fields, dtype=np.float64)
        if fields.shape != (31, 5) or not np.isfinite(fields).all():
            raise ValueError("Body command fields must have finite shape (31, 5)")
        q, dq = self.body_state(position, velocity)
        q_des, dq_des, kp, kd, tau = fields.T
        return tau + kp * (q_des - q) + kd * (dq_des - dq)


def bind_newton_model(source: BodyHandContract, model) -> NewtonBodyHandContract:
    """Bind by source joint names; never assume DFS/BFS or free-joint offsets.

    Accepts a finalized Newton model or a builder with ``joint_label``,
    ``joint_q_start`` and ``joint_qd_start``. No Newton import or device work
    occurs here. A free root has seven q/six qd values and is deliberately
    outside both command partitions.
    """
    labels = tuple(str(name).rsplit("/", 1)[-1] for name in model.joint_label)
    required = set(source.body_names) | set(source.hand_names)
    name_to_id = {}
    for index, name in enumerate(labels):
        if name not in required:
            continue
        if name in name_to_id:
            raise ValueError(f"Ambiguous Newton joint label: {name}")
        name_to_id[name] = index
    missing = required - name_to_id.keys()
    if missing:
        raise ValueError(f"Newton model is missing registered joints: {sorted(missing)}")

    def host_array(value):
        return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.int64)

    q_starts, qd_starts = host_array(model.joint_q_start), host_array(model.joint_qd_start)
    # Finalized models include a terminal sentinel. Builders may not; all
    # registered joints are revolute in the original source URDF either way.
    for name, index in name_to_id.items():
        for label, starts in (("q", q_starts), ("qd", qd_starts)):
            if index + 1 < len(starts) and starts[index + 1] - starts[index] != 1:
                raise ValueError(f"Expected a scalar {label} coordinate for {name}")
    body = np.asarray([name_to_id[name] for name in source.body_names], dtype=np.int64)
    hands = np.asarray([name_to_id[name] for name in source.hand_names], dtype=np.int64)
    return NewtonBodyHandContract(source, body, hands, q_starts[body], qd_starts[body], q_starts[hands], qd_starts[hands])


def load_contract(root: Path, articulation_joint_names: Sequence[str] | None = None) -> BodyHandContract:
    """Resolve the two registered example pins and their existing joint names."""
    root = Path(root)
    trace_config = json.loads((root / "configs/examples/trace_h2_sonic.json").read_text())
    i4h_config = json.loads((root / "configs/examples/h2_sharpa_tablecloth.json").read_text())
    trace = root / trace_config["source"]["checkout"]
    i4h = root / i4h_config["source"]["checkout"]
    body_names = tuple(_literal_assignment(trace / "src/sim/dds.py", "H2_JOINT_NAMES_DDS"))
    sim = yaml.safe_load((trace / "config/sim/h2.yaml").read_text())
    local_names = tuple(sim["MUJOCO_BODY_JOINT_LOGICAL_NAMES"])
    if set(local_names) != set(body_names) or len(local_names) != len(body_names):
        raise ValueError("Native simulator and DDS body contracts disagree")
    manifest = yaml.safe_load((i4h / "arena/i4h_arena/embodiments/manifest/h2_sharpa.yaml").read_text())
    manifest_names = tuple(manifest["joint_names"])
    hand_names = tuple(name for name in manifest_names if name not in set(body_names))
    local_index = {name: index for index, name in enumerate(local_names)}
    source_order = [local_index[name] for name in body_names]
    defaults = np.asarray(sim["DEFAULT_DOF_ANGLES"], dtype=np.float64)[source_order]
    limits = np.asarray(sim["motor_effort_limit_list"], dtype=np.float64)[source_order]
    return BodyHandContract(
        joint_names=tuple(articulation_joint_names) if articulation_joint_names is not None else manifest_names,
        body_names=body_names,
        hand_names=hand_names,
        default_body_position=defaults,
        body_effort_limit=limits,
    )


def audit_body_coordinates(root: Path, body_names: Sequence[str]) -> dict:
    """Compare source URDF coordinates; changed geometry is reported, not hidden."""
    root = Path(root)
    trace = json.loads((root / "configs/examples/trace_h2_sonic.json").read_text())
    i4h = json.loads((root / "configs/examples/h2_sharpa_tablecloth.json").read_text())
    native_path = root / trace["source"]["checkout"] / "assets/robots/h2/H2_loop.urdf"
    combined_path = root / i4h["asset_cache"] / "urdf/H2_with_sharpa_hands.urdf"
    native, combined = ET.parse(native_path).getroot(), ET.parse(combined_path).getroot()
    native_joints, combined_joints = (
        {joint.attrib["name"]: joint for joint in source.findall("joint")}
        for source in (native, combined)
    )
    coordinate_mismatch = []
    origin_differences = {}
    for name in body_names:
        a, b = native_joints[name], combined_joints[name]
        for tag, attribute, default in (("axis", "xyz", "1 0 0"), ("origin", "rpy", "0 0 0")):
            x, y = a.find(tag), b.find(tag)
            av = np.fromstring(x.get(attribute, default) if x is not None else default, sep=" ")
            bv = np.fromstring(y.get(attribute, default) if y is not None else default, sep=" ")
            if av.shape != (3,) or bv.shape != (3,) or not np.allclose(av, bv, atol=1e-7, rtol=0):
                coordinate_mismatch.append({"joint": name, "field": f"{tag}.{attribute}"})
        av = np.fromstring(a.find("origin").get("xyz", "0 0 0"), sep=" ")
        bv = np.fromstring(b.find("origin").get("xyz", "0 0 0"), sep=" ")
        difference = float(np.linalg.norm(av - bv))
        if difference > 1e-7:
            origin_differences[name] = difference
    masses = {}
    for label, model in (("native_closed_chain", native), ("combined_sharpa", combined)):
        masses[label] = sum(float(value.get("value")) for value in model.findall("link/inertial/mass"))
    return {
        "native_urdf": str(native_path.relative_to(root)),
        "combined_urdf": str(combined_path.relative_to(root)),
        "axis_and_origin_rotation_mismatches": coordinate_mismatch,
        "origin_translation_differences_m": origin_differences,
        "source_link_mass_sums_kg": masses,
        "limits": "Coordinate agreement does not establish dynamics equivalence or policy stability.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    contract = load_contract(args.root)
    report = {
        "body_motor_count": len(contract.body_names),
        "independent_finger_count": len(contract.hand_names),
        "body_names_dds_order": contract.body_names,
        "body_indices_manifest_order": contract.body_indices.tolist(),
        "hand_names_manifest_order": contract.hand_names,
        "coordinates": audit_body_coordinates(args.root, contract.body_names),
        "devices_initialized": False,
    }
    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")
    if report["coordinates"]["axis_and_origin_rotation_mismatches"]:
        raise SystemExit("Source joint coordinates require an explicit conversion")


if __name__ == "__main__":
    main()
