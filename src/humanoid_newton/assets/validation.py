"""Versioned metadata validation; structural checks never certify manipulation."""
from __future__ import annotations

from collections.abc import Mapping
import math
import re

from .types import AssetContract, AssetFileRef, AssetRecord, ValidationIssue

SLUG = re.compile(r"[a-z][a-z0-9_]*")
DIGEST = re.compile(r"[0-9a-f]{64}")
STATUSES = ("unverified", "verified", "unsupported", "not_applicable")
CHECKS = ("metadata", "semantics")


def vector(value, length: int, *, positive: bool = False) -> tuple[float, ...]:
    """Validate an explicitly sized finite numeric vector, excluding booleans."""
    if not isinstance(value, (list, tuple)) or len(value) != length or any(
            type(item) not in (int, float) or not math.isfinite(item) or
            (positive and item <= 0) for item in value):
        raise ValueError(f"Expected {length} finite numbers{' > 0' if positive else ''}")
    return tuple(float(item) for item in value)


def quaternion(value) -> tuple[float, float, float, float]:
    result = vector(value, 4)
    if abs(sum(item * item for item in result) - 1.0) > 1e-6:
        raise ValueError("Expected unit quaternion in xyzw order")
    return result


def evidence_valid(value, *, verified: bool = False) -> bool:
    if not isinstance(value, Mapping) or not isinstance(value.get("source"), str) or not value["source"].strip():
        return False
    if verified:
        return (isinstance(value.get("fingerprint"), str) and
                DIGEST.fullmatch(value["fingerprint"]) is not None and
                isinstance(value.get("environment"), str) and bool(value["environment"].strip()) and
                isinstance(value.get("check"), str) and bool(value["check"].strip()))
    return True


def validate_asset(record: AssetRecord, contract: AssetContract | None, *,
                   checks: tuple[str, ...] = ("metadata",)) -> tuple[ValidationIssue, ...]:
    """Validate requested metadata/semantic coverage, returning all local issues."""
    from .catalog import relative_file, representation_refs, resolve_entry
    if not checks or any(check not in CHECKS for check in checks):
        raise ValueError(f"Supported asset checks: {CHECKS}")
    issues = []
    file = (contract.path if contract else record.manifest_path).relative_to(record.repo_root).as_posix()

    def issue(code, message, field=None, *, severity="error", check="metadata"):
        issues.append(ValidationIssue(severity, code, message, check, record.asset_id, file=file, field=field))

    if contract is None:
        issue("metadata_unavailable", "Optional asset_contract.json is absent", severity="info")
        if "semantics" in checks:
            issue("metadata_unavailable", "Semantic completeness requires an asset contract", check="semantics")
        refs = tuple(AssetFileRef(record.asset_id, name) for name in record.manifest["files"])
    else:
        data = contract.data
        allowed = {"schema_version", "asset_id", "contract_revision", "source_manifest_sha256",
                   "representations", "coordinate_evidence", "annotations_file", "capabilities",
                   "validation_records", "notes"}
        required = allowed - {"annotations_file"}
        for field in sorted(required - set(data)):
            issue("missing_metadata_field", f"Missing required field: {field}", field)
        for field in sorted(set(data) - allowed):
            issue("unknown_metadata_field", f"Unknown version 1 field: {field}", field)
        if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            issue("unsupported_schema_version", "Expected schema_version 1", "schema_version")
        if contract.asset_id != record.asset_id or data.get("asset_id") != record.asset_id:
            issue("asset_id_mismatch", "Contract and manifest identities differ", "asset_id")
        if type(data.get("contract_revision")) is not int or data["contract_revision"] < 1:
            issue("invalid_contract_revision", "Expected positive integer revision", "contract_revision")
        if data.get("source_manifest_sha256") != record.manifest_sha256:
            issue("manifest_digest_mismatch", "Contract was authored against different manifest bytes", "source_manifest_sha256")
        try:
            refs = representation_refs(contract)
        except (ValueError, TypeError) as exc:
            refs = ()
            issue("invalid_representation", str(exc), "representations")
        representations = data.get("representations")
        if isinstance(representations, Mapping):
            for name, representation in representations.items():
                field = f"representations.{name}"
                if not SLUG.fullmatch(name) or not isinstance(representation, Mapping):
                    issue("invalid_representation", "Invalid representation name/record", field)
                    continue
                for key in ("body_names", "joint_names"):
                    labels = representation.get(key)
                    if not isinstance(labels, tuple) or any(not isinstance(label, str) or not label for label in labels) or len(set(labels)) != len(labels):
                        issue("invalid_representation", f"{key} must contain unique explicit names (or be empty when unknown)", f"{field}.{key}")
                for key in ("mass", "inertia", "scale", "friction", "importer_options", "fixed_root"):
                    if key in representation:
                        issue("runtime_override_forbidden", "Metadata must not override runtime physics", f"{field}.{key}")
                for role in ("physics", "visual"):
                    ref = representation.get(role)
                    if isinstance(ref, Mapping):
                        if set(ref) - {"asset_id", "field", "prim_path"}:
                            issue("invalid_entry_reference", "Unknown entry reference field", f"{field}.{role}")
                        prim = ref.get("prim_path")
                        if prim is not None and (not isinstance(prim, str) or not prim.startswith("/") or ":" in prim or ".." in prim.split("/")):
                            issue("invalid_prim_path", "Expected an absolute USD prim path, not a registry ID", f"{field}.{role}.prim_path")
        coordinates = data.get("coordinate_evidence")
        if not isinstance(coordinates, Mapping) or not evidence_valid(coordinates.get("evidence")):
            issue("invalid_coordinate_evidence", "Coordinate evidence requires a source", "coordinate_evidence")
        else:
            if coordinates.get("units_m") is not None:
                try:
                    vector((coordinates["units_m"],), 1, positive=True)
                except ValueError as exc:
                    issue("invalid_coordinate_evidence", str(exc), "coordinate_evidence.units_m")
            if coordinates.get("up_axis") not in (None, "X", "Y", "Z"):
                issue("invalid_coordinate_evidence", "up_axis must be X, Y, Z or null", "coordinate_evidence.up_axis")
        capabilities = data.get("capabilities")
        if not isinstance(capabilities, Mapping):
            issue("invalid_capability", "capabilities must be an object", "capabilities")
        else:
            for name, claim in capabilities.items():
                field = f"capabilities.{name}"
                if not SLUG.fullmatch(name) or not isinstance(claim, Mapping) or claim.get("status") not in STATUSES:
                    issue("invalid_capability", "Invalid capability name/status", field)
                    continue
                if not isinstance(representations, Mapping) or claim.get("representation") not in representations:
                    issue("invalid_capability", "Capability must identify a declared representation", field)
                if claim.get("embodiment") is not None and (not isinstance(claim["embodiment"], str) or not SLUG.fullmatch(claim["embodiment"])):
                    issue("invalid_capability", "Invalid embodiment profile", field)
                if claim["status"] == "verified" and not evidence_valid(claim.get("evidence"), verified=True):
                    issue("missing_capability_evidence", "Verified claim needs source, fingerprint, environment and check", field)
        if not isinstance(data.get("validation_records"), tuple) or any(
                not isinstance(item, Mapping) or not all(isinstance(item.get(key), str) and item[key]
                                                       for key in ("date", "check", "tool_version", "context", "report"))
                for item in data.get("validation_records", ())):
            issue("invalid_validation_records", "Expected dated check/tool/context/report records", "validation_records")
        if not isinstance(data.get("notes"), tuple) or any(not isinstance(item, str) for item in data.get("notes", ())):
            issue("invalid_notes", "notes must be a list of strings", "notes")
        annotation_path = data.get("annotations_file")
        if annotation_path is not None:
            try:
                path = relative_file(record.repo_root, annotation_path)
                from .annotations import load_annotations
                load_annotations(path, contract)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issue("invalid_annotations", str(exc), "annotations_file", check="semantics")
        elif "semantics" in checks:
            issue("missing_required_frame", "No annotations file is declared", "annotations_file", check="semantics")
    for ref in refs:
        try:
            resolve_entry(ref, repo_root=record.repo_root)
        except FileNotFoundError as exc:
            issue("missing_entry_file", str(exc), f"{ref.asset_id}/{ref.field}")
        except (ValueError, KeyError, TypeError) as exc:
            issue("invalid_entry_reference", str(exc), f"{ref.asset_id}/{ref.field}")
    return tuple(issues)


def issue_exit_code(issues: tuple[ValidationIssue, ...], *, complete: bool = True) -> int:
    if any(issue.severity == "error" for issue in issues):
        return 1
    return 0 if complete else 3
