"""Content fingerprints of selected current assets, never historical locks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .catalog import inspection_inputs, read_asset, read_contract, relative_file
from .dependencies import SCANNER_VERSION, file_state
from .types import AssetFingerprint, AssetRecord, DependencyReport, ValidationIssue, as_json
from .validation import DIGEST, validate_asset

FINGERPRINT_VERSION = "asset_fingerprint_v1"


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _hash_file(path: Path, root: Path) -> tuple[dict, object]:
    before = file_state(path, root)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if file_state(path, root) != before:
        raise ValueError(f"File changed during hashing: {before.path}")
    return {"path": before.path, "size_bytes": before.size_bytes, "sha256": digest.hexdigest()}, before


def fingerprint_asset(record: AssetRecord, report: DependencyReport) -> AssetFingerprint:
    root = record.repo_root
    current = read_asset(record.asset_id, repo_root=root)
    if current.manifest_sha256 != record.manifest_sha256:
        raise ValueError("Manifest changed since asset selection")
    problems = validate_asset(current, read_contract(current))
    if any(issue.severity == "error" for issue in problems):
        raise ValueError(f"Cannot fingerprint invalid asset metadata: {[issue.code for issue in problems]}")
    entries, metadata = inspection_inputs(current)
    names = tuple(path.relative_to(root).as_posix() for path in entries)
    if tuple(sorted(report.entries)) != names:
        raise ValueError("Dependency report belongs to different selected entries")
    if report.context.get("tool") != SCANNER_VERSION or report.context.get("resolver") != "local_files_only":
        raise ValueError("Unsupported dependency scanner context")
    paths = {path for path in metadata}
    for state in report.files:
        path = relative_file(root, state.path)
        if file_state(path, root) != state:
            raise ValueError(f"Dependency changed since inspection: {state.path}")
        paths.add(path)
    if report.complete and (report.issues or not set(names).issubset({state.path for state in report.files})):
        raise ValueError("Inconsistent complete dependency report")
    # Capture the whole selected set before hashing, not only each file just
    # before reading it. A later file must not change while earlier files hash.
    initial_states = {path: file_state(path, root) for path in paths}
    hashed, states = [], []
    for path in sorted(paths):
        item, state = _hash_file(path, root)
        if state != initial_states[path]:
            raise ValueError(f"File changed while hashing asset set: {state.path}")
        hashed.append(item)
        states.append((path, state))
    for path, state in states:
        if file_state(path, root) != state:
            raise ValueError(f"File changed while hashing asset set: {state.path}")
    pinned_manifest = next(item for item in hashed if item["path"] == current.manifest_path.relative_to(root).as_posix())
    if pinned_manifest["sha256"] != current.manifest_sha256:
        raise ValueError("Manifest changed while gathering fingerprint inputs")
    payload = {"schema_version": 1, "scope": "resolved_current_catalog", "asset_id": record.asset_id,
               "complete": report.complete, "entries": list(names), "files": hashed,
               "context": {"tool": FINGERPRINT_VERSION, "dependency_context": as_json(report.context),
                           "coverage_issues": as_json(report.issues)}}
    return AssetFingerprint(**payload, digest=_digest(payload))


def parse_fingerprint(data: dict) -> AssetFingerprint:
    required = {"schema_version", "scope", "asset_id", "complete", "entries", "files", "context", "digest"}
    if not isinstance(data, dict) or set(data) != required:
        raise ValueError("Invalid fingerprint fields")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1 or data["scope"] != "resolved_current_catalog":
        raise ValueError("Unsupported fingerprint version/scope")
    if type(data["complete"]) is not bool or not isinstance(data["asset_id"], str) or not data["asset_id"]:
        raise ValueError("Invalid fingerprint identity/completeness")
    if not isinstance(data["context"], dict) or data["context"].get("tool") != FINGERPRINT_VERSION:
        raise ValueError("Unsupported fingerprint context")
    if not isinstance(data["entries"], list) or not data["entries"] or any(not isinstance(name, str) for name in data["entries"]) or data["entries"] != sorted(set(data["entries"])):
        raise ValueError("Fingerprint entries must be sorted unique paths")
    if not isinstance(data["files"], list) or not data["files"]:
        raise ValueError("Fingerprint must contain file records")
    paths = []
    for item in data["files"]:
        if (not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256"} or
                not isinstance(item["path"], str) or type(item["size_bytes"]) is not int or item["size_bytes"] < 0 or
                not isinstance(item["sha256"], str) or not DIGEST.fullmatch(item["sha256"])):
            raise ValueError("Invalid fingerprint file record")
        paths.append(item["path"])
    if paths != sorted(set(paths)):
        raise ValueError("Fingerprint files must be sorted and unique")
    if data["complete"] and not set(data["entries"]).issubset(paths):
        raise ValueError("Complete fingerprint omits entry files")
    if not isinstance(data["digest"], str) or not DIGEST.fullmatch(data["digest"]) or _digest({key: value for key, value in data.items() if key != "digest"}) != data["digest"]:
        raise ValueError("Fingerprint document digest mismatch")
    return AssetFingerprint(**data)


def verify_fingerprint(expected: AssetFingerprint, *, repo_root: Path) -> tuple[ValidationIssue, ...]:
    """Verify pinned bytes and current catalog selection without simulation."""
    expected = parse_fingerprint(as_json(expected))
    root = Path(repo_root).resolve()
    issues = []
    def issue(code, message, file=None, severity="error"):
        issues.append(ValidationIssue(severity, code, message, "fingerprint", expected.asset_id, file=file))
    if not expected.complete:
        issue("incomplete_fingerprint", "Partial fingerprint cannot verify as a complete asset lock", severity="warning")
    # Validate every path before opening any listed file.
    paths = [(item, relative_file(root, item["path"], must_exist=False)) for item in expected.files]
    for name in expected.entries:
        relative_file(root, name, must_exist=False)
    try:
        record = read_asset(expected.asset_id, repo_root=root)
        entries, metadata = inspection_inputs(record)
        if tuple(path.relative_to(root).as_posix() for path in entries) != tuple(expected.entries):
            issue("fingerprint_mismatch", "Current catalog selects different entries")
        if not {path.relative_to(root).as_posix() for path in metadata}.issubset({item["path"] for item in expected.files}):
            issue("fingerprint_mismatch", "Fingerprint omits current metadata dependencies")
    except (OSError, ValueError, KeyError) as exc:
        issue("fingerprint_mismatch", f"Current catalog cannot resolve recorded selection: {exc}")
    states = []
    for item, path in paths:
        try:
            actual, state = _hash_file(path, root)
            states.append((path, state))
            if actual != dict(item):
                issue("fingerprint_mismatch", "File content differs", item["path"])
        except (OSError, ValueError) as exc:
            issue("fingerprint_mismatch", str(exc), item["path"])
    for path, state in states:
        try:
            if file_state(path, root) != state:
                issue("fingerprint_mismatch", "File changed during verification", state.path)
        except (OSError, ValueError) as exc:
            issue("fingerprint_mismatch", str(exc), state.path)
    return tuple(issues)
