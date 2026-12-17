"""Explicit offline asset maintenance; existing operator commands are unchanged."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from humanoid_newton.assets.catalog import (
    REPO_ROOT, asset_ids, inspection_inputs, read_asset, read_contract,
    read_json, read_scene_semantics, relative_file,
)
from humanoid_newton.assets.types import ValidationIssue, as_json
from humanoid_newton.assets.validation import issue_exit_code, validate_asset


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "validate", "fingerprint", "verify-fingerprint", "inspect-scene", "validate-requirements"):
        command = commands.add_parser(name)
        command.add_argument("--repo-root", type=Path, default=argparse.SUPPRESS)
        if name in ("inspect", "validate"):
            selection = command.add_mutually_exclusive_group(required=True)
            selection.add_argument("--asset-id")
            selection.add_argument("--all", action="store_true")
        if name == "validate":
            command.add_argument("--checks", default="metadata", help="Comma-separated metadata,semantics,dependencies")
        if name in ("validate", "fingerprint"):
            command.add_argument("--max-files", type=int, default=10000)
            command.add_argument("--timeout-s", type=float, default=30.0)
        if name == "fingerprint":
            command.add_argument("--asset-id", required=True)
            command.add_argument("--output", type=Path, required=True)
        if name in ("verify-fingerprint", "validate-requirements"):
            command.add_argument("--input", type=Path, required=True)
        if name == "inspect-scene":
            command.add_argument("--scene-id", required=True)
    return parser


def _input_path(value: Path, root: Path) -> Path:
    return value.resolve() if value.is_absolute() else relative_file(root, value.as_posix())


def _write_report(destination: Path, data, root: Path, inputs: tuple[Path, ...]):
    """Write a fresh diagnostic only; never overwrite or write into source trees."""
    requested = destination if destination.is_absolute() else root / destination
    output = requested.resolve()
    if not destination.is_absolute() and not output.is_relative_to(root):
        raise ValueError("An external report destination must be an explicit absolute path")
    if output.is_relative_to(root):
        allowed = root / "results/outputs"
        if output == allowed.resolve() or not output.is_relative_to(allowed.resolve()) or allowed.resolve() != allowed:
            raise ValueError("Repository reports must be inside results/outputs without escaping symlinks")
    if output == root or any(output.is_relative_to(path.resolve().parent) for path in inputs):
        raise ValueError("Report destination is inside an input directory")
    if requested.is_symlink() or output.exists():
        raise FileExistsError(f"Refusing to overwrite report: {output}")
    encoded = json.dumps(as_json(data), indent=2, sort_keys=True, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def _inspect_assets(args, root, checks):
    results, all_issues = [], []
    complete = True
    for asset_id in asset_ids(repo_root=root) if args.all else (args.asset_id,):
        result = {"asset_id": asset_id}
        try:
            record = read_asset(asset_id, repo_root=root)
            contract = read_contract(record)
            structural = tuple(check for check in checks if check != "dependencies") or ("metadata",)
            issues = list(validate_asset(record, contract, checks=structural))
            result.update(manifest_file=record.manifest_path.relative_to(root).as_posix(),
                          manifest=as_json(record.manifest),
                          contract=None if contract is None else as_json(contract.data))
            if "dependencies" in checks and not any(issue.severity == "error" for issue in issues):
                from humanoid_newton.assets.dependencies import inspect_dependencies
                entries, _ = inspection_inputs(record)
                report = inspect_dependencies(entries, repo_root=root, max_files=args.max_files, timeout_s=args.timeout_s)
                result["dependencies"] = as_json(report)
                issues.extend(report.issues)
                complete = complete and report.complete
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues = [ValidationIssue("error", "asset_inspection_failed", str(exc), asset_id=asset_id)]
        result["issues"] = as_json(issues)
        all_issues.extend(issues)
        results.append(result)
    return {"assets": results, "complete": complete}, issue_exit_code(tuple(all_issues), complete=complete)


def _run(args):
    root = args.repo_root.resolve()
    if args.command in ("inspect", "validate"):
        checks = tuple(args.checks.split(",")) if args.command == "validate" else ("metadata",)
        if any(check not in ("metadata", "semantics", "dependencies") for check in checks) or len(set(checks)) != len(checks):
            raise ValueError("checks must be unique metadata,semantics,dependencies names")
        return _inspect_assets(args, root, checks)
    if args.command == "fingerprint":
        from humanoid_newton.assets.dependencies import inspect_dependencies
        from humanoid_newton.assets.fingerprints import fingerprint_asset
        record = read_asset(args.asset_id, repo_root=root)
        issues = validate_asset(record, read_contract(record))
        if any(issue.severity == "error" for issue in issues):
            return {"issues": as_json(issues)}, 1
        entries, metadata = inspection_inputs(record)
        report = inspect_dependencies(entries, repo_root=root, max_files=args.max_files, timeout_s=args.timeout_s)
        fingerprint = fingerprint_asset(record, report)
        _write_report(args.output, fingerprint, root, (*entries, *metadata))
        return {"fingerprint": as_json(fingerprint), "issues": as_json((*issues, *report.issues))}, issue_exit_code((*issues, *report.issues), complete=report.complete)
    if args.command == "verify-fingerprint":
        from humanoid_newton.assets.fingerprints import parse_fingerprint, verify_fingerprint
        data, _ = read_json(_input_path(args.input, root))
        fingerprint = parse_fingerprint(data)
        issues = verify_fingerprint(fingerprint, repo_root=root)
        return {"verified": fingerprint.complete and not issues, "issues": as_json(issues)}, issue_exit_code(issues, complete=fingerprint.complete)
    from humanoid_newton.assets.support_surfaces import resolve_supports
    from humanoid_newton.assets.task_requirements import offline_instances, validate_requirements
    if args.command == "inspect-scene":
        scene, semantics = read_scene_semantics(args.scene_id, repo_root=root)
        instances = offline_instances(semantics, repo_root=root)
        return {"scene_id": args.scene_id, "scope": "offline_declarations",
                "binding_status": "requires_published_snapshot_for_live_queries",
                "instances": list(instances), "supports": as_json(resolve_supports(scene, semantics))}, 0
    specification, _ = read_json(_input_path(args.input, root))
    companion = relative_file(root, specification["scene_semantics"])
    data, _ = read_json(companion)
    scene, semantics = read_scene_semantics(data["scene_id"], repo_root=root, semantics_path=companion)
    report = validate_requirements(specification, offline_instances(semantics, repo_root=root),
                                   resolve_supports(scene, semantics))
    return as_json(report), 0 if report.ready else 1


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        checks = args.checks.split(",")
        if not checks or any(check not in ("metadata", "semantics", "dependencies") for check in checks) or len(set(checks)) != len(checks):
            parser.error("--checks must contain unique metadata,semantics,dependencies names")
    if args.command in ("validate", "fingerprint"):
        import math
        if args.max_files < 1 or not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
            parser.error("--max-files and --timeout-s must be positive")
    try:
        result, code = _run(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result, code = {"issues": as_json((ValidationIssue("error", "asset_command_failed", str(exc)),))}, 1
        print(str(exc), file=sys.stderr)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
