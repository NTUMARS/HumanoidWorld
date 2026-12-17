"""Bounded local-file USD/MJCF inspection, never a simulator or downloader.

USD is traversed one layer at a time using ExtractExternalReferences so each
authored reference can be checked before following it. This deliberately avoids
unbounded ComputeAllDependencies/custom resolver traversal. Time limits are
cooperative between file operations; one native layer parse cannot be preempted.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

from .types import DependencyEdge, DependencyFile, DependencyReport, ValidationIssue

SCANNER_VERSION = "asset_dependencies_v1"
USD_SUFFIXES = {".usd", ".usda", ".usdc"}
LEAF_SUFFIXES = {".png", ".jpg", ".jpeg", ".exr", ".hdr", ".tga", ".bmp",
                 ".stl", ".msh", ".bin", ".onnx", ".npy", ".npz"}


def file_state(path: Path, root: Path) -> DependencyFile:
    path = path.resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Expected a local regular file inside root: {path}")
    state = path.stat()
    return DependencyFile(path.relative_to(root).as_posix(), state.st_size,
                          state.st_mtime_ns, state.st_ctime_ns, state.st_dev, state.st_ino)


def _usd_api():
    """Lazy optional import boundary; default local resolver only."""
    from pxr import Ar, Sdf, Usd, UsdUtils
    if type(Ar.GetUnderlyingResolver()).__name__ != "DefaultResolver":
        raise ValueError("Only the default local USD resolver is supported")
    return Sdf, Usd, UsdUtils


def inspect_dependencies(entries: tuple[Path, ...], *, repo_root: Path,
                         max_files: int = 10000, timeout_s: float = 30.0) -> DependencyReport:
    if type(max_files) is not int or max_files < 1 or type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("max_files and timeout_s must be positive")
    if not entries:
        raise ValueError("At least one selected entry is required")
    root = Path(repo_root).resolve()
    normalized = tuple(sorted({Path(path).resolve() for path in entries}))
    if any(not path.is_relative_to(root) for path in normalized):
        raise ValueError("Entry escapes repository root")
    files, edges, issues, visiting, visited = {}, [], [], set(), set()
    started = time.monotonic()
    context = {"tool": SCANNER_VERSION, "resolver": "local_files_only",
               "usd_version": None, "mjcf_rules": "3.11.0_bounded_subset",
               "timeout_mode": "cooperative_between_files"}
    usd = None
    usd_failed = False

    def problem(code, message, source, *, error=False):
        issues.append(ValidationIssue("error" if error else "warning", code, message, "dependencies", file=source))

    def limited(source):
        if time.monotonic() - started > timeout_s:
            problem("dependency_scan_limit", "Cooperative dependency scan timeout reached", source)
            return True
        return False

    def resolve(source: Path, authored: str, anchor: Path, kind: str, *, authored_identity: str | None = None):
        name = source.relative_to(root).as_posix()
        identity = authored if authored_identity is None else authored_identity
        if (not authored or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", authored) or
                any(token in authored for token in ("[", "]", "<", ">", "$", "*", "?", "#", "\\"))):
            edges.append(DependencyEdge(name, identity, None, kind))
            problem("unsupported_dependency_resolution", f"Unsupported authored reference: {authored}", name)
            return None
        path = (anchor / authored).resolve()
        if not path.is_relative_to(root):
            edges.append(DependencyEdge(name, identity, None, kind))
            problem("unsupported_dependency_resolution", f"Reference leaves repository: {authored}", name)
            return None
        relative = path.relative_to(root).as_posix()
        edges.append(DependencyEdge(name, identity, relative, kind))
        if not path.is_file():
            is_module = path.suffix.lower() == ".mdl"
            problem("unresolved_dependency", f"Missing {'shader module' if is_module else 'file'}: {authored}", name, error=not is_module)
            return None
        return path

    def remember(path):
        name = path.relative_to(root).as_posix()
        if name not in files and len(files) >= max_files:
            problem("dependency_scan_limit", f"max_files={max_files} reached", name)
            return False
        try:
            current = file_state(path, root)
        except (OSError, ValueError) as exc:
            problem("missing_entry_file", str(exc), name, error=True)
            return False
        if name in files and files[name] != current:
            problem("dependency_changed_during_scan", "File changed during dependency inspection", name, error=True)
            return False
        files[name] = current
        return True

    def scan_usd(path):
        nonlocal usd, usd_failed
        name = path.relative_to(root).as_posix()
        if usd_failed:
            return
        if usd is None:
            try:
                usd = _usd_api()
                context["usd_version"] = ".".join(map(str, usd[1].GetVersion()))
            except ImportError as exc:
                usd_failed = True
                problem("dependency_scan_unavailable", f"Local pxr bindings unavailable: {exc}", name)
                return
            except ValueError as exc:
                usd_failed = True
                problem("unsupported_dependency_resolution", str(exc), name)
                return
        Sdf, _, UsdUtils = usd
        try:
            layer = Sdf.Layer.OpenAsAnonymous(str(path))
            if layer is None:
                raise ValueError("Could not read USD layer")
            source = layer.ExportToString()
            if any(token in source for token in ("templateAssetPath", "<UDIM>", "$" + "{", "assetInfo:identifier")):
                problem("unsupported_dependency_resolution", "Template/procedural asset resolution is outside the local subset", name)
            sublayers, references, payloads = UsdUtils.ExtractExternalReferences(layer.identifier)
            for kind, authored_paths in (("usd_sublayer", sublayers), ("usd_reference_or_asset", references), ("usd_payload", payloads)):
                for authored in sorted(set(authored_paths)):
                    dependency = resolve(path, authored, path.parent, kind)
                    if dependency is not None:
                        walk(dependency)
        except Exception as exc:
            # pxr exposes Tf.ErrorException without a dependency-free base class.
            problem("invalid_usd_layer", f"USD inspection failed: {exc}", name, error=True)

    def scan_mjcf(path):
        main_dir = path.parent
        expanded = []
        included = set()

        def expand(current, chain):
            name = current.relative_to(root).as_posix()
            if current in chain:
                problem("dependency_cycle", "MJCF include cycle", name, error=True)
                return
            if current in included:
                problem("repeated_mjcf_include", "MJCF includes the same file more than once", name, error=True)
                return
            if len(chain) >= 64 or limited(name) or not remember(current):
                problem("dependency_scan_limit", "MJCF include traversal stopped", name)
                return
            included.add(current)
            raw = current.read_bytes()
            if len(raw) > 32 * 1024 * 1024 or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
                problem("unsupported_dependency_resolution", "Oversized XML or DTD/entity declaration", name)
                return
            try:
                tree = ET.fromstring(raw)
            except ET.ParseError as exc:
                problem("invalid_mjcf_xml", str(exc), name, error=True)
                return
            if current == path and tree.tag != "mujoco":
                problem("unsupported_dependency_resolution", "Only MJCF <mujoco> entry documents are supported", name)
                return
            for node in tree.iter():
                if node.tag == "include":
                    if not node.get("file"):
                        problem("invalid_mjcf_xml", "Include missing file", name, error=True)
                    else:
                        target = resolve(current, node.get("file"), main_dir, "mjcf_include")
                        if target is not None:
                            expand(target, (*chain, current))
                else:
                    expanded.append((current, node))

        expand(path, ())
        compilers = [(source, node) for source, node in expanded if node.tag == "compiler"]
        if len(compilers) > 1:
            problem("unsupported_dependency_resolution", "Multiple compiler elements require explicit merge semantics", path.relative_to(root).as_posix())
            return
        compiler = compilers[0][1].attrib if compilers else {}
        if compiler.get("strippath", "false") not in ("true", "false"):
            problem("invalid_mjcf_xml", "Invalid strippath value", path.relative_to(root).as_posix(), error=True)
            return
        for source, node in expanded:
            if limited(source.relative_to(root).as_posix()):
                return
            if node.tag in ("plugin", "attach", "composite", "flexcomp"):
                problem("unsupported_dependency_resolution", f"Procedural MJCF element: {node.tag}", source.relative_to(root).as_posix())
            for key, authored in node.attrib.items():
                if key != "file" and not key.startswith("file"):
                    continue
                if node.tag not in ("mesh", "hfield", "texture") or key not in ("file", "fileleft", "fileright", "fileup", "filedown", "filefront", "fileback"):
                    problem("unsupported_dependency_resolution", f"Unsupported MJCF file-bearing element: {node.tag}/{key}", source.relative_to(root).as_posix())
                    continue
                directory = compiler.get("texturedir" if node.tag == "texture" else "meshdir", compiler.get("assetdir", ""))
                original_authored = authored
                if compiler.get("strippath") == "true":
                    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", authored):
                        resolve(source, authored, main_dir, "mjcf_asset")
                        continue
                    authored = Path(authored).name
                if directory and (re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", directory) or "\\" in directory):
                    problem("unsupported_dependency_resolution", "Unsupported compiler directory", source.relative_to(root).as_posix())
                    continue
                target = resolve(source, authored, main_dir / directory, "mjcf_asset", authored_identity=original_authored)
                if target is not None:
                    walk(target)

    def walk(path):
        name = path.relative_to(root).as_posix()
        if limited(name):
            return
        if path in visiting:
            problem("dependency_cycle", "Dependency cycle detected", name)
            return
        if path in visited:
            return
        if len(visiting) >= 64 or not remember(path):
            problem("dependency_scan_limit", "Dependency traversal stopped", name)
            return
        visiting.add(path)
        suffix = path.suffix.lower()
        try:
            if suffix in USD_SUFFIXES:
                scan_usd(path)
            elif suffix == ".xml":
                scan_mjcf(path)
            elif suffix == ".obj":
                if any(line.lstrip().startswith("mtllib ") for line in path.read_text(errors="replace").splitlines()):
                    problem("unsupported_dependency_resolution", "OBJ material-library traversal is not implemented", name)
            elif suffix not in LEAF_SUFFIXES:
                problem("unsupported_dependency_resolution", f"Dependency closure for {suffix or 'extensionless files'} is not implemented", name)
        except OSError as exc:
            problem("dependency_read_error", str(exc), name, error=True)
        finally:
            visiting.remove(path)
            visited.add(path)

    for entry in normalized:
        walk(entry)
    for name, state in tuple(files.items()):
        try:
            if file_state(root / name, root) != state:
                problem("dependency_changed_during_scan", "File changed during dependency inspection", name, error=True)
        except (OSError, ValueError) as exc:
            problem("dependency_changed_during_scan", str(exc), name, error=True)
    return DependencyReport(tuple(path.relative_to(root).as_posix() for path in normalized),
                            tuple(files[name] for name in sorted(files)),
                            tuple(sorted(set(edges), key=lambda edge: (edge.source, edge.authored, edge.kind))),
                            tuple(issues), not issues, context)
