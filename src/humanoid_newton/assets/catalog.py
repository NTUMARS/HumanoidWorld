"""Read companion metadata while retaining the existing asset registry."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file
from .types import AssetContract, AssetFileRef, AssetRecord


def relative_file(root: Path, name: str, *, must_exist: bool = True) -> Path:
    """Resolve a canonical repository-relative POSIX path, including symlinks."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"Expected a relative POSIX path: {name!r}")
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or str(relative) != name or name == ".":
        raise ValueError(f"Invalid relative path: {name}")
    path = (Path(root).resolve() / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path escapes root: {name}")
    if must_exist and not path.is_file():
        raise FileNotFoundError(f"Missing file: {name}")
    return path


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> tuple[dict, str]:
    """Read exact bytes once; reject duplicate keys and nonfinite JSON numbers."""
    raw = Path(path).read_bytes()
    def invalid(value):
        raise ValueError(f"Invalid JSON constant: {value}")
    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"Nonfinite JSON number: {value}")
        return result
    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid, parse_float=finite_float)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value, hashlib.sha256(raw).hexdigest()


def asset_ids(*, repo_root: Path = REPO_ROOT) -> tuple[str, ...]:
    index, _ = read_json(relative_file(repo_root, "assets/index.json"))
    if type(index.get("schema_version")) is not int or index["schema_version"] != 1:
        raise ValueError("Unsupported asset index schema_version")
    if not isinstance(index.get("assets"), dict) or not all(isinstance(key, str) and key for key in index["assets"]):
        raise ValueError("Asset index must contain an assets object")
    return tuple(sorted(index["assets"]))


def read_asset(asset_id: str, *, repo_root: Path = REPO_ROOT) -> AssetRecord:
    root = Path(repo_root).resolve()
    if asset_id not in asset_ids(repo_root=root):
        raise KeyError(f"Unknown asset ID: {asset_id}")
    index, _ = read_json(relative_file(root, "assets/index.json"))
    path = relative_file(root / "assets", index["assets"][asset_id])
    manifest, digest = read_json(path)
    if manifest.get("id") != asset_id or not isinstance(manifest.get("files"), dict):
        raise ValueError(f"Invalid manifest identity/files: {asset_id}")
    return AssetRecord(asset_id, root, path, digest, manifest)


def read_contract(record: AssetRecord) -> AssetContract | None:
    path = record.manifest_path.with_name("asset_contract.json")
    if not path.exists() and not path.is_symlink():
        return None
    relative_file(record.repo_root, path.relative_to(record.repo_root).as_posix())
    data, digest = read_json(path)
    return AssetContract(record.asset_id, path, digest, data)


def resolve_entry(ref: AssetFileRef, *, repo_root: Path = REPO_ROOT) -> Path:
    """Delegate actual entry resolution to the unchanged production resolver."""
    record = read_asset(ref.asset_id, repo_root=repo_root)
    path = relative_file(record.repo_root, record.manifest["files"][ref.field])
    resolved = asset_file(ref.asset_id, ref.field, repo_root=record.repo_root)
    if resolved != path:
        raise ValueError(f"Catalog changed during resolution: {ref.asset_id}/{ref.field}")
    return resolved


def representation_refs(contract: AssetContract) -> tuple[AssetFileRef, ...]:
    """Enumerate explicitly declared physics/visual/source entry references."""
    refs = []
    representations = contract.data.get("representations")
    if not isinstance(representations, Mapping) or not representations:
        raise ValueError("representations must be a nonempty object")
    for representation in representations.values():
        if not isinstance(representation, Mapping):
            raise ValueError("Invalid representation")
        for role in ("physics", "visual"):
            ref = representation.get(role)
            if ref is not None:
                if not isinstance(ref, Mapping) or not all(isinstance(ref.get(key), str) and ref[key] for key in ("asset_id", "field")):
                    raise ValueError(f"Invalid {role} entry reference")
                refs.append(AssetFileRef(ref["asset_id"], ref["field"], ref.get("prim_path")))
    if not refs:
        raise ValueError("No representation entries declared")
    return tuple(dict.fromkeys(refs))


def inspection_inputs(record: AssetRecord) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Collect selected entries and metadata, including cross-asset contracts.

    Referenced assets contribute metadata, but only their explicitly referenced
    entries are scanned. A bin visual reference does not select every kitchen file.
    """
    entries, metadata, visited = set(), {record.repo_root / "assets/index.json"}, set()

    def visit(current: AssetRecord, *, select_entries: bool):
        if current.asset_id in visited:
            return
        visited.add(current.asset_id)
        metadata.add(current.manifest_path)
        contract = read_contract(current)
        if contract is None:
            if select_entries:
                for field in current.manifest["files"]:
                    entries.add(resolve_entry(AssetFileRef(current.asset_id, field), repo_root=current.repo_root))
            return
        metadata.add(contract.path)
        if contract.data.get("annotations_file") is not None:
            metadata.add(relative_file(current.repo_root, contract.data["annotations_file"]))
        if select_entries:
            for ref in representation_refs(contract):
                entries.add(resolve_entry(ref, repo_root=current.repo_root))
                if ref.asset_id != current.asset_id:
                    visit(read_asset(ref.asset_id, repo_root=current.repo_root), select_entries=False)

    visit(record, select_entries=True)
    return tuple(sorted(entries)), tuple(sorted(metadata))


def read_scene_semantics(scene_id: str, *, repo_root: Path = REPO_ROOT,
                         semantics_path: Path | None = None) -> tuple[dict, dict]:
    """Read an offline companion and pin it to the unchanged scene JSON bytes."""
    root = Path(repo_root).resolve()
    index, _ = read_json(relative_file(root, "configs/index.json"))
    if type(index.get("schema_version")) is not int or index["schema_version"] != 1:
        raise ValueError("Unsupported scene index version")
    scene_path = relative_file(root / "configs", index["scenes"][scene_id])
    scene, digest = read_json(scene_path)
    if scene.get("id") != scene_id or type(scene.get("schema_version")) is not int or scene["schema_version"] != 1:
        raise ValueError("Scene identity/version mismatch")
    if semantics_path is None:
        # scene_id must be registered before it is considered as a path component.
        from .validation import SLUG
        if not SLUG.fullmatch(scene_id):
            raise ValueError("Unsupported scene companion name")
        semantics_path = root / "configs/asset_semantics/scenes" / f"{scene_id}.json"
    path = Path(semantics_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Scene semantics must be inside the repository")
    semantics, _ = read_json(path)
    if type(semantics.get("schema_version")) is not int or semantics["schema_version"] != 1 or semantics.get("scene_id") != scene_id:
        raise ValueError("Scene companion identity/version mismatch")
    if semantics.get("source_scene_sha256") != digest:
        raise ValueError("Scene companion is stale: source_scene_sha256 differs")
    source_instances = {item["name"]: item for item in scene.get("instances", ())}
    if "articulated" in scene:
        source_instances[scene["articulated"]["name"]] = scene["articulated"]
    instances = semantics.get("instances")
    if not isinstance(instances, list):
        raise ValueError("Scene companion instances must be a list")
    seen = set()
    for item in instances:
        if not isinstance(item, dict) or not isinstance(item.get("instance_id"), str):
            raise ValueError("Invalid semantic instance")
        name = item["instance_id"]
        if name in seen or name not in source_instances or item.get("asset_id") != source_instances[name]["asset_id"]:
            raise ValueError(f"Unknown, duplicate or mismatched scene instance: {name}")
        seen.add(name)
    return scene, semantics
