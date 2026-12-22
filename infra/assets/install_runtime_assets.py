"""Install pinned runtime bundles without Git LFS or overwriting local modifications.

The manifest owns canonical checkout paths and executable permissions. A record that pins a size and SHA-256 (the G1
runtime, assets/runtime_distribution.json) is verified, archives before inspection; a record without them only has
to be present as a real, non-empty file. Extraction never uses extractall or trusts
tar paths, links, ownership or permissions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import sys
import tarfile
import tempfile
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from infra.assets.install_scene_assets import matches_file, matches_lfs_pointer  # noqa: E402

DEFAULT_MANIFEST = PROJECT_ROOT / "assets/runtime_distribution.json"
PREFIXES = (("whole_body_controller",), ("assets", "robots", "g1"), ("assets", "materials"),
            ("assets", "bundles", "inspire_rh56dfx_official"))
PROFILE_PREFIXES = {
    "g1": PREFIXES,
}


def delivery_profile(data: dict) -> str:
    """Legacy manifests retain G1 boundaries; any other delivery requires an explicit, registered profile."""
    profile = data.get("delivery_profile", "g1")
    if not isinstance(profile, str) or profile not in PROFILE_PREFIXES:
        raise ValueError(f"Unsupported runtime delivery profile: {profile!r}")
    return profile


def _relative(value: str) -> PurePosixPath:
    if not isinstance(value, str) or "\\" in value or "\0" in value:
        raise ValueError(f"Invalid distribution path: {value!r}")
    path = PurePosixPath(value)
    if (path.is_absolute() or not path.parts or str(path) != value
            or any(part in ("", ".", "..") for part in path.parts)):
        raise ValueError(f"Distribution path must be a canonical relative path: {value!r}")
    return path


def _runtime_path(value: str, profile: str = "g1") -> PurePosixPath:
    path = _relative(value)
    prefixes = PROFILE_PREFIXES[delivery_profile({"delivery_profile": profile})]
    if not any(path.parts[:len(prefix)] == prefix and len(path.parts) > len(prefix) for prefix in prefixes):
        raise ValueError(f"Runtime path is outside registered delivery roots: {value}")
    return path


def _bundle_path(value: str, profile: str = "g1") -> PurePosixPath:
    path = _relative(value)
    if path.parts[:2] != ("deliveries", profile) or len(path.parts) < 3:
        raise ValueError(f"Bundle path must be inside deliveries/{profile}/: {value}")
    return path


def _pinned(record: dict) -> bool:
    return "sha256" in record


def _record(record: dict, name: str, *, mode: bool = False) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Invalid runtime file record: {name}")
    if ("size_bytes" in record or "sha256" in record) and (
            type(record.get("size_bytes")) is not int
            or record["size_bytes"] < 0 or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in record["sha256"])):
        raise ValueError(f"Invalid runtime file record: {name}")
    if mode and (type(record.get("mode")) is not int or not 0 <= record["mode"] <= 0o777):
        raise ValueError(f"Invalid regular-file mode: {name}")


def _link_destination(name: str, target: str, profile: str = "g1") -> str:
    if (not isinstance(target, str) or not target or "\\" in target or "\0" in target
            or PurePosixPath(target).is_absolute()):
        raise ValueError(f"Runtime symlink must have a relative target: {name}")
    destination = posixpath.normpath(str(PurePosixPath(name).parent / target))
    _runtime_path(destination, profile)
    return destination


def _resolved_link(name: str, links: dict, profile: str = "g1") -> str:
    current, visited = name, set()
    while True:
        if current in visited:
            raise ValueError(f"Cyclic runtime symlink: {name}")
        visited.add(current)
        prefix = next((str(parent) for parent in (PurePosixPath(current), *PurePosixPath(current).parents)
                       if str(parent) in links), None)
        if prefix is None:
            return current
        suffix = PurePosixPath(current).relative_to(prefix)
        current = posixpath.normpath(str(PurePosixPath(_link_destination(prefix, links[prefix], profile)) / suffix))
        _runtime_path(current, profile)


def validate_manifest(data: dict) -> dict:
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Unsupported runtime distribution schema")
    profile = delivery_profile(data)
    repository = data.get("repository")  # optional: without one, archives come from the asset library only
    if repository is not None and not isinstance(repository, dict):
        raise ValueError("Invalid runtime repository")
    revision = (repository or {}).get("revision")
    if repository is not None and (
            repository.get("type") != "dataset" or not isinstance(repository.get("id"), str)
            or not repository["id"] or not isinstance(revision, str) or len(revision) != 40
            or any(char not in "0123456789abcdef" for char in revision)):
        raise ValueError("Runtime repository must have a pinned full commit revision")
    bundles = data.get("bundles")
    if not isinstance(bundles, list):
        raise ValueError("Runtime manifest needs a bundles list")
    files, links, archives = {}, {}, set()
    for bundle in bundles:
        if not isinstance(bundle, dict):
            raise ValueError("Invalid runtime bundle")
        _bundle_path(bundle.get("path"), profile)
        _record(bundle, bundle["path"])
        if bundle["path"] in archives:
            raise ValueError(f"Duplicate runtime bundle: {bundle['path']}")
        archives.add(bundle["path"])
        if not isinstance(bundle.get("files"), dict) or not isinstance(bundle.get("symlinks"), dict):
            raise ValueError("Runtime bundle needs files and symlinks mappings")
        for name, record in bundle["files"].items():
            _runtime_path(name, profile)
            _record(record, name, mode=True)
            if name in files and files[name] != record:
                raise ValueError(f"Conflicting runtime file records: {name}")
            files[name] = record
        for name, target in bundle["symlinks"].items():
            _runtime_path(name, profile)
            _link_destination(name, target, profile)
            if name in links and links[name] != target:
                raise ValueError(f"Conflicting runtime symlink records: {name}")
            links[name] = target
    if files.keys() & links.keys():
        raise ValueError("A runtime path cannot be both a regular file and a symlink")
    for name in files.keys() | links.keys():
        if any(str(parent) in files or str(parent) in links for parent in PurePosixPath(name).parents):
            raise ValueError(f"Runtime entry has a file or symlink as a parent: {name}")
    for name in links:
        _resolved_link(name, links, profile)
    return data


def load_manifest(path: Path) -> dict:
    return validate_manifest(json.loads(path.read_text()))


def _target(root: Path, name: str, *, runtime: bool = True, profile: str = "g1") -> Path:
    relative = _runtime_path(name, profile) if runtime else _relative(name)
    path = root.joinpath(*relative.parts)
    for parent in path.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError(f"Runtime destination has a symlink parent; preserved unchanged: {name}")
    if not path.parent.resolve().is_relative_to(root):
        raise ValueError(f"Runtime destination escapes checkout: {name}")
    return path


def _check_local(path: Path, record: dict) -> bool:
    if matches_file(path, record):
        return True
    if (path.exists() or path.is_symlink()) and not matches_lfs_pointer(path, record):
        raise ValueError(f"Local runtime file differs from pinned release; preserved unchanged: {path}")
    return False


def _executable_ready(path: Path, record: dict) -> bool:
    """Data files keep local permissions; delivered programs must be executable by this user."""
    return not record["mode"] & 0o111 or os.access(path, os.X_OK)


def _write_file(root: Path, name: str, record: dict, stream, profile: str = "g1") -> None:
    target = _target(root, name, profile=profile)
    target.parent.mkdir(parents=True, exist_ok=True)
    _target(root, name, profile=profile)
    staging = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".runtime_asset_", delete=False) as output:
            staging = Path(output.name)
            digest, size = hashlib.sha256(), 0
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
                output.write(block)
        if _pinned(record) and (size != record["size_bytes"] or digest.hexdigest() != record["sha256"]):
            raise ValueError(f"Runtime member failed SHA-256 verification: {name}")
        if not _pinned(record) and size == 0:
            raise ValueError(f"Runtime member is empty: {name}")
        os.chmod(staging, record["mode"])
        target = _target(root, name, profile=profile)
        if _check_local(target, record):
            if not _executable_ready(target, record):
                os.chmod(target, record["mode"])
        else:
            os.replace(staging, target)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def _archive_members(archive: tarfile.TarFile, bundle: dict, profile: str = "g1") -> dict:
    members = {}
    for member in archive.getmembers():
        _runtime_path(member.name, profile)
        if member.name in members:
            raise ValueError(f"Duplicate runtime archive member: {member.name}")
        members[member.name] = member
        if member.name in bundle["files"]:
            record = bundle["files"][member.name]
            if not member.isfile() or (_pinned(record) and member.size != record["size_bytes"]):
                raise ValueError(f"Invalid regular runtime archive member: {member.name}")
        elif member.name in bundle["symlinks"]:
            if not member.issym() or member.linkname != bundle["symlinks"][member.name]:
                raise ValueError(f"Invalid runtime archive symlink: {member.name}")
        else:
            raise ValueError(f"Unlisted runtime archive member: {member.name}")
    absent = bundle["files"].keys() - members.keys()
    if absent:
        raise ValueError(f"Runtime archive is missing declared files: {sorted(absent)[0]}")
    return members


def _get_archive(bundle: dict, repository: dict, root: Path, reuse_roots: tuple[Path, ...],
                 offline: bool, download: Callable | None, counts: dict) -> Path | None:
    cache_name = "cache/asset_downloads/" + bundle["path"]
    cached = _target(root, cache_name, runtime=False)
    if cached.exists() or cached.is_symlink():
        if not matches_file(cached, bundle):
            raise ValueError(f"Cached runtime archive failed verification; preserved unchanged: {cached}")
        counts["cached_bundles"] += 1
        return cached
    for checkout in reuse_roots:
        candidate = _target(checkout, cache_name, runtime=False)
        if matches_file(candidate, bundle):
            counts["reused_bundles"] += 1
            return candidate
    if offline:
        return None
    if repository is None and download is None:
        raise FileNotFoundError(f"{cache_name}: absent; install the asset library (scripts/g1.sh --download)")
    cached.parent.mkdir(parents=True, exist_ok=True)
    if download is None:
        from huggingface_hub import hf_hub_download

        def download(name, remote, staging):
            return Path(hf_hub_download(repo_id=remote["id"], repo_type=remote["type"],
                                       revision=remote["revision"], filename=name, local_dir=staging))
    with tempfile.TemporaryDirectory(dir=cached.parent, prefix=".runtime_download_") as directory:
        fetched = Path(download(bundle["path"], repository, Path(directory)))
        if not fetched.resolve().is_relative_to(Path(directory).resolve()) or not matches_file(fetched, bundle):
            raise ValueError(f"Downloaded runtime archive failed verification: {bundle['path']}")
        cached = _target(root, cache_name, runtime=False)
        if cached.exists() or cached.is_symlink():
            if not matches_file(cached, bundle):
                raise ValueError(f"Runtime archive appeared with different content: {cached}")
        else:
            os.replace(fetched, cached)
    counts["downloaded_bundles"] += 1
    return cached


def install(manifest: dict, root: Path, *, check_only: bool = False, offline: bool = False,
            reuse_roots: tuple[Path, ...] = (), download: Callable | None = None) -> dict[str, int]:
    validate_manifest(manifest)
    profile = delivery_profile(manifest)
    root = root.resolve()
    reuse_roots = tuple(path.resolve() for path in reuse_roots)
    files = {name: record for bundle in manifest["bundles"] for name, record in bundle["files"].items()}
    links = {name: target for bundle in manifest["bundles"] for name, target in bundle["symlinks"].items()}
    counts = dict(verified=0, installed=0, reused=0, downloaded_bundles=0, cached_bundles=0,
                  reused_bundles=0, links_verified=0, links_created=0, modes_repaired=0, missing=0)
    pending, wrong_modes, pending_links = set(), [], []
    for name, record in files.items():
        target = _target(root, name, profile=profile)
        if _check_local(target, record):
            counts["verified"] += 1
            if not _executable_ready(target, record):
                wrong_modes.append(name)
        else:
            pending.add(name)
    for name, value in links.items():
        target = _target(root, name, profile=profile)
        if target.is_symlink() and os.readlink(target) == value:
            counts["links_verified"] += 1
        elif target.exists() or target.is_symlink():
            raise ValueError(f"Local runtime symlink differs; preserved unchanged: {target}")
        else:
            pending_links.append(name)
    if check_only:
        missing = sorted(pending | set(wrong_modes) | set(pending_links))
        if missing:
            raise FileNotFoundError(f"{len(missing)} runtime entries absent or incomplete; first: {missing[0]}")
        _verify_links(root, links, profile)
        return counts
    for name in wrong_modes:
        target = _target(root, name, profile=profile)
        if not _check_local(target, files[name]):
            raise ValueError(f"Runtime file changed during installation: {name}")
        os.chmod(target, files[name]["mode"])
        counts["modes_repaired"] += 1
    for name in sorted(pending.copy()):
        for checkout in reuse_roots:
            candidate = _target(checkout, name, profile=profile)
            if matches_file(candidate, files[name]):
                with candidate.open("rb") as stream:
                    _write_file(root, name, files[name], stream, profile)
                counts["reused"] += 1
                pending.remove(name)
                break
    for bundle in manifest["bundles"]:
        needed = pending & bundle["files"].keys()
        if not needed:
            continue
        archive_path = _get_archive(bundle, manifest.get("repository"), root, reuse_roots, offline, download, counts)
        if archive_path is None:
            continue
        with tarfile.open(archive_path, "r:*") as archive:
            members = _archive_members(archive, bundle, profile)
            for name in sorted(needed):
                with archive.extractfile(members[name]) as stream:
                    _write_file(root, name, files[name], stream, profile)
                pending.remove(name)
                counts["installed"] += 1
    if pending:
        counts["missing"] = len(pending)
        raise FileNotFoundError(f"{len(pending)} runtime files absent; first: {sorted(pending)[0]}")
    for name in links:
        endpoint = _target(root, _resolved_link(name, links, profile), profile=profile)
        if not endpoint.exists() or not endpoint.resolve().is_relative_to(root):
            raise ValueError(f"Runtime symlink has a missing or escaping target: {name}")
    for name in pending_links:
        target = _target(root, name, profile=profile)
        target.parent.mkdir(parents=True, exist_ok=True)
        _target(root, name, profile=profile)
        if target.is_symlink() and os.readlink(target) == links[name]:
            continue
        if target.exists() or target.is_symlink():
            raise ValueError(f"Runtime symlink appeared during installation; preserved unchanged: {target}")
        target.symlink_to(links[name])
        counts["links_created"] += 1
    _verify_links(root, links, profile)
    return counts


def _verify_links(root: Path, links: dict, profile: str = "g1") -> None:
    for name in links:
        target = _target(root, name, profile=profile)
        resolved = target.resolve()
        if not resolved.is_relative_to(root) or not resolved.exists():
            raise ValueError(f"Runtime symlink has a missing or escaping target: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--check", action="store_true", help="Verify without network or writes")
    parser.add_argument("--offline", action="store_true", help="Use only local files and archive caches")
    parser.add_argument("--reuse-from", action="append", type=Path, default=[])
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    counts = install(manifest, PROJECT_ROOT, check_only=args.check, offline=args.offline,
                     reuse_roots=tuple(args.reuse_from))
    print(json.dumps({"bundles": len(manifest["bundles"]), **counts}))


if __name__ == "__main__":
    main()
