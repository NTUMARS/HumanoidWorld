"""Install only the files required by selected scenes from the pinned HF asset repo.

Existing files are never downloaded or overwritten; a Git LFS pointer is replaced by its payload.
A record may carry ``size_bytes`` and ``sha256`` (checkpoints, runtime archives): then an existing
file must match them, so an installation cannot silently destroy local edits. A manifest may also
list plain paths, which are only checked to be present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "assets/distribution.json"
LFS_POINTER = re.compile(
    rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (0|[1-9][0-9]*)\n?\Z"
)


def _asset_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or "\\" in value:
        raise ValueError(f"Invalid asset path: {value!r}")
    path = PurePosixPath(value)
    if (not path.parts or path.parts[0] != "assets" or str(path) != value
            or any(part in ("", ".", "..") for part in path.parts)):
        raise ValueError(f"Asset path must be inside assets/: {value!r}")
    return path


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported asset distribution schema")
    repository = data.get("repository")  # optional: without one, files come from the asset library only
    revision = (repository or {}).get("revision")
    if repository is not None and (
            repository.get("type") != "dataset" or not isinstance(repository.get("id"), str)
            or not isinstance(revision, str) or len(revision) != 40
            or any(char not in "0123456789abcdef" for char in revision)):
        raise ValueError("Asset repository must have a pinned full commit revision")
    files = data.get("files")
    scenes = data.get("scenes")
    if isinstance(files, list):
        files = data["files"] = {name: {} for name in files}
    if not isinstance(files, dict) or not isinstance(scenes, dict):
        raise ValueError("Asset manifest needs files and scenes mappings")
    for name, record in files.items():
        _asset_path(name)
        if not isinstance(record, dict) or ("sha256" in record and (
                type(record.get("size_bytes")) is not int or record["size_bytes"] < 0
                or not isinstance(record["sha256"], str) or len(record["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in record["sha256"]))):
            raise ValueError(f"Invalid file record: {name}")
    for scene, names in scenes.items():
        if not isinstance(scene, str) or not isinstance(names, list):
            raise ValueError("Invalid scene file list")
        for name in names:
            _asset_path(name)
            if name not in files:
                raise ValueError(f"Scene {scene} references missing manifest entry: {name}")
    return data


def matches_file(path: Path, record: dict) -> bool:
    if "sha256" not in record:  # a plain path: any real file will do
        return (not path.is_symlink() and path.is_file() and path.stat().st_size > 0
                and not LFS_POINTER.fullmatch(path.read_bytes()[:1024]))
    if path.is_symlink() or not path.is_file() or path.stat().st_size != record["size_bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == record["sha256"]


def is_bytecode_cache(name: str) -> bool:
    """A pinned __pycache__/*.pyc is Python's own cache: importing the module rewrites it (the
    installed source carries a new mtime), and some HF mirrors do not serve such paths, so it is
    neither compared nor fetched."""
    path = Path(name)
    return path.suffix == ".pyc" and path.parent.name == "__pycache__"


def matches_lfs_pointer(path: Path, record: dict) -> bool:
    """Only a pointer to the payload may be completed in place (an exact one when the record has a digest)."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024:
        return False
    pointer = LFS_POINTER.fullmatch(path.read_bytes())
    if pointer and "sha256" not in record:
        return True
    return bool(pointer and pointer[1].decode() == record["sha256"]
                and int(pointer[2]) == record["size_bytes"])


def selected_files(manifest: dict, scenes: list[str]) -> list[str]:
    unknown = sorted(set(scenes) - manifest["scenes"].keys())
    if unknown:
        raise ValueError(f"Unknown scene(s): {', '.join(unknown)}")
    return sorted({name for scene in scenes for name in manifest["scenes"][scene]})


def _target(root: Path, name: str) -> Path:
    path = root.joinpath(*_asset_path(name).parts)
    if not path.resolve().is_relative_to((root / "assets").resolve()):
        raise ValueError(f"Asset path escapes assets/: {name}")
    return path


def install(
    manifest: dict,
    scenes: list[str],
    root: Path,
    *,
    check_only: bool = False,
    offline: bool = False,
    reuse_roots: tuple[Path, ...] = (),
    download: Callable[[str, dict, Path], Path] | None = None,
) -> dict[str, int]:
    root = root.resolve()
    names = selected_files(manifest, scenes)
    counts = {"verified": 0, "reused": 0, "downloaded": 0, "missing": 0}
    missing = []
    for name in names:
        record = manifest["files"][name]
        target = _target(root, name)
        if is_bytecode_cache(name):
            counts["verified"] += 1
            continue
        if target.exists() or target.is_symlink():
            if matches_file(target, record):
                counts["verified"] += 1
                continue
            if not matches_lfs_pointer(target, record):
                raise ValueError(f"Local asset differs from the release; preserved unchanged: {target}")
        if check_only:
            missing.append(name)
            counts["missing"] += 1
            continue
        source = None
        for candidate_root in reuse_roots:
            candidate = _target(candidate_root.resolve(), name)
            if matches_file(candidate, record):
                source = candidate
                break
        if source is None and offline:
            missing.append(name)
            counts["missing"] += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.parent.resolve().is_relative_to((root / "assets").resolve()):
            raise ValueError(f"Asset destination escapes assets/: {target}")
        with tempfile.TemporaryDirectory(prefix=".asset_install_", dir=root / "assets") as temp:
            staging = Path(temp)
            if source is not None:
                fetched = staging / "payload"
                shutil.copyfile(source, fetched)
            else:
                if download is None and manifest.get("repository") is not None:
                    from huggingface_hub import hf_hub_download

                    def download(file_name: str, remote: dict, local_dir: Path) -> Path:
                        return Path(hf_hub_download(
                            repo_id=remote["id"], repo_type=remote["type"],
                            revision=remote["revision"], filename=file_name,
                            local_dir=local_dir,
                        ))
                if manifest.get("repository") is None and download is None:
                    raise FileNotFoundError(f"{name}: absent; install the asset library (scripts/g1.sh --download)")
                fetched = download(name, manifest.get("repository"), staging)
            if not matches_file(fetched, record):
                raise ValueError(f"Downloaded/reused asset failed verification: {name}")
            if target.exists() or target.is_symlink():
                if matches_file(target, record):
                    pass
                elif matches_lfs_pointer(target, record):
                    os.replace(fetched, target)
                else:
                    raise ValueError(f"Asset appeared with different content during install: {target}")
            else:
                os.replace(fetched, target)
            counts["reused" if source is not None else "downloaded"] += 1
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} asset(s) absent for {', '.join(scenes)}; first missing: {missing[0]}"
        )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", action="append", dest="scenes", help="Scene ID; repeat to install several")
    parser.add_argument("--all-scenes", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verify local files without network or writes")
    parser.add_argument("--offline", action="store_true", help="Reuse local files only; never contact HF")
    parser.add_argument("--reuse-from", action="append", type=Path, default=[], help="Another checkout with the same assets/ layout")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.all_scenes and args.scenes:
        parser.error("Use --all-scenes or --scene, not both")
    scenes = sorted(manifest["scenes"]) if args.all_scenes else args.scenes or ["eai_room_fridge_001"]
    counts = install(manifest, scenes, PROJECT_ROOT, check_only=args.check,
                     offline=args.offline, reuse_roots=tuple(args.reuse_from))
    print(json.dumps({"scenes": scenes, "files": len(selected_files(manifest, scenes)), **counts}))


if __name__ == "__main__":
    main()
