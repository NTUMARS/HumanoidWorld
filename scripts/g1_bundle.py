#!/usr/bin/env python3
"""Create, check or install a local G1 asset snapshot without network access.

The inclusion list has one repository-relative path per line. A directory selects
all its descendants. Omit comments and blank lines or prefix comments with '#'.
Create writes g1-bundle.json and payload/<path> for regular files only. Check
and install also accept a HumanoidWorld_assets checkout with the pair extras
at their repository-relative paths, pinned by both locks in this code checkout.
Use --link only for immutable local rehearsals. Hard links share an inode, so
editing either copy in place would change both. Normal copies are independent.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INDEX = "g1-bundle.json"
RELEASE_LOCKS = (
    "evaluation/assets/humanoidworld.lock.json",
    "evaluation/assets/g1-pair-extras.lock.json",
)
CHUNK = 4 * 1024 * 1024
LFS = b"version https://git-lfs.github.com/spec/v1"
PYTHON_LIB = "whole_body_controller/runtime/python/lib/python3.12/"
# These public SDK/stdlib components have names normally reserved for private
# material. Accept only the exact files pinned in runtime_distribution.json.
SDK = {
    "whole_body_controller/runtime/cyclonedds/include/dds/ddsi/ddsi_cfgelems.h":
        "6214072f854e0cdd23b82e3c747980af998b98388a115f785f5054e94cdb62b7",
    "whole_body_controller/runtime/cyclonedds/include/dds/security/core/shared_secret.h":
        "2f62b3316409e5d015aab1372ca1f57a274d21cb55a77e9643a871efe3e10c6e",
    PYTHON_LIB + "secrets.py": "277000574358a6ecda4bb40e73332ae81a3bc1c8e1fa36f50e5c6a7d4d3f0f17",
    PYTHON_LIB + "site-packages/pip/_vendor/certifi/cacert.pem":
        "2089fc5a25836401faee99f722460b01b393999746a0fb817943666d6ecc0458",
    PYTHON_LIB + "venv/__init__.py": "976ba2fbc7b22cd2ed315d679aef096d8ddadebbc65492cf892ff29e41860c58",
    PYTHON_LIB + "venv/__main__.py": "722537c68c0622f8293d39bb6ab1288f3637d8dc45d6f9aae96e49af8145ca36",
    PYTHON_LIB + "venv/scripts/common/Activate.ps1": "3795a060dea7d621320d6d841deb37591fadf7f5592c5cb2286f9867af0e91df",
    PYTHON_LIB + "venv/scripts/common/activate": "aba58c76034e4c5ddf9e2351070827d3082606c302d0174d387d2b7e97811b0b",
    PYTHON_LIB + "venv/scripts/posix/activate.csh": "2b48fcd78f4a7f4437caa76284030d69969be6e56c25cc8acc8c9610bc8ecfcc",
    PYTHON_LIB + "venv/scripts/posix/activate.fish": "179d0e20caf4c36d0c6a4457c487dceb51bd5bd379939362b76759ef324c7930",
}
SDK_DIRS = {str(p) for n in SDK for p in PurePosixPath(n).parents if str(p).startswith(PYTHON_LIB + "venv")}
METADATA = {
    ".git", ".gitmodules", ".gitconfig", ".git-credentials", ".ssh", ".netrc",
    ".aws", ".azure", ".config", ".gnupg", ".docker", ".cache", ".huggingface",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox",
    "node_modules", "venv", "virtualenv", "pyvenv.cfg", "conda-meta", ".conda",
    "stored_tokens", ".pypirc", ".npmrc", ".bash_history", ".zsh_history",
    "id_rsa", "id_dsa", "id_ed25519", "id_ecdsa", "authorized_keys", "known_hosts",
    "project.env", "service_account.json", "service-account.json",
}
PRIVATE_NAME = re.compile(
    r"(^|[._-])(secrets?|credentials?|passwords?|passwd|private[._-]?keys?|api[._-]?keys?|"
    r"(?:hf|access|auth|github|refresh)[._-]?tokens?)(?:$|[._-])"
)
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
    rb"(?:hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{30,}|"
    rb"github_pat_[A-Za-z0-9_]{40,}|sk-[A-Za-z0-9_-]{32,}|(?:AKIA|ASIA)[A-Z0-9]{16})"
)


def refuse(condition, message):
    if condition:
        raise ValueError(message)


def valid_name(name):
    """Only canonical, portable ASCII relative paths are accepted."""
    if isinstance(name, str) and (name in SDK or name in SDK_DIRS):
        return name
    refuse(not isinstance(name, str) or not name or not name.isascii() or not name.isprintable()
           or any(c in name for c in '\\:*?"<>|') or len(name) > 4096,
           "Expected a printable ASCII repository-relative path")
    parts = name.lower().split("/")
    for part in parts:
        refuse(not part or part in (".", "..") or part != part.strip() or part.endswith(".")
               or re.fullmatch(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part),
               f"Invalid path component in {name!r}")
        refuse(part in METADATA or part.startswith((".env", ".venv", "models--", "datasets--", "spaces--"))
               or part.endswith((".pem", ".pfx", ".p12", ".key", ".pyc", ".pyo", ".env", ".kdbx"))
               or part in ("token", "token.txt", "token.json", ".token", "tokens.json")
               or PRIVATE_NAME.search(part), f"Private or machine-specific path rejected: {name!r}")
    refuse(any(a in {"cache", "huggingface", "hf", "hf_cache"} and
               b in {"huggingface", "hub", "xet", "blobs", "snapshots", "hf_home", "hf_cache"}
               for a, b in zip(parts, parts[1:])), f"Hub cache metadata rejected: {name!r}")
    return name


def symlink_target(name, target):
    refuse(not isinstance(target, str) or not target or target.startswith(("/", "\\"))
           or "\\" in target or ":" in target, f"Expected a relative link: {name}")
    parts = name.split("/")[:-1]
    suffix = []
    for item in target.split("/"):
        if item in ("", "."):
            continue
        if item == "..":
            refuse(bool(suffix) or not parts, f"Unsafe parent traversal in link: {name}")
            parts.pop()
        else:
            suffix.append(item)
    return valid_name("/".join(parts + suffix))


def link_record(name, target):
    symlink_target(name, target)
    data = target.encode("ascii")
    return dict(type="symlink", target=target, size_bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(), mode=0o777)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def is_alias(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def location(path, *, optional=False):
    path = Path(os.path.abspath(path))
    refuse(path == path.parent, "A filesystem root cannot be used as a release or bundle")
    for part in reversed((path, *path.parents)):
        refuse(is_alias(part), f"Symlink or junction in root path: {part}")
    if not optional or path.exists():
        refuse(not path.is_dir(), f"Directory not found: {path}")
    return path


def info(path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def safe_path(root, name, checked=None):
    path = root
    for part in name.split("/")[:-1]:
        path /= part
        if checked is not None and path in checked:
            continue
        meta = info(path)
        refuse(meta and (not stat.S_ISDIR(meta.st_mode) or (os.name == "nt" and is_alias(path))),
               f"Unsafe parent directory: {path}")
        if checked is not None:
            checked.add(path)
    return root / name


def cache_roots(args):
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    roots = [home / "hub", *args.hf_cache]
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(variable):
            roots.append(Path(os.environ[variable]))
    bundle = args.bundle
    if bundle.parent.name == "snapshots" and re.fullmatch("[a-f0-9]{40}", bundle.name):
        roots.append(bundle.parents[2])
    return tuple(r.resolve() for r in roots if r != r.parent)


def blob(path, caches):
    """Allow a read-only HF blob alias, never a directory or an arbitrary external symlink."""
    destination = path.resolve(strict=True)
    for cache in caches:
        if not destination.is_relative_to(cache):
            continue
        parts = destination.relative_to(cache).parts
        if (len(parts) == 3 and parts[0].startswith(("datasets--", "models--", "spaces--"))
                and parts[1] == "blobs" and re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", parts[2])
                and destination.is_file()):
            return destination
    raise ValueError(f"External link is not a trusted Hub blob: {path}")


def read_source(path, caches):
    meta = path.lstat()
    if stat.S_ISLNK(meta.st_mode):
        return blob(path, caches)
    refuse(not stat.S_ISREG(meta.st_mode), f"Expected a regular file: {path}")
    return path


def discover(root, include, caches):
    records, paths = {}, {}
    todo = set()
    for number, line in enumerate(include.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#"):
            name = valid_name(line.removesuffix("/"))
            refuse(name == "cache",
                   f"Select explicit cache subdirectories on line {number}")
            todo.add(name)
    seen, checked = set(), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        valid_name(name)
        source = safe_path(root, name, checked)
        meta = source.lstat()
        if stat.S_ISLNK(meta.st_mode):
            target = os.readlink(source).replace(os.sep, "/")
            try:
                records[name] = link_record(name, target)
                continue
            except ValueError:
                source = blob(source, caches)
                meta = source.lstat()
        if stat.S_ISDIR(meta.st_mode):
            refuse(os.name == "nt" and is_alias(source), f"Unsupported junction: {name}")
            checked.add(source)
            records[name] = dict(type="directory", mode=stat.S_IMODE(meta.st_mode))
            todo.update(f"{name}/{p.name}" for p in source.iterdir())
        elif stat.S_ISREG(meta.st_mode):
            paths[name] = source
            records[name] = dict(type="file", mode=stat.S_IMODE(meta.st_mode), size_bytes=meta.st_size,
                                 sha256=SDK.get(name, "0" * 64))
        else:
            raise ValueError(f"Missing or unsupported source: {name}")
    return dict(sorted(records.items())), paths


def validate(files):
    refuse(not isinstance(files, dict) or not files, "Expected a nonempty 'files' mapping")
    dirs = set()
    aliases = {}
    edges = {}
    for name, rec in files.items():
        valid_name(name)
        refuse(not isinstance(rec, dict), f"Invalid record: {name}")
        kind = rec.get("type")
        refuse(name in SDK and (kind != "file" or rec.get("sha256") != SDK[name]),
               f"Unrecognized SDK file: {name}")
        refuse(name in SDK_DIRS and kind != "directory", f"Expected an SDK directory: {name}")
        bits = rec.get("mode")
        refuse(type(bits) is not int or not 0 <= bits <= 0o777, f"Invalid permissions: {name}")
        if kind == "file":
            refuse(set(rec) != {"type", "size_bytes", "sha256", "mode"}
                   or type(rec["size_bytes"]) is not int or rec["size_bytes"] < 0
                   or not isinstance(rec["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", rec["sha256"]),
                   f"Invalid file record: {name}")
        elif kind == "directory":
            refuse(set(rec) != {"type", "mode"}, f"Invalid directory record: {name}")
            dirs.add(name)
        elif kind == "symlink":
            refuse(rec != link_record(name, rec.get("target")), f"Invalid link record: {name}")
            aliases[name] = symlink_target(name, rec["target"])
        else:
            raise ValueError(f"Unsupported record type: {name}")
        child = name
        for parent in PurePosixPath(name).parents:
            if str(parent) == ".":
                break
            dirs.add(str(parent))
            edges.setdefault(str(parent), set()).add(child)
            child = str(parent)
    for name in dirs:
        refuse(name in files and files[name]["type"] != "directory", f"Non-directory ancestor: {name}")
    known = dirs | files.keys()
    for name, dest in aliases.items():
        refuse(dest not in known, f"Link destination missing from bundle: {name}")
        edges[name] = (dest,)
    visiting, done = set(), set()

    def visit(name):
        if name in done:
            return
        refuse(name in visiting, f"Link cycle through {name}")
        visiting.add(name)
        for other in edges.get(name, ()):
            visit(other)
        visiting.remove(name)
        done.add(name)

    for name in aliases:
        visit(name)
    return dirs, aliases


def scan(path, out=None, *, publishing=True):
    """One sequential pass with bounded memory. Never echo a matched secret."""
    digest = hashlib.sha256()
    total, tail = 0, b""
    flagged = False
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            if not total:
                refuse(block.startswith(LFS), f"Unmaterialized Git LFS pointer: {path}")
            # Detect credentials before publication. Installation always verifies all bytes
            # against the published SHA-256 and does not transmit any payload.
            if publishing:
                flagged = flagged or bool(SECRET.search(tail + block))
                tail = block[-256:]
            digest.update(block)
            total += len(block)
            if out is not None:
                out.write(block)
    # CycloneDDS embeds a truncated PEM example in its API documentation.
    # Only accept that exact upstream file, never a matching prefix or filename.
    example = SDK["whole_body_controller/runtime/cyclonedds/include/dds/ddsi/ddsi_cfgelems.h"]
    refuse(flagged and digest.hexdigest() != example, f"Potential secret in {path}")
    return total, digest.hexdigest()


def unique(pairs):
    result = {}
    for key, val in pairs:
        refuse(key in result, f"Duplicate manifest key: {key!r}")
        result[key] = val
    return result


def read_manifest(index):
    refuse(index.stat().st_size > 128 * 1024**2, "Manifest too large")
    raw = index.read_bytes()
    refuse(raw.startswith(LFS), "The manifest is a Git LFS pointer")
    return json.loads(raw, object_pairs_hook=unique)


def load_bundle(bundle, caches):
    doc = read_manifest(read_source(bundle / INDEX, caches))
    refuse(not isinstance(doc, dict) or set(doc) != {"schema_version", "notes", "files"}
           or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
           or not isinstance(doc["notes"], list) or not all(isinstance(x, str) for x in doc["notes"]),
           "Unsupported bundle schema")
    return doc


def load_native_files(*, base_only=False):
    """Read the selected locks from trusted code, independently of the downloaded files."""
    files = {}
    for lock in (RELEASE_LOCKS[:1] if base_only else RELEASE_LOCKS):
        doc = read_manifest(read_source(safe_path(ROOT, lock), ()))
        refuse(not isinstance(doc, dict) or not isinstance(doc.get("files"), dict)
               or type(doc.get("schema_version", 1)) is not int or doc.get("schema_version", 1) != 1,
               f"Unsupported release lock: {lock}")
        refuse(lock == RELEASE_LOCKS[0] and not doc["files"], f"Empty release lock: {lock}")
        for name, record in doc["files"].items():
            refuse(not isinstance(record, dict) or set(record) - {"sha256", "size_bytes", "mode"}
                   or type(record.get("size_bytes")) is not int or type(record.get("mode", 0o644)) is not int
                   or not isinstance(record.get("sha256"), str), f"Invalid file record in {lock}: {name}")
            normalized = {"type": "file", "mode": 0o644, **record}
            refuse(name in files and files[name] != normalized, f"Conflicting release locks: {name}")
            files[name] = normalized
    return files


def verify(path, rec, out=None):
    size, digest = scan(path, out, publishing=False)
    refuse((size, digest) != (rec["size_bytes"], rec["sha256"]),
           f"Size or SHA-256 mismatch: {path}")


def report(command, files, added=0, linked=0):
    regular = [rec for rec in files.values() if rec["type"] == "file"]
    print(json.dumps(dict(command=command, files=len(regular),
                          bytes=sum(r["size_bytes"] for r in regular),
                          symlinks=sum(r["type"] == "symlink" for r in files.values()),
                          added=added, hardlinked=linked)))


def hardlink(source, target, requested):
    if requested:
        try:
            os.link(source, target)
            return True
        except OSError as exc:
            if exc.errno not in {errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS,
                                 errno.EMLINK, errno.EPERM, errno.EACCES}:
                raise
    return False


def write_new(source, dest, rec, link, *, creating):
    """Write only to a fresh staging path. Never chmod a shared inode."""
    if not creating:
        link = link and mode(source) == rec["mode"]
    linked = hardlink(source, dest, link)
    if linked:
        count, digest = scan(dest, publishing=creating)
    else:
        with dest.open("xb") as stream:
            count, digest = scan(source, stream, publishing=creating)
        os.chmod(dest, rec["mode"])
    refuse(count != rec["size_bytes"], f"File size changed: {source}")
    if creating:
        rec["sha256"] = digest
    else:
        refuse(digest != rec["sha256"], f"SHA-256 mismatch: {source}")
    return linked


def exact_pointer(path, rec):
    expected = (LFS + b"\noid sha256:" + rec["sha256"].encode("ascii")
                + b"\nsize " + str(rec["size_bytes"]).encode("ascii"))
    with path.open("rb") as stream:
        return stream.read(256) in (expected, expected + b"\n")


def existing(target, name, rec, *, payload=False, required=False, pointers=None, checked=None):
    path = safe_path(target, name, checked)
    meta = info(path)
    if meta is None:
        refuse(required, f"Missing local file: {name}")
        return False
    if rec["type"] == "symlink":
        refuse(not stat.S_ISLNK(meta.st_mode) or os.readlink(path).replace(os.sep, "/") != rec["target"],
               f"Different link preserved: {name}")
    else:
        refuse(not stat.S_ISREG(meta.st_mode), f"Unsafe destination: {name}")
        if pointers is not None and 120 <= meta.st_size <= 160 and exact_pointer(path, rec):
            pointers.add(name)
            return False
        verify(path, rec)
        refuse(not payload and os.name != "nt" and stat.S_IMODE(meta.st_mode) != rec["mode"],
               f"Different permissions preserved: {name}")
    return True


def publish(stage, root, name, permissions, ready=None):
    """An exclusive link or exclusive create prevents replacement of an existing file."""
    target = root / name
    if ready is None or target.parent not in ready:
        safe_path(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        safe_path(root, name)
        if ready is not None:
            ready.add(target.parent)
    elif not stat.S_ISDIR(target.parent.lstat().st_mode):
        raise ValueError(f'Directory changed during publication: {target.parent}')
    if not hardlink(stage, target, True):
        # A filesystem without hard links still supports an exclusive file create.
        with stage.open("rb") as src, target.open("xb") as dst:
            for block in iter(lambda: src.read(CHUNK), b""):
                dst.write(block)
        os.chmod(target, permissions)


def create(args, caches):
    files, paths = discover(args.root, args.include, caches)
    validate(files)
    refuse(any(not note.isascii() or SECRET.search(note.encode()) for note in args.notes),
           "Notes must be ASCII and contain no credentials")
    bundle = args.bundle
    bundle.mkdir(parents=True, exist_ok=True)
    index = bundle / INDEX
    refuse(is_alias(index), f"Refusing to write through an alias: {index}")
    previous = load_bundle(bundle, caches) if index.exists() else None
    added, checked = {}, set()
    linked = 0
    with tempfile.TemporaryDirectory(dir=bundle, prefix=".bundle-stage-") as tmp:
        for name, rec in files.items():
            if rec["type"] != "file":
                continue
            key = "payload/" + name
            target = safe_path(bundle, key, checked)
            if info(target) is not None:
                size, rec["sha256"] = scan(paths[name])
                refuse(size != rec["size_bytes"], f"Source size changed: {name}")
                existing(bundle, key, rec, payload=True, checked=checked)
                continue
            stage = Path(tmp) / str(len(added))
            linked += write_new(paths[name], stage, rec, args.link, creating=True)
            added[key] = (stage, rec["mode"])
        validate(files)
        doc = dict(schema_version=1, notes=args.notes, files=files)
        refuse(previous is not None and doc != previous, "Different snapshot preserved. Use a new bundle directory.")
        raw = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("ascii")
        refuse(len(raw) > 128 * 1024**2, "Manifest too large")
        published = set()
        for key, (stage, bits) in added.items():
            publish(stage, bundle, key, bits, published)
        if previous is None:
            stage = Path(tmp) / INDEX
            stage.write_bytes(raw)
            publish(stage, bundle, INDEX, 0o644)
    report("create", files, len(added), linked)


def install_or_check(args, caches):
    bundle = args.bundle
    # lstat distinguishes an absent legacy index from a broken or unsafe link.
    if info(bundle / INDEX) is None:
        files = load_native_files(base_only=args.base_only)
        prefix = ""
    else:
        refuse(args.base_only, "--base-only requires a native HumanoidWorld_assets snapshot")
        files = load_bundle(bundle, caches)["files"]
        prefix = "payload/"
    directories, aliases = validate(files)
    root = args.root
    checking = args.command == "check"
    if checking and root is not None and not root.exists():
        print("Installation root does not exist. Checking the bundle only.", file=sys.stderr)
        root = None
    missing, mkdirs, pointers, checked = set(), set(), set(), set()
    if root is not None:
        if os.name == "nt":
            known = directories | files.keys()
            refuse(len({s.casefold() for s in known}) != len(known), "Windows path collision")
        for name in directories:
            path = safe_path(root, name, checked)
            meta = info(path)
            refuse(meta and (not stat.S_ISDIR(meta.st_mode) or (os.name == "nt" and is_alias(path))),
                   f"Conflicting directory preserved: {name}")
            checked.add(path)
            if meta is None:
                refuse(checking, f"Missing local directory: {name}")
                mkdirs.add(name)
        for name, rec in files.items():
            if rec["type"] != "directory" and not existing(
                    root, name, rec, required=checking, pointers=None if checking else pointers, checked=checked):
                missing.add(name)
    if not checking:
        root.mkdir(parents=True, exist_ok=True)
    from contextlib import nullcontext
    temporary = (tempfile.TemporaryDirectory(dir=root, prefix=".bundle-install-")
                 if not checking and missing else nullcontext(None))
    added, linked = {}, 0
    with temporary as tmp:
        for name, rec in files.items():
            if rec["type"] != "file":
                continue
            source = read_source(safe_path(bundle, prefix + name, checked), caches)
            if name in missing:
                stage = Path(tmp) / str(len(added))
                linked += write_new(source, stage, rec, args.link, creating=False)
                added[name] = stage
            else:
                verify(source, rec)
        if not checking:
            for name in sorted(mkdirs):
                safe_path(root, name).mkdir()
            published = set()
            for name, stage in added.items():
                if name in pointers:
                    dest = safe_path(root, name)
                    refuse(not stat.S_ISREG(dest.lstat().st_mode) or not exact_pointer(dest, files[name]),
                           f"Git LFS pointer changed during installation: {name}")
                    os.replace(stage, dest)
                else:
                    publish(stage, root, name, files[name]["mode"], published)
            for name in sorted(missing & aliases.keys()):
                final = aliases[name]
                while final in aliases:
                    final = aliases[final]
                safe_path(root, name).symlink_to(files[name]["target"], target_is_directory=final in directories)
            for name in sorted(mkdirs, reverse=True):
                if name in files:
                    path = safe_path(root, name)
                    refuse(is_alias(path), f"Directory replaced while installing: {name}")
                    os.chmod(path, files[name]["mode"])
    report(args.command, files, len(added), linked)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("create", "check", "install"):
        p = sub.add_parser(command)
        p.add_argument("--root", type=Path, default=None if command == "check" else ROOT,
                       help="Repository root. Omit on check to verify the snapshot alone.")
        p.add_argument("--bundle", type=Path, required=True, help="Local HF checkout or snapshot directory")
        if command != "create":
            p.add_argument("--base-only", action="store_true",
                           help="Require only the published HumanoidWorld_assets files")
        p.add_argument("--hf-cache", type=Path, action="append", default=[],
                       help="Additional trusted Hub cache root containing datasets--*/blobs/ or models--*/blobs/")
        if command == "create":
            p.add_argument("--include", type=Path, required=True, help="One repository-relative path per line")
            p.add_argument("--notes", "--note", action="append", default=[], help="Optional ASCII release note")
        if command != "check":
            p.add_argument("--link", action="store_true",
                           help="Hard-link immutable files on the same filesystem for read-only rehearsals")
    args = parser.parse_args(argv)
    try:
        args.bundle = location(args.bundle, optional=args.command == "create")
        if args.root is not None:
            args.root = location(args.root, optional=args.command != "create")
            refuse(args.bundle.is_relative_to(args.root) or args.root.is_relative_to(args.bundle),
                   "The snapshot and release directories must be separate")
        caches = cache_roots(args)
        if args.command == "create":
            create(args, caches)
        else:
            install_or_check(args, caches)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Bundle error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
