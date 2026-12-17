"""Inspect and validate the pinned Isaac Lab source checkout."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .lock import EXPECTED_ISAACLAB_COMMIT, EXPECTED_ISAACLAB_LOCK_SHA256


@dataclass(frozen=True)
class CheckoutStatus:
    """The immutable-source properties observed for one checkout."""

    head: str
    branch: str
    dirty: bool
    uv_lock_sha256: str


def _git(checkout: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), *arguments],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


def inspect_checkout(path: Path) -> CheckoutStatus:
    """Return checkout state without changing the repository."""
    checkout = Path(path)
    digest = hashlib.sha256()
    with (checkout / "uv.lock").open("rb") as lock_file:
        for block in iter(lambda: lock_file.read(1024 * 1024), b""):
            digest.update(block)
    uv_lock_sha256 = digest.hexdigest()
    return CheckoutStatus(
        head=_git(checkout, "rev-parse", "HEAD"),
        branch=_git(checkout, "branch", "--show-current"),
        dirty=bool(_git(checkout, "status", "--porcelain")),
        uv_lock_sha256=uv_lock_sha256,
    )


def assert_checkout(path: Path) -> CheckoutStatus:
    """Return the checkout status or reject any source-contract drift."""
    status = inspect_checkout(path)
    errors: list[str] = []
    if status.head != EXPECTED_ISAACLAB_COMMIT:
        errors.append(
            f"HEAD: expected {EXPECTED_ISAACLAB_COMMIT}, observed {status.head}"
        )
    if status.branch != "":
        errors.append(f"branch: expected detached HEAD, observed {status.branch}")
    if status.dirty:
        errors.append("dirty: expected false, observed true")
    if status.uv_lock_sha256 != EXPECTED_ISAACLAB_LOCK_SHA256:
        errors.append(
            "uv.lock SHA-256: expected "
            f"{EXPECTED_ISAACLAB_LOCK_SHA256}, observed {status.uv_lock_sha256}"
        )
    if errors:
        raise ValueError("; ".join(errors))
    return status


def main(argv: Sequence[str] | None = None) -> int:
    """Validate one checkout and print its observed status as JSON."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print("ERROR: expected exactly one checkout path", file=sys.stderr)
        return 2
    try:
        status = assert_checkout(Path(arguments[0]))
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(status), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
