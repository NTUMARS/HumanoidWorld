"""Pure-Python validation and serialization for Newton runtime locks."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Mapping, Sequence


EXPECTED_SIMPLE_COMMIT = "7089306435d75368a113ca713c0c4dacdc76529e"
EXPECTED_ISAACLAB_COMMIT = "43b1d3d36ce4f669e2682bf16c5aba2f307dd4d7"
EXPECTED_NEWTON_COMMIT = "17c82b57c0cf369ee23baa776636fc633b82ccfa"
EXPECTED_ISAACLAB_LOCK_SHA256 = (
    "7ba2434430696074079d45bb0057f5e75ce4413f519ad5ea87fcf260f738d77e"
)
EXPECTED_VERSIONS = {
    "python": "3.12",
    "newton": "1.5.1",
    "warp-lang": "1.16.0",
    "mujoco": "3.11.0",
    "mujoco-warp": "3.11.0",
    "newton-usd-schemas": "0.4.1",
}
PROFILE_VERSIONS = {
    "kitless": {"ovrtx": "0.4.1.364340"},
    "isaac_rtx": {"isaacsim": "6.0.1.0"},
}
FORBIDDEN_PROFILE_DISTRIBUTIONS = {
    "kitless": ("isaacsim",),
    "isaac_rtx": ("ovrtx", "ovphysx"),
}
FORBIDDEN_PROFILE_LIBRARY_TOKENS = {
    "kitless": ("/isaac-sim/kit/",),
    "isaac_rtx": (
        "/site-packages/ovrtx/",
        "/site-packages/ovphysx/",
    ),
}

_IMAGE_ID_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_NORMALIZE_DISTRIBUTION = re.compile(r"[-_.]+")
_PROFILES = tuple(PROFILE_VERSIONS)


def _display(value: object) -> str:
    return str(value) if value is not None else "missing"


def _names(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(sorted(str(item) for item in value))


def _is_utc_timestamp(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.utcoffset() == timedelta(0)


def _serialized_probe_sha256(probe: Mapping[str, object]) -> str:
    serialized = json.dumps(probe, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).hexdigest()


def _normalized_distribution_name(name: str) -> str:
    return _NORMALIZE_DISTRIBUTION.sub("-", name).lower()


def validate_probe(profile: str, probe: Mapping[str, object]) -> tuple[str, ...]:
    """Return ordered contract violations for one runtime probe."""
    errors: list[str] = []

    if profile not in PROFILE_VERSIONS:
        errors.append(f"unsupported profile: {profile}")
    if probe.get("profile") != profile:
        errors.append(
            f"profile: expected {profile}, observed {_display(probe.get('profile'))}"
        )
    if probe.get("status") != "pass":
        errors.append(f"status: expected pass, observed {_display(probe.get('status'))}")
    if probe.get("cuda_available") is not True:
        errors.append("cuda_available must be true")
    if probe.get("mujoco_warp_imported") is not True:
        errors.append("mujoco_warp_imported must be true")
    if probe.get("warp_cuda_device") != "cuda:0":
        errors.append(
            "warp_cuda_device: expected cuda:0, "
            f"observed {_display(probe.get('warp_cuda_device'))}"
        )
    if probe.get("use_mujoco_cpu") is not False:
        errors.append("use_mujoco_cpu must be false")

    packages = probe.get("packages")
    package_values = packages if isinstance(packages, Mapping) else {}
    observed_forbidden_distributions = (
        package
        for package in FORBIDDEN_PROFILE_DISTRIBUTIONS.get(profile, ())
        if package in package_values
    )
    distributions = tuple(
        sorted(
            set(_names(probe.get("forbidden_distributions", ())))
            | set(observed_forbidden_distributions)
        )
    )
    if distributions:
        errors.append(f"forbidden distributions: {', '.join(distributions)}")
    libraries = _names(probe.get("forbidden_loaded_libraries", ()))
    if libraries:
        errors.append(f"forbidden loaded libraries: {', '.join(libraries)}")

    for field, expected in (
        ("simple_commit", EXPECTED_SIMPLE_COMMIT),
        ("isaaclab_commit", EXPECTED_ISAACLAB_COMMIT),
        ("isaaclab_uv_lock_sha256", EXPECTED_ISAACLAB_LOCK_SHA256),
    ):
        if probe.get(field) != expected:
            errors.append(
                f"{field}: expected {expected}, observed {_display(probe.get(field))}"
            )

    expected_packages = dict(EXPECTED_VERSIONS)
    expected_packages.update(PROFILE_VERSIONS.get(profile, {}))
    for package, expected in expected_packages.items():
        observed = package_values.get(package)
        if observed is None:
            errors.append(f"missing package: {package}")
        elif observed != expected:
            errors.append(
                f"{package}: expected {expected}, observed {_display(observed)}"
            )

    return tuple(errors)


@dataclass(frozen=True)
class RuntimeLock:
    """A validated pair of isolated, immutable runtime images."""

    collected_at_utc: str
    kitless_image_id: str
    isaac_rtx_image_id: str
    kitless_tag: str
    isaac_rtx_tag: str
    kitless_probe: Mapping[str, object]
    isaac_rtx_probe: Mapping[str, object]
    kitless_probe_sha256: str
    isaac_rtx_probe_sha256: str

    @classmethod
    def create(
        cls,
        *,
        kitless_image_id: str,
        isaac_rtx_image_id: str,
        kitless_tag: str,
        isaac_rtx_tag: str,
        kitless_probe: Mapping[str, object],
        isaac_rtx_probe: Mapping[str, object],
        kitless_probe_sha256: str | None = None,
        isaac_rtx_probe_sha256: str | None = None,
    ) -> RuntimeLock:
        image_ids = {
            "kitless": kitless_image_id,
            "isaac_rtx": isaac_rtx_image_id,
        }
        for profile, image_id in image_ids.items():
            if not isinstance(image_id, str) or _IMAGE_ID_PATTERN.fullmatch(image_id) is None:
                raise ValueError(
                    f"{profile} immutable image ID must match sha256:<64 lowercase hex>"
                )

        probes = {"kitless": kitless_probe, "isaac_rtx": isaac_rtx_probe}
        for profile, probe in probes.items():
            if not isinstance(probe, Mapping):
                raise ValueError(f"{profile} probe must be a mapping")
            errors = validate_probe(profile, probe)
            if errors:
                raise ValueError(f"{profile} probe is invalid: {'; '.join(errors)}")

        tags = {"kitless": kitless_tag, "isaac_rtx": isaac_rtx_tag}
        for profile, tag in tags.items():
            if not isinstance(tag, str) or not tag:
                raise ValueError(f"{profile} build tag must be a non-empty string")

        probe_hashes = {
            "kitless": (
                _serialized_probe_sha256(kitless_probe)
                if kitless_probe_sha256 is None
                else kitless_probe_sha256
            ),
            "isaac_rtx": (
                _serialized_probe_sha256(isaac_rtx_probe)
                if isaac_rtx_probe_sha256 is None
                else isaac_rtx_probe_sha256
            ),
        }
        for profile, probe_hash in probe_hashes.items():
            if _SHA256_PATTERN.fullmatch(probe_hash) is None:
                raise ValueError(f"{profile} probe SHA-256 must be 64 lowercase hex")

        return cls(
            collected_at_utc=datetime.now(timezone.utc).isoformat(),
            kitless_image_id=kitless_image_id,
            isaac_rtx_image_id=isaac_rtx_image_id,
            kitless_tag=kitless_tag,
            isaac_rtx_tag=isaac_rtx_tag,
            kitless_probe=copy.deepcopy(dict(kitless_probe)),
            isaac_rtx_probe=copy.deepcopy(dict(isaac_rtx_probe)),
            kitless_probe_sha256=probe_hashes["kitless"],
            isaac_rtx_probe_sha256=probe_hashes["isaac_rtx"],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "collected_at_utc": self.collected_at_utc,
            "status": "pass",
            "source": {
                "simple_commit": EXPECTED_SIMPLE_COMMIT,
                "isaaclab_commit": EXPECTED_ISAACLAB_COMMIT,
                "newton_commit": EXPECTED_NEWTON_COMMIT,
                "isaaclab_uv_lock_sha256": EXPECTED_ISAACLAB_LOCK_SHA256,
            },
            "expected_versions": {
                "common": dict(EXPECTED_VERSIONS),
                "profiles": {
                    profile: dict(versions)
                    for profile, versions in PROFILE_VERSIONS.items()
                },
            },
            "physics": {
                "backend": "newton_mjwarp",
                "use_mujoco_cpu": False,
                "use_mujoco_contacts": True,
            },
            "images": {
                "kitless": self._image_record(
                    "kitless",
                    self.kitless_tag,
                    self.kitless_image_id,
                    self.kitless_probe,
                    self.kitless_probe_sha256,
                ),
                "isaac_rtx": self._image_record(
                    "isaac_rtx",
                    self.isaac_rtx_tag,
                    self.isaac_rtx_image_id,
                    self.isaac_rtx_probe,
                    self.isaac_rtx_probe_sha256,
                ),
            },
        }

    @staticmethod
    def _image_record(
        profile: str,
        tag: str,
        image_id: str,
        probe: Mapping[str, object],
        probe_sha256: str,
    ) -> dict[str, object]:
        packages = probe.get("packages")
        return {
            "tag": tag,
            "immutable_reference": image_id,
            "image_id": image_id,
            "profile": profile,
            "packages": dict(packages) if isinstance(packages, Mapping) else {},
            "probe_sha256": probe_sha256,
        }


def assert_runtime_lock(payload: Mapping[str, object]) -> None:
    """Raise ``ValueError`` unless *payload* satisfies the runtime-lock contract."""
    errors: list[str] = []
    if payload.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if not _is_utc_timestamp(payload.get("collected_at_utc")):
        errors.append("collected_at_utc must be a UTC timestamp")
    if payload.get("status") != "pass":
        errors.append("status must be pass")

    source = payload.get("source")
    expected_source = {
        "simple_commit": EXPECTED_SIMPLE_COMMIT,
        "isaaclab_commit": EXPECTED_ISAACLAB_COMMIT,
        "newton_commit": EXPECTED_NEWTON_COMMIT,
        "isaaclab_uv_lock_sha256": EXPECTED_ISAACLAB_LOCK_SHA256,
    }
    if not isinstance(source, Mapping):
        errors.append("source must be a mapping")
    else:
        for field, expected in expected_source.items():
            if source.get(field) != expected:
                errors.append(
                    f"source.{field}: expected {expected}, "
                    f"observed {_display(source.get(field))}"
                )

    expected_versions = payload.get("expected_versions")
    expected_version_payload = {
        "common": EXPECTED_VERSIONS,
        "profiles": PROFILE_VERSIONS,
    }
    if expected_versions != expected_version_payload:
        errors.append("expected_versions must match the approved dependency versions")

    physics = payload.get("physics")
    if not isinstance(physics, Mapping):
        errors.append("physics must be a mapping")
    elif (
        physics.get("backend") != "newton_mjwarp"
        or physics.get("use_mujoco_cpu") is not False
        or physics.get("use_mujoco_contacts") is not True
    ):
        errors.append("physics must require newton_mjwarp with GPU MJWarp contacts")

    images = payload.get("images")
    if not isinstance(images, Mapping):
        errors.append("images must be a mapping")
    else:
        if set(images) != set(_PROFILES):
            errors.append("images must contain exactly kitless and isaac_rtx records")
        for profile in _PROFILES:
            image = images.get(profile)
            if not isinstance(image, Mapping):
                errors.append(f"images.{profile} must be a mapping")
                continue
            if image.get("profile") != profile:
                errors.append(f"images.{profile}.profile must be {profile}")
            if not isinstance(image.get("tag"), str) or not image.get("tag"):
                errors.append(f"images.{profile}.tag must be a non-empty string")
            image_id = image.get("immutable_reference")
            if not isinstance(image_id, str) or _IMAGE_ID_PATTERN.fullmatch(image_id) is None:
                errors.append(
                    f"images.{profile}.immutable_reference must be an immutable image ID"
                )
            serialized_image_id = image.get("image_id")
            if (
                not isinstance(serialized_image_id, str)
                or _IMAGE_ID_PATTERN.fullmatch(serialized_image_id) is None
            ):
                errors.append(
                    f"images.{profile}.image_id must be an immutable image ID"
                )
            elif serialized_image_id != image_id:
                errors.append(
                    f"images.{profile}.image_id must match immutable_reference"
                )
            probe_sha256 = image.get("probe_sha256")
            if (
                not isinstance(probe_sha256, str)
                or _SHA256_PATTERN.fullmatch(probe_sha256) is None
            ):
                errors.append(
                    f"images.{profile}.probe_sha256 must be 64 lowercase hex"
                )
            packages = image.get("packages")
            package_probe: Mapping[str, object] = {
                "profile": profile,
                "status": "pass",
                "cuda_available": True,
                "mujoco_warp_imported": True,
                "warp_cuda_device": "cuda:0",
                "use_mujoco_cpu": False,
                "forbidden_distributions": [],
                "forbidden_loaded_libraries": [],
                "simple_commit": EXPECTED_SIMPLE_COMMIT,
                "isaaclab_commit": EXPECTED_ISAACLAB_COMMIT,
                "isaaclab_uv_lock_sha256": EXPECTED_ISAACLAB_LOCK_SHA256,
                "packages": packages,
            }
            for error in validate_probe(profile, package_probe):
                if error.startswith("missing package:") or ": expected " in error:
                    errors.append(f"images.{profile}.{error}")

    if errors:
        raise ValueError("; ".join(errors))


def _read_json_object(path: Path, artifact_name: str) -> Mapping[str, object]:
    payload, _ = _read_json_artifact(path, artifact_name)
    return payload


def _read_json_artifact(
    path: Path, artifact_name: str
) -> tuple[Mapping[str, object], bytes]:
    serialized = path.read_bytes()
    payload = json.loads(serialized)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{artifact_name} JSON must contain an object")
    return payload, serialized


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            os.fchmod(stream.fileno(), 0o644)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _validate_final_probe(profile: str, probe: Mapping[str, object]) -> tuple[str, ...]:
    errors = list(validate_probe(profile, probe))
    if probe.get("use_mujoco_contacts") is not True:
        errors.append("use_mujoco_contacts must be true")
    if probe.get("renderer_config_imported") is not True:
        errors.append("renderer_config_imported must be true")
    if profile == "kitless" and probe.get("isaac_sim_tree_present") is not False:
        errors.append("kitless probe must not contain an Isaac Sim tree")
    if probe.get("forbidden_distributions") != []:
        errors.append("forbidden_distributions must be an empty list")
    if probe.get("forbidden_loaded_libraries") != []:
        errors.append("forbidden_loaded_libraries must be an empty list")

    installed = probe.get("installed_distributions")
    if not isinstance(installed, list) or not all(
        isinstance(name, str) for name in installed
    ):
        errors.append("installed_distributions must be a list of strings")
    else:
        normalized_installed = {
            _normalized_distribution_name(name) for name in installed
        }
        recomputed_distributions = tuple(
            sorted(
                distribution
                for distribution in FORBIDDEN_PROFILE_DISTRIBUTIONS[profile]
                if _normalized_distribution_name(distribution)
                in normalized_installed
            )
        )
        if _names(probe.get("forbidden_distributions")) != recomputed_distributions:
            errors.append(
                "forbidden_distributions contradicts installed_distributions"
            )

    loaded = probe.get("loaded_libraries")
    if not isinstance(loaded, list) or not all(
        isinstance(path, str) for path in loaded
    ):
        errors.append("loaded_libraries must be a list of strings")
    else:
        recomputed_tokens = tuple(
            sorted(
                token
                for token in FORBIDDEN_PROFILE_LIBRARY_TOKENS[profile]
                if any(token in path for path in loaded)
            )
        )
        if _names(probe.get("forbidden_loaded_libraries")) != recomputed_tokens:
            errors.append(
                "forbidden_loaded_libraries contradicts loaded_libraries"
            )

    if probe.get("collection_errors") != []:
        errors.append("collection_errors must be empty")
    if probe.get("gate_errors") != []:
        errors.append("gate_errors must be empty")
    if "error" not in probe:
        errors.append("error must be present and null")
    elif probe.get("error") is not None:
        errors.append("error must be null")
    return tuple(errors)


def _finalize_runtime_lock(
    build_path: Path,
    kitless_probe_path: Path,
    isaac_rtx_probe_path: Path,
    output_path: Path,
) -> None:
    build = _read_json_object(build_path, "build")
    kitless_probe, kitless_serialized = _read_json_artifact(
        kitless_probe_path, "kitless probe"
    )
    isaac_rtx_probe, isaac_rtx_serialized = _read_json_artifact(
        isaac_rtx_probe_path, "isaac_rtx probe"
    )

    if build.get("schema_version") != 1:
        raise ValueError("build.schema_version must be 1")
    source = build.get("source")
    expected_build_source = {
        "simple_commit": EXPECTED_SIMPLE_COMMIT,
        "isaaclab_commit": EXPECTED_ISAACLAB_COMMIT,
        "isaaclab_uv_lock_sha256": EXPECTED_ISAACLAB_LOCK_SHA256,
    }
    if not isinstance(source, Mapping):
        raise ValueError("build.source must be a mapping")
    for field, expected in expected_build_source.items():
        if source.get(field) != expected:
            raise ValueError(
                f"build.source.{field}: expected {expected}, "
                f"observed {_display(source.get(field))}"
            )

    images = build.get("images")
    if not isinstance(images, Mapping) or set(images) != set(_PROFILES):
        raise ValueError("build.images must contain exactly kitless and isaac_rtx")

    image_values: dict[str, tuple[str, str]] = {}
    for profile in _PROFILES:
        image = images.get(profile)
        if not isinstance(image, Mapping):
            raise ValueError(f"build.images.{profile} must be a mapping")
        image_id = image.get("image_id")
        if not isinstance(image_id, str) or _IMAGE_ID_PATTERN.fullmatch(image_id) is None:
            raise ValueError(
                f"{profile} immutable image ID must match sha256:<64 lowercase hex>"
            )
        tag = image.get("tag")
        if not isinstance(tag, str) or not tag:
            raise ValueError(f"{profile} build tag must be a non-empty string")
        image_values[profile] = (image_id, tag)

    probes = {"kitless": kitless_probe, "isaac_rtx": isaac_rtx_probe}
    for profile, probe in probes.items():
        if probe.get("schema_version") != 1:
            raise ValueError(f"{profile} probe.schema_version must be 1")
        if probe.get("image_id") != image_values[profile][0]:
            raise ValueError(f"{profile} probe image ID must match build.json")
        errors = _validate_final_probe(profile, probe)
        if errors:
            raise ValueError(f"{profile} probe is invalid: {'; '.join(errors)}")

    runtime_lock = RuntimeLock.create(
        kitless_image_id=image_values["kitless"][0],
        isaac_rtx_image_id=image_values["isaac_rtx"][0],
        kitless_tag=image_values["kitless"][1],
        isaac_rtx_tag=image_values["isaac_rtx"][1],
        kitless_probe=kitless_probe,
        isaac_rtx_probe=isaac_rtx_probe,
        kitless_probe_sha256=hashlib.sha256(kitless_serialized).hexdigest(),
        isaac_rtx_probe_sha256=hashlib.sha256(isaac_rtx_serialized).hexdigest(),
    )
    payload = runtime_lock.to_dict()
    assert_runtime_lock(payload)
    _write_json_atomic(output_path, payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage a Newton runtime lock.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    validate = subcommands.add_parser("validate", help="validate a runtime-lock JSON file")
    validate.add_argument("path", type=Path)
    finalize = subcommands.add_parser(
        "finalize", help="create a runtime lock from build and probe evidence"
    )
    finalize.add_argument("--build", type=Path, required=True)
    finalize.add_argument("--kitless-probe", type=Path, required=True)
    finalize.add_argument("--isaac-rtx-probe", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "finalize":
            _finalize_runtime_lock(
                args.build,
                args.kitless_probe,
                args.isaac_rtx_probe,
                args.output,
            )
            output_path = args.output
        else:
            payload = _read_json_object(args.path, "runtime lock")
            assert_runtime_lock(payload)
            output_path = args.path
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"PASS: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
