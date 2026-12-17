"""Offline role/capability checking; no evaluator, policy or task registration."""
from __future__ import annotations

from collections.abc import Mapping

from .instances import AssetInstanceView
from .types import RequirementReport, SupportSurface, ValidationIssue
from .validation import SLUG, evidence_valid


def offline_instances(semantics: dict, *, repo_root) -> dict[str, AssetInstanceView]:
    """Prepare requirement-only views from declarations, not a live model.

    The CLI supplies only declared body labels. It does not invent coordinate
    ranges for generated joints; live queries require a separately supplied
    published layout and coherent snapshot.
    """
    from .annotations import load_annotations
    from .catalog import read_asset, read_contract, relative_file
    from .validation import validate_asset
    result = {}
    labels = []
    for item in semantics["instances"]:
        bindings = item.get("body_bindings")
        if not isinstance(bindings, dict) or any(not isinstance(label, str) for label in bindings.values()):
            raise ValueError("Invalid offline body bindings")
        labels.extend(bindings.values())
        if item.get("joint_bindings") != {}:
            raise ValueError("Offline scene inspection cannot infer joint coordinate layout")
    if len(labels) != len(set(labels)):
        raise ValueError("Scene instances share native body bindings")
    body_labels = tuple(sorted(labels))
    for item in semantics["instances"]:
        record = read_asset(item["asset_id"], repo_root=repo_root)
        contract = read_contract(record)
        problems = validate_asset(record, contract)
        if contract is None or any(issue.severity == "error" for issue in problems):
            raise ValueError(f"Invalid or unavailable metadata for instance {item['instance_id']}: {[issue.code for issue in problems]}")
        if type(item.get("contract_revision")) is not int or item["contract_revision"] != contract.data["contract_revision"]:
            raise ValueError("Scene instance metadata revision mismatch")
        annotations = load_annotations(relative_file(record.repo_root, contract.data["annotations_file"]), contract)
        if item.get("representation") != annotations.representation:
            raise ValueError("Scene instance representation mismatch")
        if item["instance_id"] in result:
            raise ValueError("Duplicate offline instance identity")
        result[item["instance_id"]] = AssetInstanceView(item["instance_id"], contract, annotations,
                                                       item["body_bindings"], {}, body_labels)
    return result


def validate_requirements(specification: dict, instances: dict[str, AssetInstanceView],
                          supports: tuple[SupportSurface, ...]) -> RequirementReport:
    issues = []
    def issue(code, message, role=None, instance_id=None):
        issues.append(ValidationIssue("error", code, message, "requirements",
                                      instance_id=instance_id, field=f"roles.{role}" if role else None))
    if type(specification.get("schema_version")) is not int or specification["schema_version"] != 1:
        issue("unsupported_schema_version", "Expected requirement schema_version 1")
    embodiment = specification.get("embodiment")
    if not isinstance(embodiment, str) or not SLUG.fullmatch(embodiment):
        issue("invalid_embodiment", "A named embodiment/profile is required")
    roles = specification.get("roles")
    if not isinstance(roles, Mapping) or not roles:
        issue("invalid_role", "At least one explicit role is required")
        return RequirementReport(False, tuple(issues))
    support_names = {surface.name for surface in supports}
    if len(support_names) != len(supports):
        issue("duplicate_support", "Support names must be unique")
    bound = set()
    for role, requirement in roles.items():
        if not isinstance(role, str) or not SLUG.fullmatch(role) or not isinstance(requirement, Mapping):
            issue("invalid_role", "Invalid role name/definition")
            continue
        if requirement.get("kind") == "support":
            if requirement.get("support_name") not in support_names:
                issue("unknown_support", "Destination support is unavailable", role)
            continue
        if requirement.get("kind") != "asset":
            issue("invalid_role", "Role kind must be asset or support", role)
            continue
        instance_id = requirement.get("instance_id")
        if not isinstance(instance_id, str) or instance_id not in instances:
            issue("unknown_instance", "Role refers to an undeclared instance", role)
            continue
        if instance_id in bound:
            issue("duplicate_instance", "Multiple asset roles bind the same instance", role, instance_id)
        bound.add(instance_id)
        instance = instances[instance_id]
        if not isinstance(instance, AssetInstanceView) or instance.instance_id != instance_id:
            issue("invalid_instance", "Instance dictionary identity mismatch", role, instance_id)
            continue
        contract = instance.contract
        if requirement.get("asset_id") != contract.asset_id:
            issue("asset_id_mismatch", "Role asset identity mismatch", role, instance_id)
        if type(requirement.get("contract_revision")) is not int or requirement["contract_revision"] != contract.data["contract_revision"]:
            issue("contract_revision_mismatch", "Role metadata revision differs", role, instance_id)
        if requirement.get("representation") != instance.annotations.representation:
            issue("representation_mismatch", "Role representation differs", role, instance_id)
        capabilities = requirement.get("required_capabilities")
        if not isinstance(capabilities, (list, tuple)) or any(not isinstance(name, str) for name in capabilities):
            issue("invalid_capability_requirement", "Expected required_capabilities list", role, instance_id)
        else:
            for name in capabilities:
                claim = contract.data.get("capabilities", {}).get(name, {})
                if (claim.get("status") != "verified" or claim.get("representation") != instance.annotations.representation or
                        claim.get("embodiment") not in (None, embodiment) or not evidence_valid(claim.get("evidence"), verified=True)):
                    issue("unverified_embodiment_capability", f"Capability is not verified for {embodiment}: {name}", role, instance_id)
        required_frames = requirement.get("required_frames")
        if not isinstance(required_frames, (list, tuple)):
            issue("invalid_frame_requirement", "Expected required_frames list", role, instance_id)
            continue
        frames = {frame.name: frame for frame in instance.annotations.frames}
        for required in required_frames:
            if not isinstance(required, Mapping) or not isinstance(required.get("name"), str) or not isinstance(required.get("semantic_role"), str):
                issue("invalid_frame_requirement", "Frame requirement needs name and semantic_role", role, instance_id)
                continue
            frame = frames.get(required["name"])
            if frame is None:
                issue("missing_required_frame", f"Missing calibrated frame: {required['name']}", role, instance_id)
            elif frame.semantic_role != required["semantic_role"] or frame.embodiment not in (None, embodiment):
                issue("incompatible_required_frame", f"Frame role/embodiment mismatch: {frame.name}", role, instance_id)
            elif frame.semantic_role in ("grasp", "placement", "contact") and not evidence_valid(frame.evidence, verified=True):
                issue("unverified_embodiment_capability", f"Frame lacks measured evidence: {frame.name}", role, instance_id)
    return RequirementReport(not issues, tuple(issues))
