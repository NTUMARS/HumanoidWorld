"""Offline placement proposals on explicit, fixed horizontal collision boxes."""
from __future__ import annotations

from collections.abc import Mapping
import itertools
import math

from .annotations import rotation_matrix
from .types import CollisionBounds, PlacementProposal, SupportSurface
from .validation import SLUG, evidence_valid, quaternion, vector


def resolve_supports(scene_definition: dict, semantics: dict) -> tuple[SupportSurface, ...]:
    if (scene_definition.get("compiler") != "kitchen_panels_v1" or
            semantics.get("scene_id") != scene_definition.get("id") or
            type(semantics.get("schema_version")) is not int or semantics["schema_version"] != 1):
        raise ValueError("Supports require the identified kitchen_panels_v1 scene")
    boxes = scene_definition.get("collision", {}).get("boxes")
    if not isinstance(boxes, (list, tuple)) or any(not isinstance(box, Mapping) for box in boxes):
        raise ValueError("Missing source collision boxes")
    by_name = {box["name"]: box for box in boxes}
    if len(by_name) != len(boxes):
        raise ValueError("Duplicate collision box names")
    definitions = semantics.get("support_surfaces")
    if not isinstance(definitions, (list, tuple)):
        raise ValueError("Expected support_surfaces list")
    surfaces, names = [], set()
    for definition in definitions:
        if not isinstance(definition, Mapping):
            raise ValueError("Invalid support definition")
        name = definition.get("name")
        if not isinstance(name, str) or not SLUG.fullmatch(name) or name in names:
            raise ValueError("Invalid or duplicate support name")
        if definition.get("kind") != "fixed_horizontal_box_face" or definition.get("face") != "positive_z":
            raise ValueError("Only fixed horizontal positive-Z box faces are supported")
        box_name = definition.get("source_box")
        if box_name not in by_name:
            raise ValueError(f"Unknown support source box: {box_name}")
        box = by_name[box_name]
        if any(key in box for key in ("rotation_deg", "quaternion_xyzw", "body", "motion")):
            raise ValueError("Moving/rotated support boxes require another implementation")
        position = vector(box["position_m"], 3)
        half = vector(box["half_extents_m"], 3, positive=True)
        exclusions = []
        for exclusion in definition.get("exclusions_xy_m", ()):
            rectangle = vector(exclusion, 4)
            if rectangle[0] >= rectangle[2] or rectangle[1] >= rectangle[3]:
                raise ValueError("Exclusion must be [xmin,ymin,xmax,ymax]")
            exclusions.append(rectangle)
        surfaces.append(SupportSurface(name, position[:2], half[:2], position[2] + half[2],
                                       box_name, tuple(exclusions)))
        names.add(name)
    return tuple(surfaces)


def propose_placement(surface: SupportSurface, collision_bounds: CollisionBounds,
                      quaternion_xyzw: tuple[float, float, float, float],
                      position_xy_m: tuple[float, float], clearance_m: float = 0.005) -> PlacementProposal:
    """Conservatively fit rotated collision bounds; this does not simulate settling."""
    import numpy as np
    if (not evidence_valid(collision_bounds.evidence, verified=True) or
            not collision_bounds.asset_id or not collision_bounds.representation or
            type(collision_bounds.contract_revision) is not int or collision_bounds.contract_revision < 1):
        raise ValueError("Collision bounds require asset/revision/representation and verified evidence")
    lower = vector(collision_bounds.minimum_m, 3)
    upper = vector(collision_bounds.maximum_m, 3)
    if any(low >= high for low, high in zip(lower, upper)):
        raise ValueError("Collision bounds must have positive volume")
    center = vector(surface.center_xy_m, 2)
    half = vector(surface.half_extents_xy_m, 2, positive=True)
    vector((surface.height_m,), 1)
    if type(clearance_m) not in (float, int) or not math.isfinite(clearance_m) or clearance_m < 0:
        raise ValueError("clearance_m must be finite and nonnegative")
    position = vector(position_xy_m, 2)
    orientation = quaternion(quaternion_xyzw)
    corners = np.array(list(itertools.product(*zip(lower, upper))))
    rotated = corners @ rotation_matrix(orientation).T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    xy_low, xy_high = np.array(position) + low[:2], np.array(position) + high[:2]
    if any(xy_low[i] < center[i] - half[i] + clearance_m - 1e-12 or
           xy_high[i] > center[i] + half[i] - clearance_m + 1e-12 for i in range(2)):
        raise ValueError("Rotated collision footprint does not fit the support with clearance")
    for exclusion in surface.exclusions_xy_m:
        xmin, ymin, xmax, ymax = vector(exclusion, 4)
        if xmin >= xmax or ymin >= ymax:
            raise ValueError("Invalid support exclusion rectangle")
        if (xy_high[0] + clearance_m > xmin and xy_low[0] - clearance_m < xmax and
                xy_high[1] + clearance_m > ymin and xy_low[1] - clearance_m < ymax):
            raise ValueError("Proposed footprint intersects an excluded region")
    return PlacementProposal(collision_bounds.asset_id, collision_bounds.contract_revision,
                             collision_bounds.representation, surface.name,
                             (position[0], position[1], float(surface.height_m + clearance_m - low[2])),
                             orientation, float(clearance_m))
