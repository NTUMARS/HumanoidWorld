"""Utilities for selecting optional MuJoCo prop scenes."""

from pathlib import Path

GEAR_SONIC_ROOT = Path(__file__).resolve().parent.parent.parent.parent

VIRTUAL_SCENE_NONE = "none"
VIRTUAL_SCENE_TABLE_CUP = "table_cup"
VIRTUAL_SCENE_TERRAIN = "terrain"
VIRTUAL_SCENE_CHOICES = (
    VIRTUAL_SCENE_NONE,
    VIRTUAL_SCENE_TABLE_CUP,
    VIRTUAL_SCENE_TERRAIN,
)

# INSPIRE scenes only: the Dex3 table/cup variant was removed on 2026-10-28.
_TABLE_CUP_SCENES = {
    "scene_inspire.xml": "scene_inspire_table_cup.xml",
}

_TERRAIN_SCENES = {
    "scene_inspire.xml": "scene_inspire_terrain.xml",
}


def resolve_virtual_scene_path(scene_path: str | Path, virtual_scene: str) -> Path:
    """Resolve a base scene or its optional table/cup manipulation variant."""
    scene = Path(scene_path)
    if not scene.is_absolute():
        scene = GEAR_SONIC_ROOT / scene

    if virtual_scene == VIRTUAL_SCENE_NONE:
        return scene

    if virtual_scene == VIRTUAL_SCENE_TABLE_CUP:
        variants = _TABLE_CUP_SCENES
    elif virtual_scene == VIRTUAL_SCENE_TERRAIN:
        variants = _TERRAIN_SCENES
    else:
        raise ValueError(
            f"Unsupported virtual_scene '{virtual_scene}'. Supported values: {', '.join(VIRTUAL_SCENE_CHOICES)}"
        )

    variant_name = variants.get(scene.name)
    if variant_name is None:
        supported = ", ".join(sorted(variants))
        raise ValueError(
            f"virtual_scene '{virtual_scene}' does not have a variant for '{scene.name}'. "
            f"Supported base scenes: {supported}"
        )

    resolved = scene.with_name(variant_name)
    if not resolved.is_file():
        raise FileNotFoundError(f"MuJoCo virtual scene not found: {resolved}")
    return resolved
