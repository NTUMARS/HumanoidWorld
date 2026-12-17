"""Regenerate the seven catalog manifests and MuJoCo proxy models."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SPECS = json.loads((ROOT / "specs.json").read_text())
SOURCE_URLS = {
    "robotwin_blocks": "https://robotwin-platform.github.io/doc/objects/108_block.html",
    "ikea_box": "https://www.ikea.com/us/en/p/kuggis-storage-box-with-lid-white-00526875/",
}


def formatted(values: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def add_box(body: ET.Element, name: str, half_size: tuple[float, float, float], pos: tuple[float, float, float]) -> None:
    ET.SubElement(body, "geom", name=name, type="box", size=formatted(half_size), pos=formatted(pos), density="0", friction="0.8 0.04 0.01")


def physics_xml(name: str, spec: dict) -> str:
    kind = spec["kind"]
    sx, sy, sz = spec["size_m"]
    mass = spec["mass_kg"]
    mjcf = ET.Element("mujoco", model=name)
    ET.SubElement(mjcf, "compiler", angle="radian", autolimits="true")
    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(asset, "mesh", name="visual_mesh", file=f"../{name}.obj")
    world = ET.SubElement(mjcf, "worldbody")
    body = ET.SubElement(world, "body", name=name, pos="0 0 0")
    ET.SubElement(body, "freejoint")
    if kind in {"tennis", "pingpong"}:
        radius = sx / 2
        inertia = (0.4 * mass * radius * radius,) * 3
        center = (0,0,radius)
    else:
        inertia = (mass * (sy*sy + sz*sz)/12, mass * (sx*sx + sz*sz)/12, mass * (sx*sx + sy*sy)/12)
        center = (0,0,sz/2)
    ET.SubElement(body, "inertial", pos=formatted(center), mass=f"{mass:.9g}", diaginertia=formatted(inertia))
    ET.SubElement(body, "geom", name="visual", type="mesh", mesh="visual_mesh", contype="0", conaffinity="0", density="0", rgba=formatted([*spec["color"],1]))
    if kind in {"cube", "brick"}:
        add_box(body, "collision", (sx/2,sy/2,sz/2), (0,0,sz/2))
    elif kind == "wedge":
        ET.SubElement(body, "geom", name="collision", type="mesh", mesh="visual_mesh", density="0", friction="0.8 0.04 0.01")
    elif kind == "step":
        add_box(body, "collision_lower", (sx/2,sy/2,sz/4), (0,0,sz/4))
        add_box(body, "collision_upper", (sx/4,sy/2,sz/4), (-sx/4,0,3*sz/4))
    elif kind in {"tennis", "pingpong"}:
        ET.SubElement(body, "geom", name="collision", type="sphere", size=f"{sx/2:.9g}", pos=formatted((0,0,sx/2)), density="0", friction="0.8 0.04 0.01")
    elif kind == "box":
        wall = (sx - spec["inner_size_m"][0]) / 2
        floor = sz - spec["inner_size_m"][2]
        add_box(body, "collision_floor", (sx/2,sy/2,floor/2), (0,0,floor/2))
        add_box(body, "collision_x_negative", (wall/2,sy/2,(sz-floor)/2), (-sx/2+wall/2,0,(sz+floor)/2))
        add_box(body, "collision_x_positive", (wall/2,sy/2,(sz-floor)/2), (sx/2-wall/2,0,(sz+floor)/2))
        add_box(body, "collision_y_negative", ((sx-2*wall)/2,wall/2,(sz-floor)/2), (0,-sy/2+wall/2,(sz+floor)/2))
        add_box(body, "collision_y_positive", ((sx-2*wall)/2,wall/2,(sz-floor)/2), (0,sy/2-wall/2,(sz+floor)/2))
    ET.indent(mjcf, space="  ")
    return ET.tostring(mjcf, encoding="unicode") + "\n"


def manifest(name: str, spec: dict) -> dict:
    kind = spec["kind"]
    folder = f"assets/objects/project/{name}"
    source_ref = SOURCE_URLS["ikea_box"] if kind == "box" else SOURCE_URLS["robotwin_blocks"] if kind in {"cube", "brick", "wedge", "step"} else None
    data = {
        "id": f"object:project:{name}",
        "type": "object",
        "source": "Project-authored Blender geometry and procedural bitmap textures",
        "source_revision": "grasp_props_001_v1_20260930",
        "license_status": "Project-authored; no vendor geometry, product image, or texture copied",
        "status": "newton_usd_and_mujoco_load_checked_grasp_unverified",
        "files": {
            "usd": f"{folder}/{name}.usdc",
            "newton_usd": f"{folder}/{name}.usdc",
            "glb": f"{folder}/{name}.glb",
            "mjcf": f"{folder}/physics/{name}.xml",
            "obj": f"{folder}/{name}.obj",
            "texture": f"{folder}/textures/{name}_base_color.png",
            "authoring": "assets/objects/project/grasp_props_001/grasp_props_001.blend",
            "builder": "assets/objects/project/grasp_props_001/build_blender.py",
            "physics_author": "assets/objects/project/grasp_props_001/author_newton_usd.py",
            "specification": "assets/objects/project/grasp_props_001/specs.json",
            "preview": "assets/objects/project/grasp_props_001/preview.png",
            "readme": "assets/objects/project/grasp_props_001/README.md"
        },
        "units": {"length": "metre", "up_axis": "Z", "origin": "center_xy_lowest_z_zero", "glb_up_axis": "Y"},
        "physics": {"mass_kg": spec["mass_kg"], "nominal_outer_size_m": spec["size_m"], "mjcf_collision": "primitive_boxes" if kind in {"cube", "brick", "step", "box"} else "sphere" if kind in {"tennis", "pingpong"} else "convex_mesh"},
        "runtime": {"compiler": "home_v1_rigid_usd", "standalone_mjcf": True, "standalone_usd_visual": True},
        "limitations": ["MuJoCo proxy is rigid and uses a flat color visual mesh; detailed texture is in USD/GLB", "No robot grasp, contact tuning, or Newton scene integration verified"]
    }
    if source_ref:
        data["appearance_reference_url"] = source_ref
        data["appearance_reference_note"] = "Concept reference only; original geometry and dimensions were authored for this task"
    if kind == "box":
        data["physics"]["nominal_inner_size_m"] = spec["inner_size_m"]
        data["limitations"].append("Open box has no lid or articulated parts")
    if kind == "tennis":
        data["limitations"].append("Felt uses a color texture; no pile or deformable shell physics")
    if kind == "pingpong":
        data["limitations"].append("Rigid sphere proxy; no thin shell or bounce calibration")
    return data


def main() -> None:
    for name, spec in SPECS.items():
        folder = PROJECT / name
        physics = folder / "physics"
        physics.mkdir(parents=True, exist_ok=True)
        (physics / f"{name}.xml").write_text(physics_xml(name, spec))
        (folder / "asset.json").write_text(json.dumps(manifest(name, spec), indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
