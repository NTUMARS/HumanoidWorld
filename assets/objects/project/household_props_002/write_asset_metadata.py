"""Register the authored household props with explicit physical assumptions."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom


ASSETS = Path(__file__).resolve().parents[3]
REPO = ASSETS.parent
PROJECT = ASSETS / "objects" / "project"
ARTICULATED = ASSETS / "articulated" / "project"
SHARED = PROJECT / "household_props_002"

DEFS = {
    "empty_paper_cup_001": dict(kind="object", material="air-inclusive equivalent double-wall PE lined paperboard",
        mass_kg=.0124, young_pa=.8e9, thickness_m=.002, bottom_thickness_m=.0007,
        rim_material_thickness_m=.003, poisson=.30,
        yield_strain_estimate=.015, shell="empty_paper_cup_001_surface.npz",
        tetra="empty_paper_cup_001_hollow_tetrahedral.npz",
        reference="https://paper2paper.eu/assets/pdf/Paper2Paper_Cups_SW_DW.pdf",
        description="Open 8 oz equivalent double-wall cup; 80 mm rim, 55 mm base, 93 mm high"),
    "empty_pet_bottle_001": dict(kind="object", material="blow-moulded PET",
        mass_kg=.043, young_pa=2.0e9, thickness_m=.0007, bottom_thickness_m=.0012,
        neck_thickness_m=.0022, neck_height_m=.017, poisson=.38,
        yield_strain_estimate=.04, shell="empty_pet_bottle_001_surface.npz",
        tetra="empty_pet_bottle_001_hollow_tetrahedral.npz",
        reference="https://www.petainer.com/sv/pet-plastic-bottles/water-bottles/500ml-refillable-beverage-bottle-straight-28mm-pco",
        description="Open, capless 500 ml class bottle; 65 mm diameter, 228 mm high; reinforced neck finish"),
    "empty_pp_tray_001": dict(kind="object", material="polypropylene",
        mass_kg=.30, thickness_m=.0026,
        reference="https://www.ikea.com/gb/en/p/tillgang-tray-grey-10419950/",
        description="Open rigid PP tray; 370 x 290 x 22 mm with walls, grip lip and underside ribs"),
    "hardcover_book_001": dict(kind="articulated", material="book paper with cloth-covered boards",
        mass_kg=.48, cloth_mass_kg=.40, rigid_mass_kg=.08,
        young_pa=.2e9, thickness_m=.028, poisson=.30,
        yield_strain_estimate=.015, shell="hardcover_book_001_pages_surface.npz",
        tetra="hardcover_book_001_closed_tetrahedral.npz",
        material_reference="https://clairefontaine.eu/en/papers/c-opak-2/",
        reference="https://www.ikea.com/jp/en/campaigns/tlp-bookshelf-pub972d9580/",
        description="A5 class closed hardcover; 152 x 214 x 28 mm; connected boards, spine and page-block volume"),
}


def relative(path):
    return str(path.relative_to(REPO))


def make_book_stage(folder):
    out = folder / "hardcover_book_001.usda"
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/hardcover_book_001")
    stage.SetDefaultPrim(root.GetPrim())
    visual = UsdGeom.Xform.Define(stage, "/hardcover_book_001/visual")
    visual.GetPrim().GetReferences().AddReference("hardcover_book_001.usdc")
    root.GetPrim().SetCustomDataByKey(
        "closed_book_tetrahedral_npz",
        "physics/hardcover_book_001_closed_tetrahedral.npz")
    stage.GetRootLayer().Save()
    return out


parser = argparse.ArgumentParser()
parser.add_argument("--only", nargs="*", choices=tuple(DEFS))
args = parser.parse_args()

for name, spec in DEFS.items():
    if args.only is not None and name not in args.only:
        continue
    kind = spec["kind"]
    folder = (PROJECT if kind == "object" else ARTICULATED) / name
    physics = folder / "physics"
    physics.mkdir(parents=True, exist_ok=True)
    if "tetra" in spec or name == "empty_pp_tray_001":
        if name == "empty_pp_tray_001":
            solid = json.loads((physics / "material.json").read_text())
            with np.load(physics / "empty_pp_tray_001_rigid_surface.npz") as surface:
                if len(surface["vertices_m"]) != solid["surface_vertex_count"]:
                    raise ValueError("Rigid tray surface and material metadata disagree")
            files = {
                "visual_usd": relative(folder / (name + ".usdc")),
                "newton_usd": relative(folder / (name + ".usdc")),
                "visual_glb": relative(folder / (name + ".glb")),
                "rigid_surface": relative(physics / "empty_pp_tray_001_rigid_surface.npz"),
                "material": relative(physics / "material.json"),
                "blender": relative(SHARED / "household_props_002.blend"),
                "build_script": relative(SHARED / "export_constructive_tray_visual.py"),
                "texture": relative(folder / "textures/graphite_pp_base_color.png"),
                "readme": relative(folder / "README.md"),
            }
            manifest = {
                "id": f"object:project:{name}", "type": "object",
                "source": "Project-authored Blender visual and compound-collision rigid PP tray",
                "source_url": spec["reference"], "license": "Project-authored",
                "status": "local_two_hand_box_gpu_grip_passed_not_G1",
                "files": files, "units": {"length": "metre", "up_axis": "Z"},
                "description": spec["description"],
                "physics": {
                    "representation": solid["representation"],
                    "material": solid["material"],
                    "mass_kg": solid["mass_kg"],
                    "dimensions_m": solid["dimensions_m"],
                    "collision_shape_count": len(solid["collision_boxes_m"]),
                    "contact_friction_coefficient": solid["contact_friction_coefficient"],
                    "solver": solid["solver"],
                },
                "validation_report": "debug/reports/rigid_tray_two_hand_20261002.md",
                "validation_result": "debug/outputs/rigid_tray_two_hand_20261002/compound_full.json",
                "physical_limits": "The isolated GPU test uses four kinematic box fingers representing two hands. Rigid PP deformation is disabled. G1 hand behavior and real pad-to-PP friction are unmeasured; wall and rib dimensions are engineering assumptions.",
            }
            (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(name)
            continue
        if name == "hardcover_book_001":
            with np.load(physics / spec["tetra"]) as volume_mesh:
                vertices = np.asarray(volume_mesh["vertices_m"])
                tetrahedra = np.asarray(volume_mesh["tetrahedra"])
                boundary = np.asarray(volume_mesh["surface_triangles"])
                regions = np.asarray(volume_mesh["tet_region"])
                particle_mass = np.asarray(volume_mesh["particle_mass_kg"])
            q = vertices[tetrahedra].astype(np.float64)
            material_volume = float(np.abs(np.einsum(
                "ij,ij->i", np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]),
                q[:, 3]-q[:, 0])).sum() / 6.)
            solid = {
                "material": "connected closed-book boards, spine and effective paper block",
                "mass_kg": float(particle_mass.sum()), "poisson": spec["poisson"],
                "thickness_m": spec["thickness_m"],
                "region_labels": ["lower_board", "spine", "upper_board", "page_block"],
                "region_mass_kg": [.03, .02, .03, .40],
                "region_young_pa": [1.44e9, 1.44e9, 1.44e9, .2e9],
                "young_basis": "Board value from measured paperboard cross-direction; page-block value is uncalibrated effective stiffness",
                "paperboard_modulus_reference": "https://www.jstage.jst.go.jp/article/jjsem/7/2/7_2_129/_pdf",
                "material_volume_m3": material_volume,
                "yield_strain_estimate": spec["yield_strain_estimate"],
                "particle_count": len(vertices), "tetrahedron_count": len(tetrahedra),
                "surface_triangle_count": len(boundary),
                "tet_region_count": int(len(np.unique(regions))),
                "solver": "Newton 1.5.1 VBD tetrahedral solid",
                "calibration": "Isolated CUDA two-box upright pinch, 80 mm lift and shake passed; no robot-hand validation",
                "simulation_frame": "Rest book local Y is vertical in the upright trial; closed composite has no page turning",
            }
            (physics / "material.json").write_text(json.dumps(solid, indent=2) + "\n")
            visual = make_book_stage(folder)
            files = {
                "visual_usd": relative(visual),
                "visual_glb": relative(folder / (name + ".glb")),
                "deformable_tetrahedral": relative(physics / spec["tetra"]),
                "material": relative(physics / "material.json"),
                "legacy_deformable_surface": relative(physics / spec["shell"]),
                "legacy_material": relative(physics / "material_surface_legacy.json"),
                "legacy_page_packets": relative(physics / "hardcover_book_001_pages_tetrahedral.npz"),
                "legacy_page_packet_material": relative(physics / "material_page_packets_legacy.json"),
                "modified_visual_usd": relative(folder / (name + ".usdc")),
                "blender": relative(SHARED / "household_props_002.blend"),
                "build_script": relative(SHARED / "build_blender.py"),
                "physics_build_script": relative(REPO / "evaluation/runners/build_standing_book_trial.py"),
            }
            manifest = {
                "id": f"articulated:project:{name}", "type": "articulated",
                "source": "Project Blender model", "source_url": spec["reference"],
                "license": "Project-authored",
                "status": "closed_composite_upright_two_box_gpu_grip_passed",
                "files": files, "units": {"length": "metre", "up_axis": "Z"},
                "description": spec["description"], "physics": solid,
                "material_reference": spec["material_reference"],
                "validation_report": "debug/reports/standing_book_two_hand_tray_20261001.md",
                "physical_limits": "The closed composite is tested in isolation; the authored visual is display-only.",
                "composition": "One connected 28 mm closed-book tetrahedral composite with separately parameterized 2 mm boards, spine and 24 mm page block; book remains closed",
            }
            (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(name)
            continue
        with np.load(physics / spec["shell"]) as legacy_mesh:
            legacy_count = len(legacy_mesh["vertices_m"])
            legacy_triangles = len(legacy_mesh["triangles"])
            legacy_fixed = len(legacy_mesh["fixed_vertices"])
        legacy = {
            "material": "PE lined paperboard" if name == "empty_paper_cup_001" else "blow-moulded PET",
            "mass_kg": .0081 if name == "empty_paper_cup_001" else .020,
            "young_pa": 2.e9, "thickness_m": .0003 if name == "empty_paper_cup_001" else .00025,
            "poisson": spec["poisson"], "yield_strain_estimate": spec["yield_strain_estimate"],
            "particle_count": legacy_count, "triangle_count": legacy_triangles,
            "fixed_vertex_count": legacy_fixed,
            "solver": "Newton 1.5.1 cloth membrane and bending surface",
            "calibration": "Historical nominal shell; superseded by hollow tetrahedral asset",
        }
        (physics / "material_surface_legacy.json").write_text(json.dumps(legacy, indent=2) + "\n")
        with np.load(physics / spec["tetra"]) as volume:
            vertices = np.asarray(volume["vertices_m"])
            tetrahedra = np.asarray(volume["tetrahedra"])
            boundary = np.asarray(volume["surface_triangles"])
        q = vertices[tetrahedra].astype(np.float64)
        material_volume = float(np.abs(np.einsum(
            "ij,ij->i", np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]),
            q[:, 3]-q[:, 0])).sum() / 6.)
        volumetric = {
            "material": spec["material"], "mass_kg": spec["mass_kg"],
            "young_pa": spec["young_pa"], "poisson": spec["poisson"],
            "wall_thickness_m": spec["thickness_m"],
            "bottom_thickness_m": spec["bottom_thickness_m"],
            "yield_strain_estimate": spec["yield_strain_estimate"],
            "material_volume_m3": material_volume,
            "implied_density_kg_m3": spec["mass_kg"] / material_volume,
            "particle_count": len(vertices), "tetrahedron_count": len(tetrahedra),
            "surface_triangle_count": len(boundary),
            "solver": "Newton 1.5.1 VBD tetrahedral solid",
            "calibration": "Local two-cuboid GPU grip/lift/shake gate passed; physical force-displacement and G1 hand validation pending",
        }
        if name == "empty_paper_cup_001":
            volumetric.update(rim_material_thickness_m=spec["rim_material_thickness_m"],
                              wall_model="air-inclusive equivalent double wall; not a literal solid-paper slab")
            experiment = "debug/outputs/household_thicker_solid_20261001_08/cup_symmetric_rim_full_target_015n_video_diagonal.json"
        else:
            volumetric.update(neck_thickness_m=spec["neck_thickness_m"],
                              neck_height_m=spec["neck_height_m"])
            experiment = "debug/outputs/household_thicker_solid_20261001_09/bottle_neck_22mm_full_06n_rotation_invariant.json"
        (physics / "material.json").write_text(json.dumps(volumetric, indent=2) + "\n")
        files = {
            "visual_usd": relative(folder / (name + ".usdc")),
            "visual_glb": relative(folder / (name + ".glb")),
            "deformable_tetrahedral": relative(physics / spec["tetra"]),
            "material": relative(physics / "material.json"),
            "build_script": relative(SHARED / "export_hollow_solid_visuals.py"),
            "legacy_deformable_surface": relative(physics / spec["shell"]),
            "legacy_material": relative(physics / "material_surface_legacy.json"),
        }
        manifest = {
            "id": f"object:project:{name}", "type": "object",
            "source": "Project Blender model with source-based dimensions and hollow tetrahedral wall",
            "source_url": spec["reference"], "license": "Project-authored",
            "status": "local_two_cuboid_gpu_passed_not_robot_or_material_calibrated",
            "files": files, "units": {"length": "metre", "up_axis": "Z"},
            "description": spec["description"], "physics": volumetric,
            "validation_report": "debug/reports/household_hollow_solid_gpu_20261001.md",
            "validation_result": experiment,
            "physical_limits": "The tetrahedral asset passed an isolated two-cuboid GPU test. The catalog and visual-only test platform do not automatically bind it to the home scene; physical force-displacement, pad friction, yield/plasticity, and G1 hand behavior are not calibrated.",
        }
        (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(name)
        continue
    shell = np.load(physics / spec["shell"])
    surface = dict(material=spec["material"], mass_kg=spec.get("cloth_mass_kg", spec["mass_kg"]),
                   young_pa=spec["young_pa"], thickness_m=spec["thickness_m"],
                   poisson=spec["poisson"], yield_strain_estimate=spec["yield_strain_estimate"],
                   particle_count=len(shell["vertices_m"]), triangle_count=len(shell["triangles"]),
                   fixed_vertex_count=len(shell["fixed_vertices"]),
                   solver="Newton 1.5.1 cloth membrane and bending surface",
                   calibration="Nominal literature/engineering estimate; no force-displacement fit or plasticity calibration")
    if name == "hardcover_book_001":
        surface["attachment_body_usd_path"] = "/hardcover_book_001/visual/hardcover_book_001_spine"
        surface["attachment_mode"] = "fixed_vertices_follow_rigid_body"
    (physics / "material.json").write_text(json.dumps(surface, indent=2) + "\n")
    visual = (make_book_stage(folder) if name == "hardcover_book_001" else
              folder / (name + ".usdc"))
    files = {"visual_usd": relative(visual), "visual_glb": relative(folder / (name + ".glb")),
             "deformable_surface": relative(physics / spec["shell"]),
             "material": relative(physics / "material.json"),
             "blender": relative(SHARED / "household_props_002.blend"),
             "build_script": relative(SHARED / "build_blender.py"),
             "preview": relative(SHARED / "preview.png")}
    if name == "hardcover_book_001":
        files["modified_visual_usd"] = relative(folder / (name + ".usdc"))
    manifest = {"id": f"{kind}:project:{name}", "type": kind,
                "source": "Project Blender model",
                "source_url": spec["reference"],
                "license": "Project-authored",
                "status": "visual_and_deformable_asset_authored_not_robot_validated",
                "files": files, "units": {"length": "metre", "up_axis": "Z"},
                "description": spec["description"], "physics": surface,
                "physical_limits": "Shell mesh and nominal stiffness are authored. The catalog does not automatically bind the shell to a Newton scene; yield and permanent set are not implemented."}
    if name == "hardcover_book_001":
        manifest["composition"] = "Three flexible equivalent page sheets plus rigid spine and two hinged covers; dynamic page-to-spine binding remains a scene integration task"
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(name)
