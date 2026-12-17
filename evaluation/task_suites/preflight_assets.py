"""Check A3 household, A7 cabinet, A1 bread / kosmo scene, A9 pedal bin / kosmo scene and A4 laundry room / B1 rice ball / kosmo scene
and C6 home assets without starting simulations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def inspect_a1(cases, root=ROOT, source=None):
    """A1: the bread and its scaled copies' tracked files, the base visual the scaled visuals are built from, and for E
    cases each kosmo environment's capture in ``source`` (the kosmo_assets download) at the pinned size."""
    import json
    from .a1.cases import kosmo_files
    problems = []
    index = json.loads((root / "assets/index.json").read_text(encoding="utf-8"))["assets"]
    base = "object:project:butter_roll_okajima_001"
    for asset in (base, f"{base}_s115", f"{base}_s085"):
        if asset not in index:
            problems.append(f"A1: {asset} is not registered in assets/index.json")
            continue
        meta = json.loads((root / "assets" / index[asset]).read_text(encoding="utf-8"))
        rigid = root / meta["files"]["newton_usd"]
        if not rigid.is_file():
            problems.append(f"A1: {asset} rigid USD missing: {rigid}")
    visual = root / "assets/objects/project/butter_roll_okajima_001/visual/butter_roll_visual.usdc"
    if not visual.is_file():
        problems.append(f"A1: the bread visual is missing (install.sh installs it): {visual}")
    files = kosmo_files(cases)
    if files and source is None:
        problems.append("A1: E cases need the kosmo_assets download (run_suite.py --input)")
    for relative, _, size in (files if source is not None else ()):
        path = Path(source) / relative
        if not path.is_file():
            problems.append(f"A1: kosmo capture missing: {path}")
        elif path.stat().st_size != size:
            problems.append(f"A1: kosmo capture differs from the pinned revision (size): {path}")
    return problems


def inspect_a9(cases, root=ROOT, source=None):
    """A9: the registered pedal bin's physics and display files (C derives its scaled bins from them at run time; no
    other asset file belongs to the task), and for E cases each kosmo environment's capture in ``source`` (the
    kosmo_assets download) at the pinned size."""
    from .a9.cases import BIN_ASSET, kosmo_files
    problems = []
    index = json.loads((root / "assets/index.json").read_text(encoding="utf-8"))["assets"]
    if BIN_ASSET not in index:
        problems.append(f"A9: {BIN_ASSET} is not registered in assets/index.json")
    else:
        meta = json.loads((root / "assets" / index[BIN_ASSET]).read_text(encoding="utf-8"))
        for field in ("physics_mjcf", "visual_usd"):
            path = root / meta["files"][field]
            if not path.is_file():
                problems.append(f"A9: the pedal bin's {field} is missing: {path}")
    files = kosmo_files(cases)
    if files and source is None:
        problems.append("A9: E cases need the kosmo_assets download (run_suite.py --input)")
    for relative, _, size in (files if source is not None else ()):
        path = Path(source) / relative
        if not path.is_file():
            problems.append(f"A9: kosmo capture missing: {path}")
        elif path.stat().st_size != size:
            problems.append(f"A9: kosmo capture differs from the pinned revision (size): {path}")
    return problems


def inspect_a4(cases, root=ROOT, source=None):
    """A4: the laundry room's git files (collision, washer, garment, the rack's one-garment adapter), its display file
    (built once per checkout from the cleaned scan on Hugging Face), the registered drying rack's package, and for E
    cases each kosmo environment's capture in ``source`` (the kosmo_assets download) at the pinned size."""
    from .a4.cases import DISPLAY, RACK_ASSET, SCENE_FILES, kosmo_files
    problems = []
    for relative in SCENE_FILES:
        if not (root / relative).is_file():
            problems.append(f"A4: scene file missing: {root / relative}")
    if not (root / DISPLAY).is_file():
        problems.append(f"A4: the laundry room's display file is missing: {root / DISPLAY} (build it once: "
                        "evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py, evaluation/task_suites/README.md)")
    index = json.loads((root / "assets/index.json").read_text(encoding="utf-8"))["assets"]
    if RACK_ASSET not in index:
        problems.append(f"A4: {RACK_ASSET} is not registered in assets/index.json")
    else:
        meta = json.loads((root / "assets" / index[RACK_ASSET]).read_text(encoding="utf-8"))
        for field, relative in meta["files"].items():
            if isinstance(relative, str) and relative.startswith("assets/") and not (root / relative).exists():
                problems.append(f"A4: the drying rack's {field} is missing: {root / relative} (bash install.sh)")
    files = kosmo_files(cases)
    if files and source is None:
        problems.append("A4: E cases need the kosmo_assets download (run_suite.py --input)")
    for relative, _, size in (files if source is not None else ()):
        path = Path(source) / relative
        if not path.is_file():
            problems.append(f"A4: kosmo capture missing: {path}")
        elif path.stat().st_size != size:
            problems.append(f"A4: kosmo capture differs from the pinned revision (size): {path}")
    return problems


def inspect_b1(cases, root, source):
    """Check base assets before the runner prepares C copies. The runtime receipt also hashes every E capture."""
    from .b1.cases import kosmo_files

    problems = []
    assets = json.loads((root/'assets/index.json').read_text(encoding='utf-8'))['assets']
    for asset, fields in (
        ('object:project:rice_roll_scan_big_1101_002', ('newton_usd', 'visual_usd')),
        ('articulated:project:eai_ikea_tillreda_microwave_001', ('newton_usd', 'package_visual_usd')),
    ):
        manifest = root/'assets'/assets.get(asset, '')
        if not manifest.is_file():
            problems.append(f'B1: missing asset manifest for {asset}')
            continue
        files = json.loads(manifest.read_text(encoding='utf-8'))['files']
        for field in fields:
            if not (root/files.get(field, '')).is_file():
                problems.append(f'B1: missing {asset} {field}. Run bash install.sh --scene eai_room_fridge_001 --task b1')
    captures = kosmo_files(cases)
    if captures and source is None:
        problems.append('B1: E cases need the kosmo_assets root (--input)')
    elif captures:
        for name, _, size in captures:
            path = Path(source)/name
            if not path.is_file() or path.stat().st_size != size:
                problems.append(f'B1: missing or incomplete Kosmo capture: {path}')
    return problems


def inspect_c6(root=ROOT):
    """C6: the home's splats and collision, the door's and the bottle's files (C scales the bottle at run time; the suite
    has no E)."""
    from .c6.cases import BOTTLE_ASSET, DOOR_ASSET, SCENE_ASSET
    problems = []
    index = json.loads((root / "assets/index.json").read_text(encoding="utf-8"))["assets"]
    for asset, fields in ((SCENE_ASSET, ("visual_usd", "collision_usd")), (DOOR_ASSET, ("newton_usd",)),
                          (BOTTLE_ASSET, ("newton_usd",))):
        if asset not in index:
            problems.append(f"C6: {asset} is not registered in assets/index.json")
            continue
        files = json.loads((root / "assets" / index[asset]).read_text(encoding="utf-8"))["files"]
        for field in fields:
            if not (root / files[field]).is_file():
                problems.append(f"C6: {asset} {field} is missing: {root / files[field]} "
                                "(bash install.sh --scene kosmo_home_crossroom_001)")
    return problems


def inspect_cases(task, cases, root=ROOT, source=None):
    """Return actionable missing/invalid asset messages for selected cases."""
    root = Path(root)
    problems = []
    if task not in ("A3", "A7", "A1", "A9", "A4", "B1", "C6"):
        raise ValueError("task must be A3, A7, A1, A9, A4, B1 or C6")
    if not cases:
        return problems
    if task == "A1":
        return inspect_a1(cases, root, source)
    if task == "B1":
        return inspect_b1(cases, root, source)
    if task == "A9":
        return inspect_a9(cases, root, source)
    if task == "A4":
        return inspect_a4(cases, root, source)
    if task == "C6":
        return inspect_c6(root)
    from .room_layouts import is_rebuilt, layout_for

    for case in cases:
        if is_rebuilt(case):
            try:
                layout_for(task, case)
                from humanoid_newton.runtime.project_catalog import asset_file
                for field in ('visual_usd', 'collision_usd'):
                    path = asset_file(case['variant']['background_asset'], field, root)
                    if not path.is_file():
                        problems.append(f'{case["case_id"]}: missing {field}: {path}')
            except (OSError, KeyError, ValueError) as error:
                problems.append(f'{case["case_id"]}: {error}')
    if task == "A7":
        if any(c.get("variant", {}).get("kind") == "wood" for c in cases):
            texture = Path(os.environ.get("A7_WOOD_TEXTURE", root / "assets/objects/project/eai_b3_desk_75cm_001/textures/desk_wood_scan_matched.png"))
            if not texture.is_file():
                problems.append(f"A7 wood door texture missing: {texture}")
        asset_dir = root / "assets/articulated/project/lower_cabinets_left_3"
        baseline = asset_dir / "b10_right_hinge_100deg.usda"
        if not baseline.is_file():
            problems.append(f"A7 historical 100-degree cabinet missing: {baseline}")
            return problems
        from .a7.door_geometry import generate, variant_text
        kinds = set()
        for case in cases:
            variant = case.get("variant", {})
            if variant.get("kind") == "initial_door_angle_offset" and case["target_door_initial_deg"] > 100:
                kinds.add("hinge_120")
            if variant.get("kind") == "door_dimensions":
                if variant.get("right_width_scale") == 1.1 and variant.get("left_width_scale") == .9 and "right_height_scale" not in variant:
                    kinds.add("width")
                elif variant.get("right_height_scale") == .9 and "right_width_scale" not in variant:
                    kinds.add("height")
                else:
                    problems.append("A7 unsupported physical door dimensions")
        try:
            source = baseline.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            return problems + [f"A7 historical cabinet unreadable: {error}"]
        try:
            generate(source, 'hinge_120')
        except (ValueError, IndexError) as error:
            return problems + [f"A7 historical cabinet lacks the expected 100-degree right hinge: {error}"]
        for kind in sorted(kinds):
            path = asset_dir / f"a7_{kind}_door.usda"
            try:
                if path.read_text(encoding="utf-8") != variant_text(asset_dir, source, kind):
                    problems.append(f"A7 {kind} cabinet differs from the historical baseline: {path}")
            except (OSError, ValueError) as error:
                problems.append(f"A7 {kind} cabinet unavailable or invalid: {error}")
    return problems


def require_cases(task, cases, root=ROOT, source=None):
    """Fail before simulator startup when selected assets are unavailable."""
    problems = inspect_cases(task, cases, root, source)
    if problems:
        raise FileNotFoundError("Selected evaluation assets failed preflight:\n" + "\n".join(problems))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("A3", "A7", "A1", "A9", "A4", "B1", "C6"))
    parser.add_argument("--input", type=Path, help="A1 / A9 / A4 / B1: the kosmo_assets download (E cases)")
    parser.add_argument("--suite", required=True, choices=("ordinary", "generalization"))
    parser.add_argument("--category", choices=list("ABCDE"))
    args = parser.parse_args()
    if args.category and args.suite != "generalization":
        parser.error("--category requires generalization")
    if args.task == "A3":
        from .a3.a3_cases import ordinary_cases, load_cases
        cases = ordinary_cases() if args.suite == "ordinary" else load_cases()["cases"]
    elif args.task == "A1":
        from .a1.cases import ordinary_cases, generalization_cases
        cases = ordinary_cases() if args.suite == "ordinary" else generalization_cases()
    elif args.task == "B1":
        from .b1.cases import ordinary_cases, generalization_cases
        cases = ordinary_cases() if args.suite == "ordinary" else generalization_cases()
    elif args.task == "A9":
        from .a9.cases import ordinary_cases, generalization_cases
        cases = ordinary_cases() if args.suite == "ordinary" else generalization_cases()
    elif args.task == "A4":
        from .a4.cases import ordinary_cases, generalization_cases
        cases = ordinary_cases() if args.suite == "ordinary" else generalization_cases()
    elif args.task == "C6":
        from .c6.cases import ordinary_cases, generalization_cases
        cases = ordinary_cases() if args.suite == "ordinary" else generalization_cases()
    else:
        from .a7.cases import ordinary_cases, generalization_cases
        cases = ordinary_cases() if args.suite == "ordinary" else generalization_cases()
    if args.category:
        cases = [case for case in cases if case["category"] == args.category]
    problems = inspect_cases(args.task, cases, source=args.input)
    if problems:
        print("\n".join(problems))
        raise SystemExit(1)
    print(f"{args.task}: selected scene and fixture files checked for {len(cases)} cases; other assets, USD references and simulation not verified")


if __name__ == "__main__":
    main()
