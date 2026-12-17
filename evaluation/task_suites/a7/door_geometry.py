"""Build A7 dimension variants from the versioned cabinet physics asset."""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASSET_DIR = ROOT / "assets/articulated/project/lower_cabinets_left_3"
SOURCE = ASSET_DIR / "b10_right_hinge_100deg.usda"
VARIANTS = {"width": {"left_door": (.9, 1.), "right_door": (1.1, 1.)},
            "height": {"left_door": (1., 1.), "right_door": (1., .9)}}

def door_section(text, name):
    start = text.index('    def Xform "' + name + '" (')
    end = text.index('    def PhysicsRevoluteJoint "', start)
    return start, end, text[start:end]

def resized_door(section, width_factor, height_factor):
    """Scale around the hinge; preserve thickness and density, recompute inertia."""
    pattern = r'(float3 xformOp:scale = \()([^)]+)(\))'
    match = re.search(pattern, section)
    if not match:
        raise ValueError("door collision board scale missing")
    dims = [float(x.strip()) for x in match.group(2).split(",")]
    if len(dims) != 3 or min(dims) <= 0:
        raise ValueError("invalid door board dimensions")
    x, y, z = dims[0], dims[1]*width_factor, dims[2]*height_factor
    mass_match = re.search(r'float physics:mass = ([0-9.eE+-]+)', section)
    if not mass_match:
        raise ValueError("door mass missing")
    mass = float(mass_match.group(1))*width_factor*height_factor
    inertia = (mass*(y*y+z*z)/12, mass*(x*x+z*z)/12, mass*(x*x+y*y)/12)
    fmt = lambda values: ", ".join(format(v, ".12g") for v in values)
    def replace_required(pattern, replacement, text):
        result, count = re.subn(pattern, replacement, text, count=1)
        if count != 1:
            raise ValueError("missing required door asset field: " + pattern)
        return result
    section = replace_required(pattern, lambda m: m.group(1)+fmt((x,y,z))+m.group(3), section)
    section = replace_required(r'(float physics:mass = )([0-9.eE+-]+)', lambda m:m.group(1)+format(mass,".12g"), section)
    section = replace_required(r'(float3 physics:diagonalInertia = \()([^)]+)(\))', lambda m:m.group(1)+fmt(inertia)+m.group(3), section)
    def vector(match):
        parts=[float(v.strip()) for v in match.group(2).split(",")]
        return match.group(1)+fmt((parts[0],parts[1]*width_factor,parts[2]*height_factor))+match.group(3)
    section = replace_required(r'(point3f physics:centerOfMass = \()([^)]+)(\))', vector, section)
    # Only the board translation, not the rigid body's hinge transform.
    marker=section.index('def Cube "board"')
    before, after=section[:marker], section[marker:]
    after=replace_required(r'(double3 xformOp:translate = \()([^)]+)(\))', vector, after)
    def points(match):
        def point(m):
            vals=[float(v.strip()) for v in m.group(1).split(",")]
            return "("+fmt((vals[0],vals[1]*width_factor,vals[2]*height_factor))+")"
        return match.group(1)+re.sub(r'\(([^()]+)\)',point,match.group(2))+match.group(3)
    after=replace_required(r'(point3f\[\] points = \[)([^]]+)(\])',points,after)
    return before+after

def replace_right_stop(source, previous, target):
    joint = re.search(r'    (?:def PhysicsRevoluteJoint|over) "right_hinge"(?=\s|\()[^\n]*\n.*?\n    }',
                      source, re.DOTALL)
    if joint is None:
        raise ValueError("right hinge definition missing")
    text, count = re.subn(rf'(float physics:upperLimit = ){previous}(?:\.0+)?(?=\s)',
                          rf'\g<1>{target}', joint.group())
    if count != 1:
        raise ValueError(f"expected historical {previous}-degree right hinge")
    return source[:joint.start()] + text + source[joint.end():]


def generate(source, kind):
    if kind == "hinge_120":
        return replace_right_stop(source, 100, 120)
    if kind not in VARIANTS:
        raise ValueError("unknown A7 door geometry variant")
    for name, (width, height) in VARIANTS[kind].items():
        start,end,section=door_section(source,name)
        source=source[:start]+resized_door(section,width,height)+source[end:]
    return source

def variant_text(directory, source, kind):
    if kind in VARIANTS and '@./lower_cabinets_left_3.usda@' in source:
        # The archived 100-degree asset only overrides the base cabinet's stop.
        replace_right_stop(source, 100, 120)
        authored = (directory / 'lower_cabinets_left_3.usda').read_text(encoding='utf-8')
        source = replace_right_stop(authored, 90, 100)
    return generate(source, kind)


def resolve_variant(kind):
    """Use only dimension assets generated from the retained 100-degree baseline."""
    if kind not in (*VARIANTS, "hinge_120"):
        raise ValueError("unknown A7 door geometry variant")
    target = ASSET_DIR / f"a7_{kind}_door.usda"
    if not SOURCE.is_file() or not target.is_file():
        raise FileNotFoundError("A7 needs its historical 100-degree cabinet and dimension asset; restore the original baseline and run door_geometry.py")
    expected = variant_text(ASSET_DIR, SOURCE.read_text(encoding="utf-8"), kind)
    if target.read_text(encoding="utf-8") != expected:
        raise ValueError("A7 dimension asset does not match the retained 100-degree baseline")
    return target.relative_to(ROOT).as_posix()

def build_variants():
    original=SOURCE.read_text(encoding="utf-8")
    for kind in (*VARIANTS, "hinge_120"):
        target = ASSET_DIR / f"a7_{kind}_door.usda"
        expected = variant_text(ASSET_DIR, original, kind)
        if target.is_file():
            if target.read_text(encoding="utf-8") != expected:
                raise ValueError(f"Existing variant differs from the training cabinet: {target}")
        else:
            target.write_text(expected, encoding="utf-8", newline="\n")

if __name__ == "__main__":
    build_variants()
