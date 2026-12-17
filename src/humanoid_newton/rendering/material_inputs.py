"""Reversible scalar material input overrides on composed scene layers."""
import math


def validate_shader_float_overrides(overrides):
    """Accept relative prop shader paths and finite normalized material values."""
    for item in overrides:
        path = item['shader_path']
        if not path.startswith('objects/') or any(part in ('', '.', '..') for part in path.split('/')):
            raise ValueError(f'Expected a relative prop shader path: {path}')
        if not item['inputs']:
            raise ValueError('Material override requires at least one input')
        for name, value in item['inputs'].items():
            if not name.replace('_', '').isalnum() or type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid normalized material input: {name}')


def set_shader_float_overrides(stage, root, overrides):
    """Edit only the current layer; source asset materials and textures survive."""
    from pxr import Sdf, UsdShade
    validate_shader_float_overrides(overrides)
    for item in overrides:
        path = root.rstrip('/') + '/' + item['shader_path']
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdShade.Shader):
            raise ValueError(f'Missing material shader: {path}')
        shader = UsdShade.Shader(prim)
        for name, value in item['inputs'].items():
            existing = shader.GetInput(name)
            if existing and existing.GetTypeName() != Sdf.ValueTypeNames.Float:
                raise ValueError(f'Material input is not scalar float: {path}.{name}')
            shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(value))
