"""Offline USD materials and metre-scaled projected UVs."""
from ctypes import c_float
import json
import math
from numbers import Real
import os
from pathlib import Path


COUNTERTOP_TEXTURE_REPEAT_M = 2.5


def marble_material(stage, output: Path, root: Path, scene_root: str):
    """Generated greige marble albedo with a restrained polished-stone reflection."""
    from pxr import Sdf, UsdShade
    path = scene_root + '/materials/greige_marble'
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.30)
    shader.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.46)
    reader = UsdShade.Shader.Define(stage, path + '/uv')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, path + '/base_color')
    texture.CreateIdAttr('UsdUVTexture')
    source = root / 'assets/materials/project/greige_marble_001/base_color.png'
    reference = os.path.relpath(source, output.parent) if stage.GetRootLayer().realPath else str(source)
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(reference)
    texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), 'rgb')
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return material


def textured_material(stage, output: Path, root: Path, name: str, source: str, scene_root: str, *,
                      manifest_path='assets/materials/polyhaven/home_001/manifest.json',
                      mdl_parameters: dict | None = None):
    """Use manifest colour, roughness and OpenGL normals without displacement.

    ``mdl_parameters`` opts into an OmniPBR surface alongside the unchanged
    PreviewSurface fallback. Its finite [0, 1] controls are ``normal_strength``
    (0.25), ``reflection_roughness_constant`` (0.5) and
    ``reflection_roughness_texture_influence`` (1.0). ``round_edges_radius``
    defaults to zero and accepts finite nonnegative metres for shading only.
    Authored UVs control scale; the native MDL normal decoder expects the
    manifest's OpenGL normal map.
    """
    from pxr import Gf, Sdf, UsdShade
    parameters = None
    if mdl_parameters is not None:
        defaults = dict(normal_strength=.25, reflection_roughness_constant=.5,
                        reflection_roughness_texture_influence=1., round_edges_radius=0.)
        if not isinstance(mdl_parameters, dict):
            raise ValueError('MDL parameters must be a dictionary or None')
        unknown = set(mdl_parameters) - set(defaults)
        if unknown:
            raise ValueError('Unknown MDL parameters: ' + ', '.join(sorted(map(str, unknown))))
        parameters = {}
        for key, default in defaults.items():
            value = mdl_parameters.get(key, default)
            bounds = 'nonnegative number' if key == 'round_edges_radius' else 'number in [0, 1]'
            error = f'MDL parameter {key} must be a finite {bounds}'
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(error)
            try:
                number = float(value)
            except OverflowError:
                raise ValueError(error) from None
            if (not math.isfinite(c_float(number).value) or number < 0.
                    or (key != 'round_edges_radius' and number > 1.)):
                raise ValueError(error)
            parameters[key] = number
    manifest = json.loads((root / manifest_path).read_text())
    maps = manifest['assets'][source]['maps']

    def texture_reference(channel):
        path = root / maps[channel]['file']
        return Sdf.AssetPath(os.path.relpath(path, output.parent) if stage.GetRootLayer().realPath else str(path))

    # Resolve every required MDL map before authoring any stage opinions.
    mdl_textures = ({channel: texture_reference(channel) for channel in ('Diffuse', 'Rough', 'nor_gl')}
                    if parameters is not None else None)
    material = UsdShade.Material.Define(stage, scene_root + '/materials/' + name)
    surface = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('surface'))
    surface.CreateIdAttr('UsdPreviewSurface')
    reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('uv'))
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    for channel, target, output_type in [('Diffuse', 'diffuseColor', 'rgb'), ('Rough', 'roughness', 'r'), ('nor_gl', 'normal', 'rgb')]:
        if source == 'rough_linen' and channel == 'Diffuse':
            surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set((.68, .65, .57))
            continue
        texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild(channel.lower()))
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(texture_reference(channel))
        texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB' if channel == 'Diffuse' else 'raw')
        texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        value_type = Sdf.ValueTypeNames.Float if output_type == 'r' else Sdf.ValueTypeNames.Float3
        texture.CreateOutput(output_type, value_type)
        if channel == 'nor_gl':
            # Restrained tangent-space bump; preserve the mapped Z component.
            texture.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.7, .7, 2., 1.))
            texture.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-.35, -.35, -1., 0.))
        surface.CreateInput(target, value_type).ConnectToSource(texture.ConnectableAPI(), output_type)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    if parameters is not None:
        mdl = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('mdl'))
        mdl.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
        mdl.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
        for channel, input_name in (('Diffuse', 'diffuse_texture'), ('Rough', 'reflectionroughness_texture'),
                                    ('nor_gl', 'normalmap_texture')):
            texture = mdl.CreateInput(input_name, Sdf.ValueTypeNames.Asset)
            texture.Set(mdl_textures[channel])
            texture.GetAttr().SetColorSpace('sRGB' if channel == 'Diffuse' else 'raw')
        for input_name, value in (('bump_factor', parameters['normal_strength']),
                                  ('reflection_roughness_constant', parameters['reflection_roughness_constant']),
                                  ('reflection_roughness_texture_influence', parameters['reflection_roughness_texture_influence']),
                                  ('metallic_constant', 0.), ('round_edges_radius', parameters['round_edges_radius']),
                                  ('round_edges_roundness', 1.)):
            mdl.CreateInput(input_name, Sdf.ValueTypeNames.Float).Set(value)
        for input_name in ('flip_tangent_u', 'flip_tangent_v', 'enable_emission', 'project_uvw',
                           'round_edges_across_materials'):
            mdl.CreateInput(input_name, Sdf.ValueTypeNames.Bool).Set(False)
        mdl.CreateInput('texture_scale', Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.))
        mdl.CreateOutput('out', Sdf.ValueTypeNames.Token).GetAttr().SetMetadata('renderType', 'material')
        material.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(), 'out')
    return material


def project_uv(mesh, repeat_m: float) -> None:
    """Author face-varying metric UVs using each polygon's dominant world axis."""
    from pxr import Gf, Sdf, Usd, UsdGeom
    transform = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    points = [transform.Transform(Gf.Vec3d(p)) for p in mesh.GetPointsAttr().Get()]
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    uv, offset = [], 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        vertices = [points[i] for i in indices[offset:offset+count]]
        normal = Gf.Cross(vertices[1]-vertices[0], vertices[2]-vertices[0])
        dominant = max(range(3), key=lambda i: abs(normal[i]))
        axes = [i for i in range(3) if i != dominant]
        uv.extend((p[axes[0]] / repeat_m, p[axes[1]] / repeat_m) for p in vertices)
        offset += count
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying').Set(uv)


def texture_box(stage, prim, material, repeat_m: float) -> None:
    """Separate textured box visuals from the original primitive box collider."""
    from pxr import UsdGeom, UsdPhysics, UsdShade
    has_collision = prim.HasAPI(UsdPhysics.CollisionAPI)
    prim.RemoveAPI(UsdPhysics.CollisionAPI)
    prim.SetTypeName('Xform')
    if has_collision:
        collider = UsdGeom.Cube.Define(stage, prim.GetPath().AppendChild('collision'))
        collider.CreateSizeAttr(1.)
        collider.CreatePurposeAttr('guide')
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, prim.GetPath().AppendChild('visual'))
    mesh.CreatePointsAttr([(-.5,-.5,-.5),(.5,-.5,-.5),(.5,.5,-.5),(-.5,.5,-.5),
                          (-.5,-.5,.5),(.5,-.5,.5),(.5,.5,.5),(-.5,.5,.5)])
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    mesh.CreateSubdivisionSchemeAttr('none')
    project_uv(mesh, repeat_m)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


TEXTURE_CHOICES = ('plain', 'marble', 'wood', 'floor', 'fabric')


def apply_home_materials(stage, output: Path, root: Path, scene_root: str,
                        material_manifest: str = 'assets/materials/polyhaven/home_001/manifest.json',
                        texture_overrides: dict | None = None) -> dict:
    """Bind the textured home finishes. ``texture_overrides`` maps a structure primitive name to one of
    ``TEXTURE_CHOICES`` (task randomization L0); ``plain`` keeps the primitive's flat material colour."""
    from pxr import Usd, UsdGeom, UsdShade
    wood = textured_material(stage, output, root, 'oak_pbr', 'white_oak_veneer', scene_root,
                             manifest_path=material_manifest)
    floor = textured_material(stage, output, root, 'floor_pbr', 'wood_floor', scene_root,
                              manifest_path=material_manifest)
    fabric = textured_material(stage, output, root, 'linen_pbr', 'rough_linen', scene_root,
                               manifest_path=material_manifest)
    rug = textured_material(stage, output, root, 'rug_pbr', 'Carpet014', scene_root,
                            manifest_path='assets/materials/ambientcg/carpet_014/manifest.json')
    from .household_props import _material
    wall = _material(stage, 'matte_wall', (.67,.65,.60), .9, scene_root)
    marble = marble_material(stage, output, root, scene_root)
    overrides = texture_overrides or {}
    if set(overrides.values()) - set(TEXTURE_CHOICES):
        raise ValueError(f'Unknown surface texture override: {overrides}')
    textures = dict(marble=(marble, COUNTERTOP_TEXTURE_REPEAT_M), wood=(wood, .25), floor=(floor, 2.), fabric=(fabric, .65))
    for prim in list(stage.GetPrimAtPath(scene_root + '/structure').GetChildren()):
        name = prim.GetName()
        if name in overrides:
            if overrides[name] != 'plain':
                texture_box(stage, prim, *textures[overrides[name]])
        elif name == 'floor':
            texture_box(stage, prim, floor, 2.)
        elif name == 'living_rug':
            texture_box(stage, prim, rug, 1.2)
        elif name.startswith(('north_wall', 'front_wall', 'exterior_', 'public_partition_', 'room_partition_', 'room_divider_')):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(wall)
        elif name in ('island_top', 'counter_back_top') or name.startswith('counter_top'):
            texture_box(stage, prim, marble, COUNTERTOP_TEXTURE_REPEAT_M)
        elif name.startswith('upper_cabinet_'):
            texture_box(stage, prim, wood, .25)
        elif name.startswith('curtain_') or name == 'sofa_chaise':
            texture_box(stage, prim, fabric, .65)
    for prim in list(stage.GetPrimAtPath(scene_root + '/floor_finish').GetChildren()):
        texture_box(stage, prim, floor, 2.)
    furniture = stage.GetPrimAtPath(scene_root + '/furniture')
    if furniture:
        for parent in furniture.GetChildren():
            name = parent.GetName()
            material = wood if name in ('dining_table', 'study_desk', 'television_cabinet') else fabric if name == 'sofa' or name.startswith('dining_chair_') else None
            if material is None:
                continue
            UsdShade.MaterialBindingAPI.Apply(parent).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            for prim in Usd.PrimRange(parent):
                if prim.IsA(UsdGeom.Mesh):
                    project_uv(UsdGeom.Mesh(prim), .12 if material == fabric else .40)
        if material_manifest.endswith('/home_002/manifest.json'):
            from .household_props import _material
            sofa = stage.GetPrimAtPath(scene_root + '/furniture/sofa')
            if sofa:
                teal = _material(stage, 'retro_teal_sofa', (.12, .22, .24), .68, scene_root)
                UsdShade.MaterialBindingAPI.Apply(sofa).Bind(
                    teal, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    return dict(source='Poly Haven and ambientCG CC0 plus project-generated marble albedo', maps=12,
                marble='material:project:greige_marble_001', resolution='source manifests',
                displacement_geometry=False, uv='metric per-face projection')
