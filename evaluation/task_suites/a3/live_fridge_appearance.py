import json
from pathlib import Path
from pxr import UsdGeom,UsdShade,Gf,Sdf
R=Path(__file__).resolve().parent
fridgeroot="/World/envs/env_0/objects/refrigerator"

def material(stage,path,color,metal=0.,rough=.45):
    m=UsdShade.Material.Define(stage,path);s=UsdShade.Shader.Define(stage,path+'/surface');s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal);s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface');return m

def appearance(stage,kind,folder):
    from scene_appearance import apply_scene_appearance
    record=json.loads((R/'appearance_presets'/f'{kind}.json').read_text())
    apply_scene_appearance(stage,record,folder)

def exterior(stage,kind):
    m=material(stage,'/World/PreviewMetal',(.66,.68,.70) if kind=='silver_brushed_metal' else (.11,.12,.14),.9 if kind=='silver_brushed_metal' else .35,.3 if kind=='silver_brushed_metal' else .45)
    shader=UsdShade.Shader.Get(stage,'/World/PreviewMetal/surface')
    shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*((.16,.17,.18) if kind=='silver_brushed_metal' else (.018,.02,.025))))
    count=0
    for p in stage.Traverse():
        path=str(p.GetPath()).lower()
        if path.startswith(fridgeroot.lower()) and p.IsA(UsdGeom.Gprim) and not any(x in path for x in ('handle','collision','collider','seal','interior')):
            if p.GetAttribute('physics:collisionEnabled').Get():continue
            UsdShade.MaterialBindingAPI.Apply(p).Bind(m,UsdShade.Tokens.strongerThanDescendants);count+=1
    assert count,'no exterior meshes'
