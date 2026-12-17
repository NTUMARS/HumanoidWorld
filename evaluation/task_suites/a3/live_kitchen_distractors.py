import math
import numpy as np
from pxr import UsdGeom,UsdShade,Gf,Sdf

def material(stage,path,color,metal=0.,rough=.45):
    m=UsdShade.Material.Define(stage,path);s=UsdShade.Shader.Define(stage,path+'/surface');s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal);s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface');return m

def distractors(stage):
    # Kitchen kettle and lidded food container; scene preview assets, no task mechanism changes.
    metal=material(stage,'/World/KettleMetal',(.6,.62,.64),.85,.25);black=material(stage,'/World/KettleHandle',(.035,.035,.035),0,.5);plastic=material(stage,'/World/FoodPlastic',(.7,.78,.73),0,.6)
    root=UsdGeom.Xform.Define(stage,'/World/KitchenItems');root.AddTranslateOp().Set(Gf.Vec3d(-6.32,-4.33,.95))
    body=UsdGeom.Cylinder.Define(stage,'/World/KitchenItems/Kettle');body.CreateRadiusAttr(.085);body.CreateHeightAttr(.16);body.CreateAxisAttr('Z');body.AddTranslateOp().Set(Gf.Vec3d(0,0,.08));UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(metal)
    lid=UsdGeom.Sphere.Define(stage,'/World/KitchenItems/Lid');lid.CreateRadiusAttr(.045);lid.AddTranslateOp().Set(Gf.Vec3d(0,0,.16));lid.AddScaleOp().Set(Gf.Vec3f(1,1,.25));UsdShade.MaterialBindingAPI.Apply(lid.GetPrim()).Bind(metal)
    knob=UsdGeom.Sphere.Define(stage,'/World/KitchenItems/Knob');knob.CreateRadiusAttr(.015);knob.AddTranslateOp().Set(Gf.Vec3d(0,0,.18));UsdShade.MaterialBindingAPI.Apply(knob.GetPrim()).Bind(black)
    # Curved carrying handle made as one tube mesh.
    pts=[];faces=[];n=22;k=10
    for i,t in enumerate(np.linspace(0,math.pi,n)):
        center=np.array([.11*math.cos(t),0,.12+.12*math.sin(t)])
        tangent=np.array([-math.sin(t),0,math.cos(t)]);u=np.array([0,1,0]);v=np.cross(tangent,u)
        for a in np.linspace(0,2*math.pi,k,endpoint=False):pts.append(center+.014*(math.cos(a)*u+math.sin(a)*v))
    for i in range(n-1):
        for j in range(k):faces.extend([i*k+j,i*k+(j+1)%k,(i+1)*k+(j+1)%k,(i+1)*k+j])
    mesh=UsdGeom.Mesh.Define(stage,'/World/KitchenItems/Handle');mesh.CreatePointsAttr(pts);mesh.CreateFaceVertexCountsAttr([4]*((n-1)*k));mesh.CreateFaceVertexIndicesAttr(faces);UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(black)
    spout=UsdGeom.Cone.Define(stage,'/World/KitchenItems/Spout');spout.CreateRadiusAttr(.034);spout.CreateHeightAttr(.12);spout.AddTranslateOp().Set(Gf.Vec3d(0,-.11,.11));spout.AddRotateXOp().Set(55.);UsdShade.MaterialBindingAPI.Apply(spout.GetPrim()).Bind(metal)
    box=UsdGeom.Cube.Define(stage,'/World/KitchenItems/FoodBox');box.CreateSizeAttr(2.);box.AddTranslateOp().Set(Gf.Vec3d(0,-.33,.055));box.AddScaleOp().Set(Gf.Vec3f(.105,.07,.055));UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(plastic)
    lid=UsdGeom.Cube.Define(stage,'/World/KitchenItems/FoodBoxLid');lid.CreateSizeAttr(2.);lid.AddTranslateOp().Set(Gf.Vec3d(0,-.33,.115));lid.AddScaleOp().Set(Gf.Vec3f(.11,.075,.009));UsdShade.MaterialBindingAPI.Apply(lid.GetPrim()).Bind(material(stage,'/World/FoodLid',(.18,.3,.23)))
