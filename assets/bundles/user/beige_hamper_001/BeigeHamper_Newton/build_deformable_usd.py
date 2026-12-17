from runtime_setup import configure
configure()
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,UsdVol,Sdf,Vt,Gf
from gaussian_skin import GaussianSkin
from deformable_geometry import frame_polylines
from cloth_lining import ClothLining
from cloth_backing import backing_vertices,backing_color
ROOT=Path(__file__).resolve().parent

def attr(p,name,typ,value):p.CreateAttribute(name,typ,custom=True).Set(value)

def main():
    source=Usd.Stage.Open(str(ROOT/'BeigeHamper.usd'));source.Flatten().Export(str(ROOT/'BeigeHamper_Deformable.usd'))
    stage=Usd.Stage.Open(str(ROOT/'BeigeHamper_Deformable.usd'));root=stage.GetDefaultPrim()
    root.RemoveAPI(UsdPhysics.RigidBodyAPI);root.RemoveAPI(UsdPhysics.MassAPI)
    for name in list(root.GetPropertyNames()):
        if name.startswith('physics:'):root.RemoveProperty(name)
    stage.RemovePrim('/Hamper/Collision');stage.RemovePrim('/Hamper/PhysicsMaterial')
    skin=GaussianSkin();cfg=json.loads((ROOT/'deformable_config.json').read_text(encoding='utf-8-sig'))
    attr(root,'hamper:physicsConfigJSON',Sdf.ValueTypeNames.String,json.dumps(cfg))
    root.SetCustomDataByKey('simulation','Newton VBD cloth with reinforced rim, XPBD compliant rim support, rigid fixture legs. Use run_deformable.py.')
    root.SetCustomDataByKey('physicsCalibration','UNMEASURED: physical and material values remain tunable estimates.')
    lines=frame_polylines();all_lines=np.concatenate(lines)
    attr(root,'hamper:frameLinePoints',Sdf.ValueTypeNames.Point3fArray,Vt.Vec3fArray.FromNumpy(all_lines))
    attr(root,'hamper:frameLineOffsets',Sdf.ValueTypeNames.IntArray,[0,len(lines[0]),len(all_lines)])
    for side,line in enumerate(lines):
        body=UsdGeom.Xform.Define(stage,f'/Hamper/Frames/Support_{side}').GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body).CreateRigidBodyEnabledAttr(True)
        mass=UsdPhysics.MassAPI.Apply(body);mass.CreateMassAttr(cfg['frame_mass_kg']/2);mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.012,.012,.003));mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,0))
        joint=UsdPhysics.FixedJoint.Define(stage,f'/Hamper/Fixtures/FixedSupport_{side}');joint.CreateBody1Rel().SetTargets([body.GetPath()])
        for i,(a,b) in enumerate(zip(line[:-1],line[1:])):
            axis=b-a;z=axis/np.linalg.norm(axis);reference=[1,0,0] if abs(z[1])>.9 else [0,1,0];x=np.cross(reference,z);x/=np.linalg.norm(x);y=np.cross(z,x)
            q=Rotation.from_matrix(np.stack([x,y,z],axis=1)).as_quat()
            tube=UsdGeom.Capsule.Define(stage,f'{body.GetPath()}/Tube_{i}');tube.CreateRadiusAttr(.0055);tube.CreateHeightAttr(float(np.linalg.norm(axis)));tube.CreateAxisAttr('Z')
            tube.AddTranslateOp().Set(Gf.Vec3d(*((a+b)/2).tolist()));tube.AddOrientOp().Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3].tolist())))
            tube.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(tube.GetPrim())
    mesh=UsdGeom.Mesh.Define(stage,'/Hamper/Simulation/BagMesh');mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(skin.v));mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(skin.f),3,np.int32)));mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(skin.f.ravel()))
    mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True);mesh.CreateVisibilityAttr('invisible')
    mesh.GetPrim().AddAppliedSchema('PhysicsDeformableBodyAPI');mesh.GetPrim().AddAppliedSchema('PhysicsSurfaceDeformableSimAPI')
    UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateMassAttr(cfg['bag_and_rim_mass_kg'])
    attr(mesh.GetPrim(),'physics:restBendAnglesDefault',Sdf.ValueTypeNames.Token,'restShape')
    attr(mesh.GetPrim(),'hamper:pinnedVertices',Sdf.ValueTypeNames.IntArray,Vt.IntArray.FromNumpy(skin.pins))
    attr(mesh.GetPrim(),'hamper:rimVertices',Sdf.ValueTypeNames.IntArray,Vt.IntArray.FromNumpy(skin.rim))
    attr(mesh.GetPrim(),'hamper:attachmentMode',Sdf.ValueTypeNames.String,'24 cage vertices attached to the fixed rigid support fixture; continuous bag/rim/bottom mesh')
    rim_faces=skin.v[skin.f,2].mean(1)>=cfg['rim_band_start_z_m']
    for name,ids,ke,bend in [('FirmBag',np.flatnonzero(~rim_faces),cfg['bag_stretch_stiffness'],cfg['bag_bending_stiffness']),('ElasticRim',np.flatnonzero(rim_faces),cfg['rim_stretch_stiffness'],cfg['rim_bending_stiffness'])]:
        subset=UsdGeom.Subset.Define(stage,f'/Hamper/Simulation/BagMesh/{name}');subset.CreateElementTypeAttr('face');subset.CreateIndicesAttr(Vt.IntArray.FromNumpy(ids.astype(np.int32)));subset.CreateFamilyNameAttr('materialBind')
        attr(subset.GetPrim(),'hamper:stretchStiffness',Sdf.ValueTypeNames.Float,ke);attr(subset.GetPrim(),'hamper:bendingStiffness',Sdf.ValueTypeNames.Float,bend)
    material=UsdShade.Material.Define(stage,'/Hamper/Materials/BagPhysics');material.GetPrim().AddAppliedSchema('PhysicsSurfaceDeformableMaterialAPI')
    attr(material.GetPrim(),'physics:surfaceStretchStiffness',Sdf.ValueTypeNames.Float,cfg['bag_stretch_stiffness']);attr(material.GetPrim(),'physics:surfaceShearStiffness',Sdf.ValueTypeNames.Float,cfg['bag_stretch_stiffness']);attr(material.GetPrim(),'physics:surfaceBendStiffness',Sdf.ValueTypeNames.Float,cfg['bag_bending_stiffness'])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material,materialPurpose='physics')
    binding=UsdGeom.Scope.Define(stage,'/Hamper/Simulation/SkinBinding').GetPrim()
    for name,value in [('sourceCount',skin.original_count),('bottomCount',skin.bottom_count),('feetCount',skin.feet_count)]:attr(binding,'skin:'+name,Sdf.ValueTypeNames.Int,value)
    attr(binding,'skin:rawFloat32Records',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(skin.raw.ravel()))
    attr(binding,'skin:sourceOrigin',Sdf.ValueTypeNames.Double3,Gf.Vec3d(*skin.origin))
    attr(binding,'skin:localToSourceRotation',Sdf.ValueTypeNames.Matrix3d,Gf.Matrix3d(skin.rotation.tolist()))
    attr(binding,'skin:displayOpacities',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(skin.alpha.ravel()))
    attr(binding,'skin:rigidMask',Sdf.ValueTypeNames.BoolArray,Vt.BoolArray(skin.rigid.tolist()))
    attr(binding,'skin:vertexIndices',Sdf.ValueTypeNames.IntArray,Vt.IntArray.FromNumpy(skin.nodes.astype(np.int32).ravel()))
    attr(binding,'skin:vertexWeights',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(skin.weights.astype(np.float32).ravel()))
    attr(binding,'skin:influencesPerPoint',Sdf.ValueTypeNames.Int,12)
    attr(binding,'skin:method',Sdf.ValueTypeNames.String,'Continuous weighted local rigid motion, covariance transported by the fitted deformation gradient; fixed support tubes remain rigid')
    lining=ClothLining(skin);lp,lc=lining.deform(skin.v)
    value,axes=np.linalg.eigh(lc);bad=np.linalg.det(axes)<0;axes[bad,:,-1]*=-1
    q=Rotation.from_matrix(axes).as_quat().astype(np.float32)
    g=UsdVol.ParticleField3DGaussianSplat.Define(stage,'/Hamper/ClothOpacityLining').GetPrim()
    attr(g,'positions',Sdf.ValueTypeNames.Point3fArray,Vt.Vec3fArray.FromNumpy(lp))
    attr(g,'orientations',Sdf.ValueTypeNames.QuatfArray,Vt.QuatfArray.FromNumpy(q))
    attr(g,'scales',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(np.sqrt(np.maximum(value,1e-12)).astype(np.float32)))
    attr(g,'opacities',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(lining.alpha.ravel()))
    attr(g,'radiance:sphericalHarmonicsDegree',Sdf.ValueTypeNames.Int,0)
    attr(g,'radiance:sphericalHarmonicsCoefficients',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy((lining.rgb-.5)/.28209479177387814))
    attr(g,'lining:cageVertexIndices',Sdf.ValueTypeNames.IntArray,Vt.IntArray.FromNumpy(lining.faces.ravel()))
    attr(g,'lining:barycentricWeights',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(lining.weights.ravel()))
    attr(g,'lining:sourceColors',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(lining.rgb))
    g.SetCustomDataByKey('provenance','INFERRED interior opacity coverage, 6 mm inset from continuous cage, colors sampled from scan. Captured Gaussian alpha is not physical fabric transmission. Optional appearance aid; source records untouched.')
    UsdGeom.Boundable(g).CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([lp.min(0)-.02,lp.max(0)+.02],np.float32)))
    backing=UsdGeom.Mesh.Define(stage,'/Hamper/ClothOpaqueBacking')
    backing.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(backing_vertices(skin.v,skin.f)))
    backing.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(skin.f),3,np.int32)))
    backing.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(skin.f.ravel()))
    backing.CreateDoubleSidedAttr(True);backing.CreateSubdivisionSchemeAttr('none')
    color=np.array(backing_color(skin))/255.
    backing.CreateDisplayColorAttr([Gf.Vec3f(*color.tolist())]);backing.CreateDisplayOpacityAttr([1.])
    backing.GetPrim().SetCustomDataByKey('provenance','Inferred opaque interior shell, 8 mm inset, for side/corner light-leak closure. No collision or source scan edits. Uses the same continuous cloth cage deformation.')
    mat=UsdShade.Material.Define(stage,'/Hamper/Materials/OpaqueClothBacking')
    shader=UsdShade.Shader.Define(stage,'/Hamper/Materials/OpaqueClothBacking/Shader');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color.tolist()))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(1.)
    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(1.)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(backing.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    check=GaussianSkin(ROOT/'BeigeHamper_Deformable.usd')
    assert check.raw[:40200].tobytes()==skin.raw[:40200].tobytes()
    assert np.allclose(check.p,skin.p) and np.array_equal(check.rigid,skin.rigid)
    print(json.dumps({'usd':'BeigeHamper_Deformable.usd','source_points':40200,'bottom_points':skin.bottom_count,'foot_points':skin.feet_count,'cage_vertices':len(skin.v),'cage_faces':len(skin.f),'fixed_rigid_supports':2,'raw_original_sha256':hashlib.sha256(skin.raw[:40200].tobytes()).hexdigest()},indent=2))

if __name__=='__main__':main()
