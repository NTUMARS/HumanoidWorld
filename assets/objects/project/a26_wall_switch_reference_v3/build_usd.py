"""Offline build: project-authored single rocker, referenced to real Vivace KB31.

Dimensions from the downloaded 2022 manufacturer datasheet, not manufacturer CAD.
Photo-derived proportions and unmeasured mechanics are explicit in provenance.
No scan inputs or existing A26 versions are overwritten by this builder.
"""
from pathlib import Path
import json,hashlib,importlib.util
import numpy as np
import trimesh
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Gf,Vt
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
helper_path=ROOT/'assets/objects/project/ceramic_studio_green_rack_001/build_usd.py'
loader=importlib.util.spec_from_file_location('registered_rounded_parts',helper_path);parts=importlib.util.module_from_spec(loader);loader.loader.exec_module(parts);parts.ROOT_PRIM='/Switch'
DETENT=np.radians(4.);PLATE=.087;HALF=PLATE/2;HOLE_Y=.0275;HOLE_Z=.0265
HINGES={'rocker':np.array([.004,0.,0.])}

def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')
def fingerprint(p):return dict(file=str(p.relative_to(HERE)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)

def rect(y,z,r,n=12):
    p=[]
    for cy,cz,start in [(y-r,z-r,0),(-y+r,z-r,90),(-y+r,-z+r,180),(y-r,-z+r,270)]:
        for a in np.radians(np.linspace(start,start+90,n,endpoint=False)):p.append([cy+r*np.cos(a),cz+r*np.sin(a)])
    return np.asarray(p)

def frame_ring():
    # Closed annular cross-section. Visible crown has a 1.2 mm rolled edge.
    profile=[(-.004,HALF,HALF,.0015),(.0028,HALF,HALF,.0015)]
    for t in np.linspace(0,np.pi/2,7)[1:]:
        d=.0012*(1-np.cos(t));profile.append((.0028+.0012*np.sin(t),HALF-d,HALF-d,.0015))
    profile.extend([(.004,HOLE_Y+.0006,HOLE_Z+.0006,.001),(.0034,HOLE_Y,HOLE_Z,.001),(-.004,HOLE_Y,HOLE_Z,.001)])
    loops=[np.c_[np.full(48,x),rect(y,z,r)] for x,y,z,r in profile];P=np.concatenate(loops);F=[]
    for j in range(len(loops)):
        a=j*48;b=((j+1)%len(loops))*48
        for i in range(48):k=(i+1)%48;F.extend([(a+i,a+k,b+k),(a+i,b+k,b+i)])
    m=trimesh.Trimesh(P,np.array(F),process=False);m.fix_normals(multibody=True);assert m.is_watertight and m.volume>0
    return np.asarray(m.vertices),np.asarray(m.faces),np.asarray(m.vertex_normals)

def mesh(stage,path,P,F,N,material=None,collision=False):
    if material is not None:parts.visual_mesh(stage,path,P,N,F,material)
    else:
        m=UsdGeom.Mesh.Define(stage,path);m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(P,'f4')));m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F),3,np.int32)));m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(F,'i4').ravel()));m.CreateSubdivisionSchemeAttr('none');m.CreateVisibilityAttr('invisible');m.CreatePurposeAttr('guide')
    if collision:
        prim=stage.GetPrimAtPath(path);UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True);UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')

def rounded(stage,path,size,centre,material,radius=.0007,collide=True):
    points,normals=parts.rounded_box(size,radius,steps=4);used,F=parts.oriented_hull(points);P=points[used]+np.asarray(centre);N=normals[used]
    mesh(stage,path+'_visual',P,F,N,material)
    if collide:mesh(stage,path+'_collision',P,F,N,collision=True)
    return dict(vertices=len(P),triangles=len(F),bounds_m=[P.min(0).tolist(),P.max(0).tolist()])

def cube(stage,path,size,centre):
    p=UsdGeom.Cube.Define(stage,path);p.CreateSizeAttr(1.);p.AddTranslateOp().Set(Gf.Vec3d(*map(float,centre)));p.AddScaleOp().Set(Gf.Vec3f(*map(float,size)));p.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(p.GetPrim()).CreateCollisionEnabledAttr(True)

def main():
    report=HERE/'qualification.json'
    if report.exists() and json.loads(report.read_text()).get('native_success'):raise RuntimeError('Preserve a validated version; create a new asset version')
    stage=Usd.Stage.CreateInMemory();UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
    root=UsdGeom.Xform.Define(stage,'/Switch');stage.SetDefaultPrim(root.GetPrim());UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    white=parts.define_material(stage,'white_polycarbonate',dict(color=(.79,.79,.765),roughness=.26));dark=parts.define_material(stage,'recess_polycarbonate',dict(color=(.055,.058,.060),roughness=.43));steel=parts.define_material(stage,'mount_metal',dict(color=(.36,.38,.40),roughness=.29));brass=parts.define_material(stage,'terminal_brass',dict(color=(.42,.29,.11),roughness=.3))
    # Metal finish; no generated textures, brand graphics, or photo colour baking.
    for mat in [steel,brass]:
        UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath())+'/surface')).GetInput('metallic').Set(.8);UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath())+'/mdl')).GetInput('metallic_constant').Set(.8)
    base=stage.DefinePrim('/Switch/base','Xform');UsdPhysics.RigidBodyAPI.Apply(base);UsdPhysics.FixedJoint.Define(stage,'/Switch/mount').CreateBody1Rel().SetTargets(['/Switch/base'])
    P,F,N=frame_ring();mesh(stage,'/Switch/base/surround_visual',P,F,N,white)
    for name,lo,hi in [('left',[-.004,-HALF,-HALF],[.004,-HOLE_Y,HALF]),('right',[-.004,HOLE_Y,-HALF],[.004,HALF,HALF]),('top',[-.004,-HOLE_Y,HOLE_Z],[.004,HOLE_Y,HALF]),('bottom',[-.004,-HOLE_Y,-HALF],[.004,HOLE_Y,-HOLE_Z])]:
        lo=np.array(lo);hi=np.array(hi);cube(stage,'/Switch/base/frame_'+name+'_collision',hi-lo,(hi+lo)/2)
    stats={}
    stats['rear_housing']=rounded(stage,'/Switch/base/rear_housing',[.030,.052,.052],[-.020,0,0],dark,.0012)
    # Ring-shaped mounting grid: its faces never overlap the recessed backplate.
    for label,lo,hi in [('left',[-.005,-.0365,-.0365],[-.003,-.0278,.0365]),('right',[-.005,.0278,-.0365],[-.003,.0365,.0365]),('top',[-.005,-.0278,.0268],[-.003,.0278,.0365]),('bottom',[-.005,-.0278,-.0365],[-.003,.0278,-.0268])]:
        lo=np.array(lo);hi=np.array(hi);stats['mounting_grid_'+label]=rounded(stage,'/Switch/base/mounting_grid_'+label,hi-lo,(lo+hi)/2,white,.0006,False)
    stats['recess_back']=rounded(stage,'/Switch/base/recess_back',[.002,.055,.053],[-.004,0,0],dark,.0005)
    # The hidden mounting frame is a simplified engineering detail. The
    # published 60.3 mm fastener spacing is retained; no electrical behaviour.
    for sign in [-1,1]:
        stats[f'mount_ear_{sign}']=rounded(stage,f'/Switch/base/mount_ear_{sign+1}',[.0015,.008,.018],[-.0035,sign*.03015,0],steel,.0005,False)
    for body,hinge in HINGES.items():
        prim=stage.DefinePrim('/Switch/'+body,'Xform');UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.003);x=UsdGeom.Xform(prim);x.AddTranslateOp().Set(Gf.Vec3d(*hinge));x.AddRotateYOp().Set(float(np.degrees(DETENT)))
        stats[body]=rounded(stage,'/Switch/'+body+'/paddle',[.0033,.0505,.0505],[.00055,0,0],white,.0008)
        joint_name='rocker_hinge' if body=='rocker' else 'left_rocker_hinge';j=UsdPhysics.RevoluteJoint.Define(stage,'/Switch/'+joint_name);j.CreateBody0Rel().SetTargets(['/Switch/base']);j.CreateBody1Rel().SetTargets(['/Switch/'+body]);j.CreateAxisAttr('Y');j.CreateLocalPos0Attr(Gf.Vec3f(*hinge));j.CreateLocalPos1Attr(Gf.Vec3f(0,0,0));j.CreateLowerLimitAttr(float(-np.degrees(DETENT)));j.CreateUpperLimitAttr(float(np.degrees(DETENT)))
    stage.GetRootLayer().Export(str(HERE/'switch.usda'))
    # Standalone visual and collider layers retain identical component frames.
    visual=Usd.Stage.Open(str(HERE/'switch.usda'));visual.Flatten().Export(str(HERE/'visual.usdc'));visual=Usd.Stage.Open(str(HERE/'visual.usdc'))
    collision=Usd.Stage.Open(str(HERE/'switch.usda'));collision.Flatten().Export(str(HERE/'collision.usdc'));collision=Usd.Stage.Open(str(HERE/'collision.usdc'))
    for p in list(visual.Traverse()):
        if p.HasAPI(UsdPhysics.CollisionAPI) or p.IsA(UsdPhysics.Joint):visual.RemovePrim(p.GetPath())
        else:
            for api in [UsdPhysics.ArticulationRootAPI,UsdPhysics.RigidBodyAPI,UsdPhysics.MassAPI]:
                if p.HasAPI(api):p.RemoveAPI(api)
    for p in list(collision.Traverse()):
        if p.GetTypeName()=='Mesh' and not p.HasAPI(UsdPhysics.CollisionAPI):collision.RemovePrim(p.GetPath())
    visual.GetRootLayer().Save();collision.GetRootLayer().Save()
    provenance=dict(creation='Project-authored procedural reference reconstruction; no vendor CAD imported',manufacturer_reference='Schneider Electric Vivace KB31_1_WE, 2022-06-10 datasheet',product_url='https://www.se.com/th/en/product/KB31_1_WE/switch-vivace-16ax-250v-1-way-1-gang-white/',datasheet_url='https://kelanicables.com/front_img/220616051107Vivace_KB31_1_WE_%281%29.pdf',manual_url='https://www.se.com/sg/en/download/document/IS18039/',reference_files=[fingerprint(p) for p in [HERE/'references/KB31_1_WE.pdf',HERE/'references/single_datasheet_page1.png']],documented=dict(faceplate_width_height_m=[.087,.087],projecting_depth_m=.008,embedding_depth_m=.035,fastener_spacing_m=.0603,gangs=1,material='white polycarbonate'),estimated_from_front_photo=dict(button_width_height_m=[.0505,.0505],button_centre_tangent_m=[0.],corner_radii_m=[.0008,.0015]),engineering_assumptions=dict(detent_deg=4.,rocker_mass_kg=.003,stiffness_nm_per_rad=1.5,damping_nm_s_per_rad=.001,hinge_locations_m={k:v.tolist() for k,v in HINGES.items()},hidden_housing='simplified annular mounting grid and closed rear housing; electrical internals not reconstructed'),reference_copyright='Reference PDF/photo copyright Schneider Electric; reference-only, not applied as texture',not_a_scan_asset=True,not_manufacturer_cad=True,helper_reused=str(helper_path.relative_to(ROOT)))
    write(HERE/'provenance.json',provenance)
    meta=dict(id='articulated:project:a26_wall_switch_reference_v3',type='articulated',status='reference_reconstruction_pending_native_validation',files={k:str((HERE/v).relative_to(ROOT)) for k,v in [('newton_usd','switch.usda'),('visual_usd','visual.usdc'),('collision_usd','collision.usdc')]},joint_behaviors=[dict(kind='bistable_switch',joint=n,detent_rad=float(DETENT),stiffness_nm_per_rad=1.5,damping_nm_s_per_rad=.001) for n in ['rocker_hinge']],provenance='provenance.json',limitations=['Project-authored reference reconstruction, not a scan or original manufacturer CAD.','Published dimensions, photo-derived proportions and estimated mechanics are recorded separately.','No electrical circuit certification or measured actuation-force calibration.'])
    write(HERE/'asset.json',meta);write(HERE/'build_report.json',dict(parts=stats,frame_triangles=len(F),frame_vertices=len(P),input_scan_modified=False));print(json.dumps(dict(asset=meta['id'],path=str(HERE),parts=len(stats)),indent=2))
if __name__=='__main__':main()
