"""OVRTX rendering adapter: clear glass and transparent amber water.

Uses the original asset's NVIDIA BSD-3-Clause MDL material dependency.
Compatibility adapter is scoped to Newton 1.6 / OVRTX 0.5.1 in this process.
"""
from runtime import ROOT
import numpy as np
import warp as wp
from pxr import UsdShade, UsdGeom, UsdLux, Sdf, Gf
from newton.viewer import ViewerRTX

GLASS_COLOR=(.99,.997,1.)
WATER_COLOR=(1.,.78,.42)

class GlassViewerRTX(ViewerRTX):
    def _add_studio_lights(self):
        # Neutral, soft illumination keeps the liquid readable through two
        # layers of glass without the stock rig's deep blue hard shadows.
        dome=UsdLux.DomeLight.Define(self.stage,'/root/_RTXDomeLight')
        dome.CreateColorAttr(Gf.Vec3f(.90,.94,1.))
        dome.CreateIntensityAttr(800.)
        key=UsdLux.DistantLight.Define(self.stage,'/root/_RTXKeyLight')
        key.CreateColorAttr(Gf.Vec3f(1.,.96,.90))
        key.CreateIntensityAttr(1400.)
        key.CreateAngleAttr(18.)
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(25.,-30.,-25.))

    def _add_camera_lights_and_render_product(self):
        super()._add_camera_lights_and_render_product()
        product=self.stage.GetPrimAtPath(self._render_product_path)
        # OVRTX 0.5's installed USD schema uses an EXTRA transmission budget.
        # A camera ray crosses both glass walls plus water: default 3 is too low.
        product.CreateAttribute('omni:rtx:rtpt:maxBounces',Sdf.ValueTypeNames.UInt).Set(8)
        product.CreateAttribute('omni:rtx:rtpt:extraSpecularAndTransmissiveBounces',Sdf.ValueTypeNames.UInt).Set(8)
        product.CreateAttribute('omni:rtx:dlss:frameGeneration',Sdf.ValueTypeNames.Bool).Set(False)

def configure_ovrtx():
    import ovrtx
    from newton.viewer import ViewerRTX
    if getattr(ovrtx.Renderer,'_tong_render_var_adapter',False):return
    original=ovrtx.Renderer.step
    def step(renderer,*args,**kwargs):
        result=original(renderer,*args,**kwargs)
        for product in result.values():
            for frame in product.frames:
                if 'LdrColor' not in frame.render_vars:
                    key=next((k for k in frame.render_vars if k.endswith('/LdrColor')),None)
                    if key:frame.render_vars['LdrColor']=frame.render_vars[key]
        return result
    ovrtx.Renderer.step=step
    ovrtx.Renderer._tong_render_var_adapter=True
    from ovrtx._src.dlpack import DLTensor
    if not hasattr(DLTensor,'from_dlpack'):
        ViewerRTX._make_point3f_dltensor=staticmethod(
            lambda array:np.ascontiguousarray(array,dtype=np.float32).reshape(-1,3))

def bind_glass(stage,name,mesh_path,color,ior,roughness,depth):
    path='/root/Looks/'+name
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/MDL')
    shader.SetSourceAsset(Sdf.AssetPath(str(ROOT/'assets/materials/OmniGlass.mdl')),'mdl')
    shader.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    shader.CreateInput('glass_color',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('glass_ior',Sdf.ValueTypeNames.Float).Set(ior)
    shader.CreateInput('frosting_roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput('depth',Sdf.ValueTypeNames.Float).Set(depth)
    shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
    for kind in ('surface','volume','displacement'):
        material.CreateOutput('mdl:'+kind,Sdf.ValueTypeNames.Token).ConnectToSource(shader.ConnectableAPI(),'out')
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(mesh_path)).Bind(material)

@wp.kernel
def transform_mesh(local:wp.array[wp.vec3],local_normals:wp.array[wp.vec3],
                   poses:wp.array[wp.transform],body:int,points:wp.array[wp.vec3],normals:wp.array[wp.vec3]):
    i=wp.tid()
    points[i]=wp.transform_point(poses[body],local[i])
    normals[i]=wp.transform_vector(poses[body],local_normals[i])

def vertex_normals(vertices,faces):
    result=np.zeros_like(vertices)
    areas=np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]])
    for k in range(3):np.add.at(result,faces[:,k],areas)
    result/=np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1.e-12)
    return result

def cup_render_mesh(vertices,faces):
    """Preserve source triangles; split normals at the rim and bottom edges.

    This sparse cup has only two height rings per wall. Averaging its bottom
    fan into the wall tilts wall normals by 28 degrees along the entire glass
    height. Refraction amplifies that error into opaque-looking stripes.
    """
    tri=vertices[faces]
    fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1.e-12)
    center=tri.mean(axis=1)
    groups=np.where(abs(fn[:,2])>.9,np.where(fn[:,2]>0,0,1),
        np.where((fn[:,:2]*center[:,:2]).sum(axis=1)>0,2,3))
    out_v=[];out_n=[];out_f=[];offset=0
    for group in range(4):
        selected=faces[groups==group]
        if not len(selected):continue
        ids,inverse=np.unique(selected,return_inverse=True)
        v=vertices[ids];n=np.zeros_like(v)
        if group<2:n[:,2]=1. if group==0 else -1.
        else:
            n[:,:2]=v[:,:2]/np.maximum(np.linalg.norm(v[:,:2],axis=1,keepdims=True),1.e-12)
            if group==3:n=-n
        out_v.append(v);out_n.append(n);out_f.append(inverse.reshape(-1,3)+offset);offset+=len(v)
    return np.vstack(out_v),np.vstack(out_f).astype('i4'),np.vstack(out_n)

class GlassObjects:
    def __init__(self,scene,viewer):
        self.meshes=[];self.bound=False
        viewer.show_visual=False;viewer.show_collision=False
        for body,name in enumerate(('bottle','cup')):
            geometry=scene.geometry[name];vertices=geometry['vertices'];faces=geometry['triangles']
            if name=='cup':vertices,faces,normals=cup_render_mesh(vertices,faces)
            else:normals=vertex_normals(vertices,faces)
            self.meshes.append((name,body,wp.array(vertices,dtype=wp.vec3),
                wp.array(normals,dtype=wp.vec3),wp.array(faces.flatten(),dtype=wp.int32),
                wp.empty(len(vertices),dtype=wp.vec3),wp.empty(len(vertices),dtype=wp.vec3)))

    def draw(self,scene,viewer):
        for name,body,local,local_normals,faces,points,normals in self.meshes:
            wp.launch(transform_mesh,len(local),inputs=[local,local_normals,scene.state.body_q,body,points,normals])
            viewer.log_mesh('/scene/'+name,points,faces,normals,color=GLASS_COLOR,
                            roughness=.025,metallic=0.,backface_culling=False,opacity=1.)

    def bind(self,viewer,has_water):
        if self.bound:return
        if not has_water:raise RuntimeError('Initial water surface is required for material binding')
        for name in ('bottle','cup'):
            bind_glass(viewer.stage,'clear_'+name,'/root/scene/'+name,GLASS_COLOR,1.50,.025,.01)
        bind_glass(viewer.stage,'amber_water','/root/scene/water',WATER_COLOR,1.333,.025,.02)
        light=UsdLux.RectLight.Define(viewer.stage,'/root/pour_softbox')
        light.CreateIntensityAttr(800.)
        light.CreateWidthAttr(.35);light.CreateHeightAttr(.55)
        transform=UsdGeom.Xformable(light)
        transform.AddTranslateOp().Set(Gf.Vec3d(-.15,-.25,.60))
        transform.AddRotateXYZOp().Set(Gf.Vec3f(20,0,-20))
        self.bound=True

def screenshot_pixels(viewer):
    # Newton 1.6 exposes save_screenshot publicly but no RTX get_frame.
    # This adapter shares its last-completed-frame path for video capture.
    return viewer._capture_screenshot_pixels()[...,:3]
