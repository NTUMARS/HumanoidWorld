"""Offline scene QA directly from asset data; no browser or UI access.

Native anisotropic Gaussians plus a software z-buffer of the original EKRAR
triangles. Rack uses its base-color texture and simple diffuse preview lighting.
"""
import json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from ekrar_scene import EkrarScene,ROOT,NAMES,ASSET
from rasterize import render

def rack_image(scene,body,eye,target,size,fov,show_rack=True):
    width,height=size;eye=np.asarray(eye);target=np.asarray(target)
    forward=target-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    camera=np.stack([right,-up,forward]);focal=height/(2*np.tan(np.radians(fov)/2))
    colors=np.ones((height,width,3),np.float32);depth=np.full((height,width),np.inf)
    py,px=np.mgrid[:height,:width]
    directions=forward+(px[...,None]-width/2)/focal*right-(py[...,None]-height/2)/focal*up
    t=-eye[2]/np.minimum(directions[:,:,2],-1e-9);ground=(directions[:,:,2]<0)&(t>0)
    ground_points=eye+directions*t[:,:,None]
    grid=np.minimum(np.mod(ground_points[:,:,:2],.1),.1-np.mod(ground_points[:,:,:2],.1)).min(2)<.0006
    colors[ground]=.985;colors[ground&grid]=.91;depth[ground]=t[ground]
    if not show_rack:return colors,depth
    rot=Rotation.from_quat(body[3:]);world=rot.apply(scene.vertices)+body[:3]
    p=(world-eye)@camera.T;xy=p[:,:2]/p[:,2,None]*focal+[width/2,height/2]
    texture=np.asarray(Image.open(ASSET.parent/'textures/EKRAR_official_basecolor.png').convert('RGB'))/255.
    light=np.array([-.4,-.6,1.2]);light/=np.linalg.norm(light)
    for ids in scene.faces:
        if np.any(p[ids,2]<.02):continue
        uv=xy[ids];x0,y0=np.maximum(np.floor(uv.min(0)).astype(int),[0,0]);x1,y1=np.minimum(np.ceil(uv.max(0)).astype(int)+1,[width,height])
        if x1<=x0 or y1<=y0:continue
        yy,xx=np.mgrid[y0:y1,x0:x1];a,b,c=uv
        denom=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denom)<1e-10:continue
        wa=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/denom
        wb=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/denom
        weights=np.stack([wa,wb,1-wa-wb],axis=2)
        reciprocal=weights/p[ids,2];z=1/reciprocal.sum(2)
        mask=(weights.min(2)>=-1e-7)&(z<depth[y0:y1,x0:x1])
        if not mask.any():continue
        texuv=(reciprocal@scene.uv[ids])*z[:,:,None]
        tx=np.clip((texuv[:,:,0]*(texture.shape[1]-1)).astype(int),0,texture.shape[1]-1)
        ty=np.clip(((1-texuv[:,:,1])*(texture.shape[0]-1)).astype(int),0,texture.shape[0]-1)
        tri=world[ids];normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=max(np.linalg.norm(normal),1e-12)
        shade=.72+.28*abs(np.dot(normal,light))
        colors[y0:y1,x0:x1][mask]=texture[ty,tx][mask]*shade
        depth[y0:y1,x0:x1][mask]=z[mask]
    return colors,depth

def data_for(scene,pose,supported):
    garments=scene.make_garments();rows=[]
    for i,g in enumerate(garments):
        g.fold_binding.contact_pose=pose['body_q'][0];g.fold_binding.contact_enabled=supported
        p,cov=g.deform(pose['positions'][i*len(g.v):(i+1)*len(g.v)])
        eigen,axes=np.linalg.eigh(cov);axes[np.linalg.det(axes)<0,:,0]*=-1
        row=g.raw.copy();row[:,:3]=p;row[:,6:9]=(g.rgb-.5)/.28209479177387814
        row[:,10:13]=.5*np.log(np.maximum(eigen,1e-14))
        quat=Rotation.from_matrix(axes).as_quat();row[:,13]=quat[:,3];row[:,14:17]=quat[:,:3]
        alpha=np.clip(g.alpha[:,0],1e-8,1-1e-7);row[:,9]=np.log(alpha/(1-alpha));rows.append(row)
    return garments,np.vstack(rows)

def main():
    scene=EkrarScene();pose=np.load(ROOT/'ekrar_validation/settled_start.npz');gs,data=data_for(scene,pose,True)
    shots=[('fold_overview.png',np.array([1.15,-2.9,1.5]),np.array([0.,0.,.88]),(1400,1100),34.4)]
    for i,g in enumerate(gs):
        q=pose['positions'][i*len(g.v):(i+1)*len(g.v)];center=q[-72:].mean(0)
        # Front-side view checks the cleaned silhouette, reverse side checks continuity.
        for suffix,offset in [('',[.10,-.30,.13]),('_rear',[-.17,.23,.08])]:
            shots.append((('fold_black' if i==0 else 'fold_green')+suffix+'.png',center+g.rotation@offset,center+[0,0,-.035],(1000,1000),37.2))
    for name,eye,target,size,fov in shots:
        base,depth=rack_image(scene,pose['body_q'][0],eye,target,size,fov)
        selected=data
        if name.startswith('fold_black'):selected=data[:len(gs[0].raw)]
        elif name.startswith('fold_green'):selected=data[len(gs[0].raw):]
        render(selected,ROOT/'qa'/name,eye,target,size=size,fov=fov,base_image=base,occlusion_depth=depth)
    drop_path=ROOT/'qa/fold_drop_5s.npz'
    if drop_path.exists():
        drop=np.load(drop_path);scene=EkrarScene();gs,data=data_for(scene,drop,False)
        q=drop['positions'];center=(q.min(0)+q.max(0))/2
        radius=max(np.linalg.norm(np.ptp(q,axis=0))/2,.5)
        direction=np.array([.55,-1.,1.2]);direction/=np.linalg.norm(direction)
        eye=center+direction*radius*3.4;size=(1400,1100);fov=40.
        base,depth=rack_image(scene,drop['body_q'][0],eye,center,size,fov,False)
        render(data,ROOT/'qa/fold_floor.png',eye,center,size=size,fov=fov,base_image=base,occlusion_depth=depth)
    (ROOT/'qa/offline_render_provenance.json').write_text(json.dumps(dict(method=__doc__,source='EKRAR original mesh/basecolor + g.deform(saved Newton state)',closeups='Isolate the named garment to avoid foreground occlusion by the other garment. Overview and floor view include both.',files=[s[0] for s in shots]),indent=2))

if __name__=='__main__':main()
