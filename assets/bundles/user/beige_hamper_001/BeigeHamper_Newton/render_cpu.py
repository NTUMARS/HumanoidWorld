"""Perspective anisotropic Gaussian rasterizer for offline scan QA (SH degree 0)."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from inspect_scan import read_ply, QA

def render(data, path, eye, target, size=(1100,1100), fov=45, background=(.12,.14,.17)):
    eye=np.asarray(eye);target=np.asarray(target)
    forward=target-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    cam=np.stack([right,-up,forward])
    p=(data[:,:3]-eye)@cam.T
    w,h=size;f=h/(2*np.tan(np.radians(fov)/2))
    valid=p[:,2]>.02;d=data[valid];p=p[valid]
    xy=p[:,:2]/p[:,2,None]*f+[w/2,h/2]
    rotations=Rotation.from_quat(d[:,[14,15,16,13]]).as_matrix()
    rs=cam[None]@rotations*np.exp(d[:,10:13])[:,None,:]
    cov=rs@rs.transpose(0,2,1)
    jac=np.zeros((len(d),2,3));jac[:,0,0]=f/p[:,2];jac[:,1,1]=f/p[:,2]
    jac[:,:2,2]=-p[:,:2]*f/p[:,2,None]**2
    cov2=jac@cov@jac.transpose(0,2,1)+np.eye(2)*.3
    conic=np.linalg.inv(cov2)
    radii=np.ceil(3*np.sqrt(np.diagonal(cov2,axis1=1,axis2=2))).astype(int)
    colors=np.clip(.5+.28209479177387814*d[:,6:9],0,1)
    opacity=1/(1+np.exp(-d[:,9]))
    im=np.empty((h,w,3),np.float32);im[:]=background
    for i in np.argsort(p[:,2])[::-1]:
        cx,cy=xy[i];rx,ry=radii[i]
        x0=max(0,int(cx-rx));x1=min(w,int(cx+rx+1))
        y0=max(0,int(cy-ry));y1=min(h,int(cy+ry+1))
        if x1<=x0 or y1<=y0:continue
        dx=np.arange(x0,x1)[None,:]-cx;dy=np.arange(y0,y1)[:,None]-cy
        a,b,c=conic[i,0,0],conic[i,0,1],conic[i,1,1]
        alpha=np.minimum(.999,opacity[i]*np.exp(-.5*(a*dx*dx+2*b*dx*dy+c*dy*dy)))[:,:,None]
        im[y0:y1,x0:x1]=im[y0:y1,x0:x1]*(1-alpha)+colors[i]*alpha
    Image.fromarray(np.uint8(np.clip(im,0,1)*255)).save(path)
    print('rendered',str(path),len(d),flush=True)

if __name__=='__main__':
    _,_,d=read_ply()
    mask=(d[:,0]>-.45)&(d[:,0]<.26)&(d[:,1]>-1.05)&(d[:,1]<-.38)&(d[:,2]>-.915)&(d[:,2]<-.25)
    d=d[mask]
    render(d,QA/'basket_initial.png',(.75,-1.65,.05),(-.065,-.7,-.63))
    render(d,QA/'basket_reverse_initial.png',(-.85,.15,-.05),(-.065,-.7,-.63))
