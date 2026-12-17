from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parent

def make_bag():
    fit=json.loads((ROOT/'collision_fit.json').read_text())
    ts=np.array(fit['angles']);rs=np.array(fit['radii']);zs=np.array(fit['z_levels'])
    n=64;z=np.unique(np.r_[np.linspace(.042,.543,27),.555,.569,.583]);theta=np.arange(n)*2*np.pi/n-np.pi
    radial=np.stack([np.interp(theta,ts,r,period=2*np.pi) for r in rs])
    radial=gaussian_filter1d(radial,.65,axis=1,mode='wrap')
    rr=np.stack([np.interp(z,zs,radial[:,i]) for i in range(n)],axis=1)
    rings=np.stack([rr*np.cos(theta),rr*np.sin(theta),np.broadcast_to(z[:,None],rr.shape)],axis=-1)
    v=list(rings.reshape(-1,3));f=[]
    for j in range(len(z)-1):
        for i in range(n):
            k=(i+1)%n;a=j*n+i;b=j*n+k;c=(j+1)*n+k;d=(j+1)*n+i
            f.extend([[a,b,c],[a,c,d]])
    outer=np.arange(n)
    for scale in np.arange(5,0,-1)/6:
        inner=np.arange(len(v),len(v)+n)
        ring=rings[0].copy();ring[:,:2]*=scale;v.extend(ring)
        for i in range(n):
            k=(i+1)%n;f.extend([[outer[i],inner[i],outer[k]],[outer[k],inner[i],inner[k]]])
        outer=inner
    center=len(v);v.append([0,0,.042])
    for i in range(n):f.append([outer[i],center,outer[(i+1)%n]])
    v=np.array(v,np.float32);f=np.array(f,np.int32)
    pins=[]
    for j,targets in [(0,[(sx*.219,sy*.100) for sx in [-1,1] for sy in [-1,1]]),
                       (len(z)-1,[(sx*.206,sy*.062) for sx in [-1,1] for sy in [-1,1]])]:
        for t in targets:
            idx=int(np.argmin(np.linalg.norm(rings[j,:,:2]-t,axis=1)))
            pins.extend([j*n+(idx+k)%n for k in [-1,0,1]])
    pins=np.unique(pins).astype(np.int32)
    return v,f,pins,np.arange((len(z)-1)*n,len(z)*n,dtype=np.int32)

def frame_polylines():
    out=[]
    for sx in [-1,1]:
        nodes=[]
        nodes.extend([[sx*(.228-.016*z/.552),-.103,z] for z in np.linspace(.006,.552,9)])
        nodes.extend([[sx*.212,-.062+.041*np.cos(t),.552+.041*np.sin(t)] for t in np.linspace(np.pi,np.pi/2,7)[1:]])
        nodes.append([sx*.212,.062,.593])
        nodes.extend([[sx*.212,.062+.041*np.cos(t),.552+.041*np.sin(t)] for t in np.linspace(np.pi/2,0,7)[1:]])
        nodes.extend([[sx*(.228-.016*z/.552),.103,z] for z in np.linspace(.552,.006,9)[1:]])
        out.append(np.array(nodes,np.float32))
    return out

def frame_mask(points):
    best=np.full(len(points),np.inf)
    for line in frame_polylines():
        for a,b in zip(line[:-1],line[1:]):
            t=np.clip((points-a)@(b-a)/np.dot(b-a,b-a),0,1)
            best=np.minimum(best,np.linalg.norm(points-(a+t[:,None]*(b-a)),axis=1))
    return best<.011

if __name__=='__main__':
    import trimesh
    v,f,pins,rim=make_bag();m=trimesh.Trimesh(vertices=v,faces=f,process=False)
    np.savez_compressed(ROOT/'deformable_cage.npz',vertices=v,faces=f,pins=pins,rim=rim)
    m.export(ROOT/'deformable_cage.ply')
    print({'vertices':len(v),'triangles':len(f),'pin_count':len(pins),'area_m2':m.area,'degenerate_faces':int((m.area_faces<1e-9).sum())})
