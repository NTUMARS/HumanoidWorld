"""Separate opaque interior coverage for scanned fabric; no source-point edits.

Gaussian capture alpha represents view coverage, not cloth transmission. An inset,
source-colored lining prevents the environment and diagnostic objects shining
through incomplete splat coverage. It is an inferred appearance aid, not a scan.
"""
import numpy as np
from scipy.spatial import cKDTree

class ClothLining:
    def __init__(self,skin):
        if skin.asset_path:
            from pxr import Usd
            stage=Usd.Stage.Open(str(skin.asset_path));prim=stage.GetPrimAtPath('/Hamper/ClothOpacityLining')
            if prim:
                self.faces=np.array(prim.GetAttribute('lining:cageVertexIndices').Get(),np.int32).reshape(-1,3)
                self.weights=np.array(prim.GetAttribute('lining:barycentricWeights').Get(),np.float32).reshape(-1,3)
                self.rgb=np.array(prim.GetAttribute('lining:sourceColors').Get(),np.float32)
                self.alpha=np.full((len(self.faces),1),.995,np.float32)
                return
        tri=skin.v[skin.f];ids=[];weights=[]
        for i,t in enumerate(tri):
            divisions=max(1,int(np.ceil(np.linalg.norm(t[[1,2,0]]-t,axis=1).max()/.006)))
            for a in range(divisions):
                for b in range(divisions-a):
                    u=(a+1/3)/divisions;v=(b+1/3)/divisions
                    if u+v<1:ids.append(i);weights.append([1-u-v,u,v])
        self.faces=skin.f[np.array(ids)];self.weights=np.array(weights,np.float32)
        p,_=self.deform(skin.v)
        donor=(~skin.rigid)&(skin.alpha[:,0]>.3)
        indices=np.flatnonzero(donor);distance,near=cKDTree(skin.p[donor]).query(p,k=8)
        w=1/(distance**2+.003**2);w/=w.sum(1,keepdims=True)
        self.rgb=(skin.rgb[indices[near]]*w[:,:,None]).sum(1).astype(np.float32)
        self.alpha=np.full((len(p),1),.995,np.float32)

    def deform(self,v):
        tri=v[self.faces];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-10)
        p=(tri*self.weights[:,:,None]).sum(1)-.006*normal
        # Isotropic in-plane coverage, with a thin fabric-normal thickness.
        nn=normal[:,:,None]*normal[:,None,:]
        cov=.0035**2*(np.eye(3)[None]-nn)+.0007**2*nn
        return p.astype(np.float32),cov.astype(np.float32)
