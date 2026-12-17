"""Continuous source-preserving Gaussian skin on the Newton cloth cage."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from inspect_scan import read_ply
from deformable_geometry import make_bag,frame_mask
ROOT=Path(__file__).resolve().parent

class GaussianSkin:
    def __init__(self,asset_path=None):
        self.asset_path=asset_path
        if asset_path:
            from pxr import Usd,UsdGeom
            stage=Usd.Stage.Open(str(asset_path));binding=stage.GetPrimAtPath('/Hamper/Simulation/SkinBinding')
            self.raw=np.array(binding.GetAttribute('skin:rawFloat32Records').Get(),np.float32).reshape(-1,17)
            self.original_count=int(binding.GetAttribute('skin:sourceCount').Get());self.bottom_count=int(binding.GetAttribute('skin:bottomCount').Get());self.feet_count=int(binding.GetAttribute('skin:feetCount').Get())
            self.origin=np.array(binding.GetAttribute('skin:sourceOrigin').Get());self.rotation=np.array(binding.GetAttribute('skin:localToSourceRotation').Get())
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/Hamper/Simulation/BagMesh'))
            self.v=np.array(mesh.GetPointsAttr().Get(),np.float32);self.f=np.array(mesh.GetFaceVertexIndicesAttr().Get(),np.int32).reshape(-1,3)
            self.pins=np.array(mesh.GetPrim().GetAttribute('hamper:pinnedVertices').Get(),np.int32);self.rim=np.array(mesh.GetPrim().GetAttribute('hamper:rimVertices').Get(),np.int32)
            self.alpha=np.array(binding.GetAttribute('skin:displayOpacities').Get(),np.float32)[:,None]
            self.rigid=np.array(binding.GetAttribute('skin:rigidMask').Get(),bool)
        else:
            _,_,raw=read_ply(ROOT/'hamper_original.ply');raw=np.array(raw)
            patch=np.load(ROOT/'bottom_completion_points.npy');feet=np.load(ROOT/'feet_completion_points.npy')
            self.raw=np.concatenate([raw,patch,feet]);self.original_count=len(raw);self.bottom_count=len(patch);self.feet_count=len(feet)
            s=json.loads((ROOT/'selection.json').read_text());self.origin=np.array(s['origin_source']);self.rotation=np.array(s['local_to_source_rotation'])
            self.v,self.f,self.pins,self.rim=make_bag()
            self.alpha=(1/(1+np.exp(-self.raw[:,9])))[:,None]
            mask=np.load(ROOT/'repair_display_mask.npy')|np.load(ROOT/'feet_display_mask.npy');self.alpha[:len(raw)][mask]=0
            self.rigid=frame_mask((self.raw[:,:3]-self.origin)@self.rotation)
            self.rigid[len(raw):len(raw)+len(patch)]=False;self.rigid[len(raw)+len(patch):]=True
        self.p=(self.raw[:,:3]-self.origin)@self.rotation
        rot=Rotation.from_quat(self.raw[:,[14,15,16,13]]).as_matrix()
        rs=self.rotation.T[None]@rot*np.exp(self.raw[:,10:13])[:,None,:]
        self.cov=rs@rs.transpose(0,2,1)
        # Extremely thin scanned splats can lose positive definiteness in the
        # viewer's float32 covariance packing. Condition display matrices only;
        # the archived source scale/rotation records remain bitwise untouched.
        self.cov=self.condition_covariance(self.cov)
        self.rgb=np.clip(.5+.28209479177387814*self.raw[:,6:9],0,1)
        distance,self.nodes=cKDTree(self.v).query(self.p,k=12)
        support=np.maximum(distance[:,-1:]*1.1,.025)
        weights=np.maximum(0,1-(distance/support)**2)**2;self.weights=weights/weights.sum(1,keepdims=True)
        self.neighbours=cKDTree(self.v).query(self.v,k=16)[1]
        self.edges=self.v[self.neighbours]-self.v[:,None,:]
        self.rest_cov=np.einsum('nki,nkj->nij',self.edges,self.edges)
        self.epsilon=1e-5;self.rest_inv=np.linalg.inv(self.rest_cov+self.epsilon*np.eye(3))
        self.relative=self.p[:,None,:]-self.v[self.nodes]

    @staticmethod
    def condition_covariance(cov):
        value,axes=np.linalg.eigh((cov+cov.transpose(0,2,1))*.5)
        floor=np.maximum(value[:,-1:]*1e-6,1e-12)
        return (axes*np.maximum(value,floor)[:,None,:])@axes.transpose(0,2,1)

    def deform(self,v):
        if np.array_equal(v,self.v):return self.p.astype(np.float32),self.cov.astype(np.float32)
        e=v[self.neighbours]-v[:,None,:]
        h=np.einsum('nki,nkj->nij',e,self.edges)
        u,_,vh=np.linalg.svd(h);r=u@vh
        bad=np.linalg.det(r)<0;u[bad,:,-1]*=-1;r=u@vh
        node_affine=(h+self.epsilon*r)@self.rest_inv
        transported=np.einsum('nkij,nkj->nki',r[self.nodes],self.relative)+v[self.nodes]
        points=np.einsum('nk,nki->ni',self.weights,transported)
        a=np.einsum('nk,nkij->nij',self.weights,node_affine[self.nodes])
        cov=a@self.cov@a.transpose(0,2,1)
        cov=self.condition_covariance(cov)
        points[self.rigid]=self.p[self.rigid];cov[self.rigid]=self.cov[self.rigid]
        return points.astype(np.float32),cov.astype(np.float32)

    def records_for_render(self,v):
        points,cov=self.deform(v)
        # The offline renderer uses source axes, so transform the deformed covariance back.
        source_cov=self.rotation[None]@cov@self.rotation.T[None]
        value,axes=np.linalg.eigh(source_cov);bad=np.linalg.det(axes)<0;axes[bad,:,-1]*=-1
        q=Rotation.from_matrix(axes).as_quat();d=self.raw.copy()
        d[:,:3]=points@self.rotation.T+self.origin;d[:,10:13]=.5*np.log(np.maximum(value,1e-12));d[:,13:17]=q[:,[3,0,1,2]]
        d[self.alpha[:,0]==0,9]=-80
        return d

if __name__=='__main__':
    skin=GaussianSkin()
    np.savez_compressed(ROOT/'gaussian_deformation_binding.npz',vertices=skin.v,faces=skin.f,nodes=skin.nodes.astype(np.int32),weights=skin.weights.astype(np.float32),rigid_mask=skin.rigid,pins=skin.pins)
    print({'original':skin.original_count,'repair':len(skin.p)-skin.original_count,'rigid_visual_points':int(skin.rigid.sum()),'hidden_source_points':int((skin.alpha[:skin.original_count]==0).sum())})
