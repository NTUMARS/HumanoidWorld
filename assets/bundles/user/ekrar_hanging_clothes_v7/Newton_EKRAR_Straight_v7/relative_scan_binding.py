"""Pose-relative Gaussian appearance; Newton geometry and forces stay unchanged."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

class RelativeScanBinding:
    def __init__(self,g,owner):
        self.g=g;self.owner=owner;folder=Path(__file__).resolve().parent
        cfg=json.loads((folder/'straight_display.json').read_text())[g.name]
        reference=np.load(folder/'straight_display_reference.npz')[g.name]
        self.reference=reference@g.rotation.T+g.offset
        appearance_r=g.rotation@np.array(cfg['appearance_rotation_local'])
        appearance_t=g.offset+g.rotation@np.array(cfg['appearance_translation_local_m'])
        self.target=(g.raw[:,:3]-g.origin)@appearance_r.T+appearance_t
        self.target_cov=appearance_r@owner.original_cov@appearance_r.T
        self.vw=g.section_vertex_weights;self.gw=g.section_gaussian_weights
        self.centers=self.vw@self.reference
        self.rel=self.reference[None]-self.centers[:,None]
        c=np.einsum('sn,sni,snj->sij',self.vw,self.rel,self.rel)
        self.inverse=np.linalg.inv(c+np.eye(3)*g.section_regularizer)
        local=(g.binding_v-g.offset)@g.rotation
        self.ids=np.flatnonzero(local[:,2]>local[:,2].max()-.08)
        depth=(g.raw[:,2].max()-g.raw[:,2])
        t=np.clip((depth-.08)/.10,0,1);self.crown=1-t*t*(3-2*t)

    def deform(self,vertices,base_points,base_cov):
        centers=self.vw@vertices;rel=vertices[None]-centers[:,None]
        h=np.einsum('sn,sni,snj->sij',self.vw,self.rel,rel)
        u,_,vh=np.linalg.svd(h);r=vh.transpose(0,2,1)@u.transpose(0,2,1)
        bad=np.linalg.det(r)<0;vh[bad,-1]*=-1;r=vh.transpose(0,2,1)@u.transpose(0,2,1)
        a=(h.transpose(0,2,1)+self.g.section_regularizer*r)@self.inverse
        u,s,vh=np.linalg.svd(a);a=(u*np.clip(s,.3,1.65)[:,None,:])@vh
        relative=self.target[:,None]-self.centers[None]
        transported=np.einsum('sij,nsj->nsi',a,relative)+centers[None]
        p=np.einsum('ns,nsi->ni',self.gw,transported)
        blend=np.einsum('ns,sij->nij',self.gw,a)
        cov=blend@self.target_cov@blend.transpose(0,2,1)
        ref=self.reference[self.ids];current=vertices[self.ids].astype(float)
        rc=ref.mean(0);cc=current.mean(0)
        u,_,vh=np.linalg.svd((ref-rc).T@(current-cc));rotation=vh.T@u.T
        if np.linalg.det(rotation)<0:vh[-1]*=-1;rotation=vh.T@u.T
        rigid=(self.target-rc)@rotation.T+cc
        rigid_cov=rotation@self.target_cov@rotation.T
        w=self.crown;p=p*(1-w[:,None])+rigid*w[:,None]
        cov=cov*(1-w[:,None,None])+rigid_cov*w[:,None,None]
        proximity=1.
        o=self.owner
        if o.hook is not None:
            pose,_=o.contact_provider() if o.contact_provider else (o.contact_pose,o.contact_enabled)
            rr=Rotation.from_quat(pose[3:]);start,end=rr.apply([o.hook['start'],o.hook['end']])+pose[:3]
            axis=end-start;length=np.linalg.norm(axis);axis/=length
            center=vertices[-24:].mean(0);nearest=start+np.clip((center-start)@axis,0,length)*axis
            t=np.clip((np.linalg.norm(center-nearest)-.04)/.14,0,1);proximity=1-t*t*(3-2*t)
        return p*proximity+base_points*(1-proximity),cov*proximity+base_cov*(1-proximity)
