"""Continuous, volume-preserving transport of the original gathered scan.

No collar surface is generated. After the separately recorded appearance cleanup,
upper-fold ellipsoids keep their volume under smooth frame transport. The inferred
physical cage carries the fold; no recovered source neckline is claimed.
"""
import numpy as np
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation,RotationSpline

class FoldBinding:
    def __init__(self,garment):
        self.garment=garment
        source=(garment.binding_v-garment.offset)@garment.rotation
        self.reference=source.reshape(-1,24,3).mean(1)
        self.z=self.reference[:,2]
        self.points=garment.raw[:,:3]-garment.origin
        self.sample_z=np.clip(self.points[:,2],self.z[0],self.z[-1])
        self.reference_at=CubicSpline(self.z,self.reference)(self.sample_z)
        self.relative=self.points-self.reference_at
        self.original_cov=garment.rotation.T@garment.cov0@garment.rotation
        self.cos=np.cos(np.arange(24)*2*np.pi/24)
        depth=self.z[-1]-self.points[:,2]
        t=np.clip((depth-.07)/.09,0,1)
        self.weight=1-t*t*(3-2*t)
        self.hook=None
        self.contact_provider=None
        self.contact_pose=np.array([0.,0.,0.,0.,0.,0.,1.])
        self.contact_enabled=True
        self.last_contact_max_displacement=0.
        self.relative_display=None
        if Path(__file__).with_name('straight_display.json').exists():
            from relative_scan_binding import RelativeScanBinding
            self.relative_display=RelativeScanBinding(garment,self)

    def deform(self,vertices,base_points,base_cov):
        grid=vertices.reshape(-1,24,3).astype(float)
        centers=grid.mean(1)
        centers=gaussian_filter1d(centers,.65,axis=0,mode='nearest')
        curve=CubicSpline(self.z,centers,bc_type='natural')
        tangent=curve(self.z,1);tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
        x=np.einsum('k,jki->ji',self.cos,grid-centers[:,None])
        x-=np.sum(x*tangent,axis=1,keepdims=True)*tangent
        x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        y=np.cross(tangent,x)
        rotations=Rotation.from_matrix(np.stack([x,y,tangent],axis=2))
        frames=RotationSpline(self.z,rotations)(self.sample_z).as_matrix()
        points=curve(self.sample_z)+np.einsum('nij,nj->ni',frames,self.relative)
        cov=frames@self.original_cov@frames.transpose(0,2,1)
        # Share rigid frames only around the gathered upper fold; the lower
        # garment keeps the original continuum fit and can flatten on the floor.
        w=self.weight
        points=points*w[:,None]+base_points*(1-w[:,None])
        cov=cov*w[:,None,None]+base_cov*(1-w[:,None,None])
        if self.relative_display is not None:
            points,cov=self.relative_display.deform(vertices,points,cov)
        # Gaussian kernels have volume beyond the low-resolution contact cage.
        # Locally drape that volume around the same moving support, leaving the
        # covariance and texture intact. This is a render binding correction;
        # the Newton mesh, not these centers, supplies the physical reaction.
        self.last_contact_max_displacement=0.
        if self.hook is not None:
            pose,enabled=self.contact_provider() if self.contact_provider else (self.contact_pose,self.contact_enabled)
            if enabled:
                rack_rotation=Rotation.from_quat(pose[3:])
                start,end=rack_rotation.apply([self.hook['start'],self.hook['end']])+pose[:3]
                axis=end-start;length=np.linalg.norm(axis);axis/=length
                along=np.clip((points-start)@axis,0,length)
                relative=points-(start+along[:,None]*axis)
                distance=np.linalg.norm(relative,axis=1)
                normal=relative/np.maximum(distance[:,None],1e-12)
                sigma=np.sqrt(np.maximum(np.einsum('ni,nij,nj->n',normal,cov,normal),1e-12))
                clearance=self.hook['radius_m']+.0015+np.minimum(.75*sigma,.004)
                gap=clearance-distance
                smooth_positive=.5*(gap+np.sqrt(gap*gap+.0003**2))
                locality=np.clip((.03-distance)/.01,0,1)
                displacement=smooth_positive*locality*self.weight
                points+=normal*displacement[:,None]
                self.last_contact_max_displacement=float(displacement.max())
        return points.astype(np.float32),cov.astype(np.float32)
