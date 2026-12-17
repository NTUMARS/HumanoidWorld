"""Continuous local surface attachment for an open, cloth-only neckline.

All source records and opacities are retained. Only the posed upper fabric is
fitted to the thin shell so large Gaussian ellipsoids cannot cap its opening.
"""
import numpy as np

def smoothstep(x):
    x=np.clip(x,0.,1.);return x*x*(3.-2.*x)

def axis_winding(ring,hook):
    axis=np.asarray(hook['axis']);start=np.asarray(hook['start'])
    x=np.cross(axis,[0,0,1.]);x/=np.linalg.norm(x);y=np.cross(axis,x)
    a=np.arctan2((ring-start)@y,(ring-start)@x)
    return float(np.angle(np.exp(1j*(np.roll(a,-1)-a))).sum()/(2*np.pi))

def collar_backing(garment):
    """Reuse the physical collar surface beneath sparse, unchanged scan records.

    This is explicitly inferred visual coverage, not additional scanned detail.
    It neither closes the rim nor adds material to the physical model.
    """
    local=(garment.binding_v-garment.offset)@garment.rotation
    depth=local[:,2].max()-local[:,2]
    fd=depth[garment.f].mean(1)
    layers=[(garment.f[(fd>=lo)&(fd<hi)],opacity) for lo,hi,opacity in
            [(0,.035,1.),(.035,.055,.65),(.055,.08,.25)]]
    selected=(garment.collar_binding.weight>.5)&(garment.alpha[:,0]>.5)
    color=np.quantile(garment.rgb[selected],.35,axis=0)
    return layers,np.clip(color,0,1)

class CollarBinding:
    def __init__(self,local_vertices,local_points,rotation,offset):
        nt=24;grid=local_vertices.reshape(-1,nt,3);zs=grid[:,:,2].mean(1)
        centers=grid.mean(1)
        j=np.clip(np.searchsorted(zs,local_points[:,2])-1,0,len(zs)-2)
        u=np.clip((local_points[:,2]-zs[j])/(zs[j+1]-zs[j]),0,1)
        c=centers[j]*(1-u[:,None])+centers[j+1]*u[:,None]
        theta=np.mod(np.arctan2(local_points[:,1]-c[:,1],local_points[:,0]-c[:,0]),2*np.pi)/(2*np.pi)*nt
        k=theta.astype(int)%nt;t=theta-np.floor(theta)
        self.ids=np.stack([j*nt+k,j*nt+(k+1)%nt,(j+1)*nt+k,(j+1)*nt+(k+1)%nt],axis=1)
        self.weights=np.stack([(1-u)*(1-t),(1-u)*t,u*(1-t),u*t],axis=1)
        self.u=u;self.t=t
        rest=local_vertices@rotation.T+offset
        s,basis=self.evaluate(rest)
        p=local_points@rotation.T+offset
        self.offset=np.clip(np.einsum('ni,ni->n',p-s,basis[:,:,2]),-.0007,.0007)
        self.inv_basis=np.linalg.inv(basis)
        depth=zs[-1]-local_points[:,2]
        self.weight=smoothstep((.11-depth)/.065)
        # Resolve the rim tightly, while keeping fuller splats on the fabric
        # below it so the collar does not acquire a perforated appearance.
        self.footprint=.002+.002*smoothstep((depth-.012)/.033)

    def evaluate(self,vertices):
        q=vertices[self.ids]
        p=np.einsum('nk,nki->ni',self.weights,q)
        theta=(q[:,1]-q[:,0])*(1-self.u[:,None])+(q[:,3]-q[:,2])*self.u[:,None]
        height=(q[:,2]-q[:,0])*(1-self.t[:,None])+(q[:,3]-q[:,1])*self.t[:,None]
        normal=np.cross(theta,height);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        return p,np.stack([theta,height,normal],axis=2)

    def deform(self,vertices,cov0,centers,covariances):
        p,basis=self.evaluate(vertices);n=basis[:,:,2]
        p+=n*self.offset[:,None]
        a=basis@self.inv_basis
        u,s,vh=np.linalg.svd(a);a=(u*np.clip(s,.35,1.7)[:,None,:])@vh
        cov=a@cov0@a.transpose(0,2,1)
        # The original clamp region contains 5--23 mm Gaussian standard
        # deviations, which visually bridge a 20--40 mm opening. Keep every
        # record and its opacity, but adapt the posed collar footprint to the
        # resolved thin surface rather than drawing splats across empty space.
        values,vectors=np.linalg.eigh(cov)
        cov=(vectors*np.minimum(values,self.footprint[:,None]**2)[:,None,:])@vectors.transpose(0,2,1)
        # A thin fabric surface has a small normal footprint, while tangential
        # directions retain the scanned detail. This is posed geometry, not source editing.
        sigma=np.sqrt(np.maximum(np.einsum('ni,nij,nj->n',n,cov,n),1e-12))
        scale=np.minimum(1.,.0008/sigma)
        flatten=np.eye(3)[None]-(1-scale)[:,None,None]*n[:,:,None]*n[:,None,:]
        cov=flatten@cov@flatten.transpose(0,2,1)
        w=self.weight
        return (centers*(1-w[:,None])+p*w[:,None],
                covariances*(1-w[:,None,None])+cov*w[:,None,None])

def threaded_pose(garment):
    """Bend the existing top over an inclined hook with the opening facing its root.

    The sleeve centerline extends away and downward from the collar. The branch
    tip enters the opening and ends inside the cavity, without crossing a side wall.
    """
    local=(garment.v-garment.offset)@garment.rotation
    grid=local.reshape(-1,24,3);centers=grid.mean(1);depth=centers[-1,2]-centers[:,2]
    a0=np.radians(-110.6);a1=np.radians(-20.)
    angle=a0+(a1-a0)*smoothstep((depth-.035)/.10)
    # Integrate arclength, preserving the length of the scanned centerline.
    order=np.argsort(depth);d=depth[order];aa=angle[order]
    y=np.zeros(len(d));z=np.zeros(len(d))
    for k in range(1,len(d)):
        am=(aa[k-1]+aa[k])/2;dd=d[k]-d[k-1]
        y[k]=y[k-1]+np.sin(am)*dd;z[k]=z[k-1]-np.cos(am)*dd
    centerline=np.zeros_like(centers);centerline[order,1]=y;centerline[order,2]=z
    centerline+=centers[-1]
    delta=grid-centers[:,None]
    yy=delta[:,:,1].copy();zz=delta[:,:,2].copy()
    delta[:,:,1]=np.cos(angle[:,None])*yy-np.sin(angle[:,None])*zz
    delta[:,:,2]=np.sin(angle[:,None])*yy+np.cos(angle[:,None])*zz
    # Keep the small lateral scan centerline variations below the collar.
    centerline[:,0]+=centers[:,0]-centers[-1,0]
    posed=(centerline[:,None]+delta).reshape(-1,3)
    return (posed@garment.rotation.T+garment.offset).astype(np.float32)
