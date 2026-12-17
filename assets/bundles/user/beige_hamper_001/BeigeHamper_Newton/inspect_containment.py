from runtime_setup import configure
configure()
from pathlib import Path
import numpy as np,json
import newton,warp as wp
from gaussian_skin import GaussianSkin
from cloth_backing import backing_vertices
ROOT=Path(__file__).resolve().parent
s=GaussianSkin(ROOT/'BeigeHamper_Deformable.usd');q=np.load(ROOT/'deformable_filled_state.npz')['vertices'];v=q[:len(s.v)]

def hit_radius(vertices,p):
    t=vertices[s.f];e1=t[:,1]-t[:,0];e2=t[:,2]-t[:,0]
    d=np.r_[p[:2]/np.linalg.norm(p[:2]),0.];o=np.array([0.,0.,p[2]])
    h=np.cross(d,e2);det=(e1*h).sum(1);valid=np.abs(det)>1e-10
    inv=np.zeros_like(det);inv[valid]=1/det[valid]
    offset=o-t[:,0];u=(offset*h).sum(1)*inv;r=np.cross(offset,e1)
    w=(d*r).sum(1)*inv;distance=(e2*r).sum(1)*inv
    ok=valid&(u>=-1e-6)&(w>=-1e-6)&(u+w<=1.000001)&(distance>0)
    return distance[ok].min() if ok.any() else np.nan

report={}
template=newton.ModelBuilder()
template.add_soft_grid(pos=wp.vec3(-1,-1,-1),rot=wp.quat_identity(),vel=wp.vec3(),dim_x=5,dim_y=4,dim_z=2,
    cell_x=.4,cell_y=.5,cell_z=1.,density=1.,k_mu=1.,k_lambda=1.,k_damp=0.)
faces=np.array(template.tri_indices,np.int32);count=template.particle_count
samples=[]
for begin in range(len(v),len(q),count):
    triangles=q[begin:begin+count][faces]
    samples.extend([triangles.mean(1),((triangles+triangles[:,[1,2,0]])/2).reshape(-1,3)])
surface=np.concatenate(samples)
for name,mesh in [('physical_cage',v),('opaque_backing',backing_vertices(v,s.f))]:
    clearance=np.array([hit_radius(mesh,p)-np.linalg.norm(p[:2]) for p in q[len(v):]])
    surface_clearance=np.array([hit_radius(mesh,p)-np.linalg.norm(p[:2]) for p in surface])
    report[name]={'outside_vertex_count':int((clearance<0).sum()),'min_clearance_m':float(np.nanmin(clearance)),
                  'p05_clearance_m':float(np.nanquantile(clearance,.05)),
                  'surface_samples':len(surface),'outside_surface_samples':int((surface_clearance<0).sum()),
                  'min_surface_clearance_m':float(np.nanmin(surface_clearance))}
(ROOT/'containment_diagnostic.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
