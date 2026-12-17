"""Check inferred contact-cage clearance and the visible native fold near the hook.

The cage wrap does not establish an actual neckline opening in the source scan.
"""
import sys,json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from ekrar_scene import EkrarScene,ROOT,NAMES
from collar_binding import threaded_pose

def check(filename=None):
    scene=EkrarScene();gs=scene.make_garments();mesh=trimesh.Trimesh(scene.vertices,scene.faces,process=True)
    if filename:
        data=np.load(filename);body=data['body_q'][0];rotation=Rotation.from_quat(body[3:])
        q=rotation.inv().apply(data['positions']-body[:3])
    else:q=np.vstack([g.v if g.cfg.get('neckline_rest_formed') else threaded_pose(g) for g in gs]);rotation=Rotation.identity();body=np.array([0,0,0,0,0,0,1])
    rows={};cursor=0
    for name,g,hook in zip(NAMES,gs,scene.hooks):
        v=q[cursor:cursor+len(g.v)];cursor+=len(g.v)
        ring=v[g.neckline];axis=np.array(hook['axis']);start=np.array(hook['start']);end=np.array(hook['end'])
        ex=np.cross(axis,[0,0,1.]);ex/=np.linalg.norm(ex);ey=np.cross(axis,ex)
        projected=np.column_stack([(ring-start)@ex,(ring-start)@ey])
        ang=np.arctan2(projected[:,1],projected[:,0]);delta=np.angle(np.exp(1j*(np.roll(ang,-1)-ang)))
        winding=float(delta.sum()/(2*np.pi))
        normal=np.linalg.svd(ring-ring.mean(0))[2][-1]
        plane_t=float(np.dot(ring.mean(0)-start,normal)/np.dot(axis,normal))
        ab=np.roll(projected,-1,axis=0)-projected
        tt=np.clip(-np.sum(projected*ab,axis=1)/np.sum(ab*ab,axis=1),0,1)
        clearance=np.linalg.norm(projected+tt[:,None]*ab,axis=1).min()-hook['radius_m']
        # A winding test alone can miss a rod tip piercing the far wall. Trace
        # the shaft axis plus 64 near-surface generators through the actual
        # cloth triangles and reject intersections within the finite shaft.
        angles=np.arange(64)*2*np.pi/64
        rays=np.vstack([start,start+hook['radius_m']*.99*(np.cos(angles)[:,None]*ex+np.sin(angles)[:,None]*ey)])
        cloth_mesh=trimesh.Trimesh(v,g.f,process=False)
        hits,ray_ids,_=cloth_mesh.ray.intersects_location(rays,np.tile(axis,(len(rays),1)),multiple_hits=True)
        hit_t=np.sum((hits-rays[ray_ids])*axis,axis=1)
        inside_shaft=(hit_t>0)&(hit_t<np.linalg.norm(end-start))
        tri=v[g.f];pts=np.vstack([v,tri.mean(1),(tri[:,0]+tri[:,1])/2,(tri[:,0]+tri[:,2])/2,(tri[:,1]+tri[:,2])/2])
        near,dist,ids=trimesh.proximity.closest_point(mesh,pts);signed=np.sum((pts-near)*mesh.face_normals[ids],axis=1);close=dist<.015
        if g.fold_binding is not None:g.fold_binding.contact_pose=body
        world=rotation.apply(v)+body[:3];p,cov=g.deform(world)
        p=rotation.inv().apply(p-body[:3]);rr=rotation.as_matrix();cov=rr.T@cov@rr
        t=np.clip((p-start)@axis,0,np.linalg.norm(end-start));closest=start+t[:,None]*axis
        distance=np.linalg.norm(p-closest,axis=1)
        selected=((g.raw[:,2].max()-g.raw[:,2])<.10)&(g.alpha[:,0]>.02)
        inside=selected&(distance<hook['radius_m']-.001)
        rows[name]=dict(proxy_wrap_winding=winding,proxy_clearance_m=float(clearance),axis_plane_intersection_fraction=plane_t/np.linalg.norm(end-start),
                       physical_surface_min_signed_m=float(signed[close].min()) if close.any() else None,
                       physical_samples_over_3mm_inside=int(np.sum(close&(signed<-.003))),
                       visible_fold_centers_inside_rod=int(inside.sum()),
                       visible_fold_gaussians=int(selected.sum()),raw_gaussians_retained=len(p),
                       maximum_display_contact_correction_m=g.fold_binding.last_contact_max_displacement if g.fold_binding is not None else 0.,
                       source_neckline_recovered=False)
        rows[name]['shaft_rays_checked']=len(rays)
        rows[name]['cloth_intersections_inside_shaft']=int(inside_shaft.sum())
        print(name,json.dumps(rows[name]),flush=True)
    return rows

if __name__=='__main__':
    result=check(ROOT/sys.argv[1] if len(sys.argv)>1 else None)
    (ROOT/'ekrar_validation/fold_contact_check.json').write_text(json.dumps(result,indent=2),encoding='utf8')
