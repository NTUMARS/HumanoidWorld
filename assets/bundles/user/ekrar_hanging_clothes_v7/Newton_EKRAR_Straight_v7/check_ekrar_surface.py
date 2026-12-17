"""Independent closest-surface checks of the final Newton cloth triangle surfaces."""
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from ekrar_scene import EkrarScene,ROOT,NAMES

def check():
    scene=EkrarScene();mesh=trimesh.Trimesh(scene.vertices,scene.faces,process=True)
    data=np.load(ROOT/'qa/ekrar_8s.npz');body=data['body_q'][0]
    q=Rotation.from_quat(body[3:]).inv().apply(data['positions']-body[:3])
    result={}
    for i,name in enumerate(NAMES):
        proxy=np.load(ROOT/name/'simulation.npz');f=proxy['faces'];n=len(proxy['vertices'])
        v=q[i*n:(i+1)*n];tri=v[f]
        points=np.vstack([v,tri.mean(1),(tri[:,0]+tri[:,1])/2,(tri[:,0]+tri[:,2])/2,(tri[:,1]+tri[:,2])/2])
        near,distance,ids=trimesh.proximity.closest_point(mesh,points)
        signed=np.einsum('ni,ni->n',points-near,mesh.face_normals[ids])
        close=distance<.015
        speed=np.linalg.norm(data['velocities'][i*n:(i+1)*n],axis=1)
        row={'samples':len(points),'method':'All physical vertices, triangle centroids and three edge midpoints; nearest oriented original visual triangle within 15 mm',
             'minimum_near_surface_signed_distance_m':float(signed[close].min()),
             'samples_more_than_3mm_inside':int(np.sum(close&(signed<-.003))),
             'speed_percentiles_m_s':dict(zip(['p50','p95','p99','maximum'],np.quantile(speed,[.5,.95,.99,1]).tolist()))}
        row['surface_sample_test_pass']=row['samples_more_than_3mm_inside']==0
        result[name]=row
    path=ROOT/'ekrar_validation/validation.json';report=json.loads(path.read_text())
    report['cloth_contact']='Vertex contact on original 6503 triangles plus edge/face contact against 1 mm SDF of same mesh; same dynamic rack body'
    report['rigid_soft_full_surface_contact']=True
    report['sdf_voxel_size_m']=.001
    report['surface_checks']=result
    report['combined_validation_pass']=report['suspension_test_pass'] and all(x['surface_sample_test_pass'] for x in result.values())
    path.write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
    return report['combined_validation_pass']

if __name__=='__main__':assert check()
