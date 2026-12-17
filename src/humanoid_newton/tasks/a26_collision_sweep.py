"""CPU proposals against registered room boxes and authored OFF-switch hulls.

This is collision checking only. It neither advances nor writes the simulator.
Native gait, tracking, contacts and final recorded self-geometry remain required.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
from humanoid_newton.runtime.project_catalog import asset_file


class IndexSweep:
    def __init__(self,scene):
        spec=mujoco.MjSpec.from_file(str(asset_file('robot:g1','inspire_controller_mjcf')))
        self.labels={}
        def obstacles(path,R,origin,prefix):
            stage=Usd.Stage.Open(str(path))
            for p in stage.Traverse():
                if not p.HasAPI(UsdPhysics.CollisionAPI):continue
                if not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():continue
                world=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
                scales=np.linalg.norm(world[:3,:3],axis=0);rot=R@world[:3,:3]/scales
                name='a26_obstacle_'+str(len(self.labels));self.labels[name]=prefix+str(p.GetPath())
                if p.GetTypeName()=='Cube':
                    spec.worldbody.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=origin+R@world[:3,3],size=float(UsdGeom.Cube(p).GetSizeAttr().Get())*scales/2,
                        quat=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]],contype=1,conaffinity=1)
                elif p.GetTypeName()=='Mesh':
                    if UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()!='convexHull':
                        raise ValueError(f'Unsupported A26 collision mesh: {p.GetPath()}')
                    mesh=UsdGeom.Mesh(p);points=np.asarray(mesh.GetPointsAttr().Get())
                    points=(points@world[:3,:3].T+world[:3,3])@R.T+origin
                    faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                    spec.add_mesh(name=name+'_mesh',uservert=points.ravel().tolist(),userface=faces.tolist())
                    spec.worldbody.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=name+'_mesh',contype=1,conaffinity=1)
                else:raise ValueError(f'Unsupported A26 collider: {p.GetPath()}')
        obstacles(asset_file(scene['background_asset'],scene['collision_field']),np.eye(3),np.zeros(3),'room')
        fixture=next(p for p in scene['fixed_objects'] if p['name']=='wall_switch')
        obstacles(asset_file(fixture['asset_id'],'newton_usd'),
            Rotation.from_euler('xyz',fixture['rotation_deg'],degrees=True).as_matrix(),np.array(fixture['position_m']),'switch')
        self.model=spec.compile();self.data=mujoco.MjData(self.model)

    def check(self,ik,root,commands):
        bad=[]
        for k,q in enumerate(commands):
            ik.ik.set(root,q);self.data.qpos[:]=ik.ik.d.qpos;mujoco.mj_forward(self.model,self.data)
            for contact in self.data.contact:
                if contact.dist>=0:continue
                names=[self.model.geom(int(g)).name for g in contact.geom]
                bodies=[self.model.body(int(self.model.geom_bodyid[g])).name for g in contact.geom]
                obstacle=next((self.labels[n] for n in names if n in self.labels),None)
                if obstacle and obstacle.endswith('/floor') and any('ankle_roll_link' in b for b in bodies):continue
                if obstacle and '/rocker/' in obstacle and any('right_hand_index' in b for b in bodies):continue
                bad.append(dict(row=k,distance_m=float(contact.dist),obstacle=obstacle,bodies=bodies))
        return dict(rows=len(commands),passed=not bad,negative_contacts=len(bad),first_contacts=bad[:5])
