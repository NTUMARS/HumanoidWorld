"""Non-physical source-wall penetration measurement using native robot shapes.

The measured finite support wall is a checker only: it adds no collider, force,
controller correction, render geometry or source-asset edit.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class SourceWallCheck:
    def __init__(self,env,wall):
        import newton
        self.wall=wall;self.shapes=[];self.minimum_m=float('inf');self.minimum_supported_m=float('inf');self.first_violation=None;self.unsupported_crossings=0
        if 'support_file' in wall:
            import hashlib
            from .generalization import REPO
            file=REPO/wall['support_file']
            if hashlib.sha256(file.read_bytes()).hexdigest()!=wall['support_sha256']:raise ValueError('Source-wall support hash mismatch')
            with np.load(file) as data:
                self.support=cKDTree(data['cells']*float(data['cell_size_m']));self.support_distance=float(data['maximum_sample_distance_m'])
                self.depth=np.asarray(data['depth_m'])
        else:
            self.support=cKDTree(np.asarray(wall['support_points'],float));self.support_distance=.03
            self.depth=np.asarray(wall.get('support_depth_m',[0.]*len(wall['support_points'])))
        model=env.scene.model;parents=model.shape_body.numpy();flags=model.shape_flags.numpy()
        transforms=model.shape_transform.numpy();scales=model.shape_scale.numpy();types=model.shape_type.numpy()
        names={int(v):k.lower() for k,v in newton.GeoType.__members__.items()}
        for i,body in enumerate(parents):
            if body<0 or '/g1/' not in env.scene.labels[body] or not int(flags[i])&int(newton.ShapeFlags.COLLIDE_SHAPES):continue
            kind=names[int(types[i])];source=model.shape_source[i]
            vertices=getattr(source,'vertices',None) if source is not None else None
            if kind in ('mesh','convex_mesh'):
                if vertices is None:raise ValueError('Wall checker requires native collision vertices')
                vertices=np.asarray(vertices)*scales[i]
            elif kind not in ('sphere','capsule','box','cylinder','ellipsoid'):
                raise ValueError(f'Unsupported registered robot geometry {kind}')
            self.shapes.append(dict(body=int(body),label=model.shape_label[i],kind=kind,transform=transforms[i],scale=scales[i],vertices=vertices))
        if not self.shapes:raise ValueError('No registered colliding robot shapes')

    def update(self,env,frame):
        from humanoid_newton.env.scene import transform_mul
        poses=env.scene.body_q();normal=np.asarray(self.wall['normal_into_room']);point=np.asarray(self.wall['point_m'])
        tangent=np.asarray(self.wall['tangent']);low,high=self.wall['tangent_limits_m']
        for shape in self.shapes:
            pose=transform_mul(poses[shape['body']],shape['transform']);R=Rotation.from_quat(pose[3:]).as_matrix()
            n=R.T@normal;s=shape['scale'];kind=shape['kind']
            if kind in ('mesh','convex_mesh'):
                vertices=shape['vertices'];local=vertices[np.argmin(vertices@n)]
            elif kind=='sphere':local=-n*s[0]
            elif kind=='capsule':local=-n*s[0]+np.array([0,0,-np.sign(n[2])*s[1]])
            elif kind=='box':local=-np.sign(n)*s
            elif kind=='ellipsoid':local=-(s*s*n)/max(np.linalg.norm(s*n),1e-12)
            else:
                local=np.array([-n[0]*s[0]/max(np.linalg.norm(n[:2]),1e-12),-n[1]*s[0]/max(np.linalg.norm(n[:2]),1e-12),-np.sign(n[2])*s[1]])
            world=pose[:3]+R@local;along=float(world@tangent)
            if not low<=along<=high or not self.wall['height_m'][0]<=world[2]<=self.wall['height_m'][1]:continue
            clearance=float((world-point)@normal);self.minimum_m=min(self.minimum_m,clearance)
            if clearance<.04:
                distance,index=self.support.query([along,world[2]]);distance=float(distance)
                if distance>self.support_distance:
                    if clearance<-.002:self.unsupported_crossings+=1
                    continue
                actual_clearance=clearance-float(self.depth[index]);self.minimum_supported_m=min(self.minimum_supported_m,actual_clearance)
                if actual_clearance>=-.002:continue
                self.first_violation=dict(frame=frame,shape=shape['label'],signed_clearance_m=actual_clearance,
                    plane_signed_clearance_m=clearance,source_depth_m=float(self.depth[index]),point_m=world.tolist(),
                    measurement_type='source_wall_geometry',source_support_distance_m=distance,force_contact=False)
                return self.first_violation
        return None

    def report(self):
        return dict(measurement='Native collision-shape support against measured finite source wall; not a force simulation',
            minimum_plane_clearance_m=self.minimum_m if np.isfinite(self.minimum_m) else None,
            minimum_supported_clearance_m=self.minimum_supported_m if np.isfinite(self.minimum_supported_m) else None,
            first_violation=self.first_violation,wall=self.wall,penetration_tolerance_m=.002,
            unsupported_plane_crossings_ignored=self.unsupported_crossings,
            limitation='Checks the mounting wall only; source floor/furniture retain authored native contacts')
