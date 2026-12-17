"""Cached narrow-band distance/normal fields sampled from the source shells.

Only accelerates near-wall pressure queries. Continuous collision sweeps and
validation still use the original dilated triangle meshes.
"""
from runtime import ROOT
import hashlib
import numpy as np
import warp as wp


@wp.struct
class CollisionField:
    values: wp.array[wp.vec4]
    origin: wp.vec3
    dims: wp.vec3i
    voxel: float


@wp.func
def sample_field(field:CollisionField,p:wp.vec3,pose:wp.transform,limit:float):
    local=wp.transform_point(wp.transform_inverse(pose),p)
    c=(local-field.origin)/field.voxel
    i=int(wp.floor(c[0]));j=int(wp.floor(c[1]));k=int(wp.floor(c[2]))
    distance=limit;normal=wp.vec3(0.0)
    if i>=0 and j>=0 and k>=0 and i<field.dims[0]-1 and j<field.dims[1]-1 and k<field.dims[2]-1:
        t=c-wp.vec3(float(i),float(j),float(k));value=wp.vec4(0.0)
        for x in range(2):
            for y in range(2):
                for z in range(2):
                    w=wp.abs(float(x)-1.0+t[0])*wp.abs(float(y)-1.0+t[1])*wp.abs(float(z)-1.0+t[2])
                    index=((i+x)*field.dims[1]+j+y)*field.dims[2]+k+z
                    value+=field.values[index]*w
        # 80 microns of conservatism cover interpolation error at curved walls.
        distance=value[3]-.00008
        normal=wp.transform_vector(pose,wp.normalize(wp.vec3(value[0],value[1],value[2])))
    return distance,normal


@wp.kernel
def bake(mesh:wp.uint64,field:CollisionField):
    index=wp.tid();i=index//(field.dims[1]*field.dims[2])
    j=(index//field.dims[2])%field.dims[1];k=index%field.dims[2]
    p=field.origin+wp.vec3(float(i),float(j),float(k))*field.voxel
    query=wp.mesh_query_point_sign_normal(mesh,p,.03)
    value=wp.vec4(0.0,0.0,0.0,.03)
    if query.result:
        closest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
        delta=p-closest;normal=wp.normalize(delta)*query.sign
        value=wp.vec4(normal[0],normal[1],normal[2],wp.length(delta)*query.sign)
    field.values[index]=value


def build_field(name,mesh,vertices,indices,voxel=.001):
    digest=hashlib.sha256(vertices.tobytes()+indices.tobytes()+str(voxel).encode()).hexdigest()[:16]
    cache=ROOT/'assets'/'sdf_cache';cache.mkdir(exist_ok=True)
    path=cache/(name+'_'+digest+'.npz')
    origin=(vertices.min(axis=0)-.012).astype(np.float32)
    dims=(np.ceil((vertices.max(axis=0)+.012-origin)/voxel).astype(np.int32)+1)
    field=CollisionField();field.origin=wp.vec3(*origin);field.dims=wp.vec3i(*dims);field.voxel=voxel
    if path.exists():
        with np.load(path) as data:values=data['values']
        field.values=wp.array(values,dtype=wp.vec4)
    else:
        print(f'Baking {name} collision field: {tuple(dims)}',flush=True)
        field.values=wp.empty(int(np.prod(dims)),dtype=wp.vec4)
        wp.launch(bake,len(field.values),inputs=[mesh.id,field])
        np.savez_compressed(path,values=field.values.numpy(),origin=origin,dims=dims,voxel=voxel)
    return field
