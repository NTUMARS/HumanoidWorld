"""Experimental sealed-shell ideal-gas loading (SI), not a PET material law.

Fixed gas amount, isothermal loading, ambient pressure initially balanced.
Only valid on a consistently outward-oriented, closed air-envelope surface.
Forces are distributed by triangle area; no positional clamp or rigid binding.
"""
import numpy as np
import trimesh
import warp as wp


def enclosed_volume(vertices, faces):
    relative=np.asarray(vertices,dtype=np.float64)-np.asarray(vertices)[0]
    triangles=relative[np.asarray(faces)]
    return np.einsum('ij,ij->i',triangles[:,0],np.cross(triangles[:,1],triangles[:,2])).sum()/6


def reference_forces(vertices, faces, rest_volume, ambient_pa=101325.):
    vertices=np.asarray(vertices,dtype=np.float64)
    faces=np.asarray(faces,dtype=np.int32)
    volume=enclosed_volume(vertices,faces)
    if volume<=0 or rest_volume<=0 or ambient_pa<=0 or not np.isfinite([volume,rest_volume,ambient_pa]).all():
        raise ValueError('Positive finite enclosed volumes are required')
    pressure=ambient_pa*(rest_volume/volume-1.)
    triangles=vertices[faces]
    load=pressure*np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])/6
    forces=np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(forces,faces[:,corner],load)
    return forces,volume,pressure


@wp.kernel
def volume_kernel(q:wp.array[wp.vec3], faces:wp.array[wp.vec3i], volume:wp.array[wp.float64]):
    face=faces[wp.tid()]
    origin=wp.vec3d(q[faces[0][0]])
    a=wp.vec3d(q[face[0]])-origin
    b=wp.vec3d(q[face[1]])-origin
    c=wp.vec3d(q[face[2]])-origin
    v=wp.dot(a,wp.cross(b,c))/wp.float64(6.)
    wp.atomic_add(volume,0,v)


@wp.kernel
def force_kernel(q:wp.array[wp.vec3], faces:wp.array[wp.vec3i], volume:wp.array[wp.float64],
                 rest_volume:wp.float64, ambient_pa:float, forces:wp.array[wp.vec3], invalid:wp.array[int]):
    face=faces[wp.tid()]
    v=volume[0]
    if not wp.isfinite(v) or v<=wp.float64(0.):
        wp.atomic_max(invalid,0,1)
        return
    pressure=ambient_pa*wp.float32(rest_volume/v-wp.float64(1.))
    load=pressure*wp.cross(q[face[1]]-q[face[0]],q[face[2]]-q[face[0]])/6.
    wp.atomic_add(forces,face[0],load)
    wp.atomic_add(forces,face[1],load)
    wp.atomic_add(forces,face[2],load)


class SealedShellPressure:
    def __init__(self,vertices,faces,device,ambient_pa=101325.,particle_indices=None):
        mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
        if not mesh.is_volume or len(mesh.split())!=1:
            raise ValueError('Pressure requires one closed outward-oriented air envelope')
        if not np.isfinite(ambient_pa) or ambient_pa<=0:
            raise ValueError('Ambient pressure must be positive and finite')
        self.rest_volume=float(enclosed_volume(vertices,faces))
        self.ambient_pa=float(ambient_pa)
        indices=np.arange(len(vertices),dtype=np.int32) if particle_indices is None else np.asarray(particle_indices)
        if (indices.shape!=(len(vertices),) or not np.issubdtype(indices.dtype,np.integer)
                or np.any(indices<0) or len(np.unique(indices))!=len(indices)):
            raise ValueError('Particle mapping must contain one unique nonnegative index per vertex')
        self.max_index=int(indices.max())
        self.faces=wp.array(indices[np.asarray(faces,dtype=np.int32)],dtype=wp.vec3i,device=device)
        self.volume=wp.zeros(1,dtype=wp.float64,device=device)
        self.invalid=wp.zeros(1,dtype=int,device=device)

    def apply(self,state):
        if len(state.particle_q)<=self.max_index or len(state.particle_f)<=self.max_index:
            raise ValueError('Particle mapping exceeds the provided state')
        self.volume.zero_()
        wp.launch(volume_kernel,len(self.faces),inputs=[state.particle_q,self.faces,self.volume],device=self.faces.device)
        wp.launch(force_kernel,len(self.faces),inputs=[state.particle_q,self.faces,self.volume,
            self.rest_volume,self.ambient_pa,state.particle_f,self.invalid],device=self.faces.device)

    def check(self):
        if self.invalid.numpy()[0]:
            raise ValueError('Sealed air envelope inverted or became nonfinite')
