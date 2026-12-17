"""Watertight opaque fabric coverage behind the unchanged scanned surface."""
import numpy as np

def backing_vertices(vertices,faces,inset=.008):
    tri=vertices[faces]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals=np.zeros_like(vertices)
    for k in range(3):np.add.at(normals,faces[:,k],n)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
    return (vertices-inset*normals).astype(np.float32)

def backing_color(skin):
    use=(~skin.rigid)&(skin.alpha[:,0]>.5)&(skin.p[:,2]>.1)&(skin.p[:,2]<.5)
    return tuple(np.round(np.median(skin.rgb[use],axis=0)*255).astype(int))
