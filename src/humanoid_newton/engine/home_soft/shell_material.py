"""Metric thin-shell coefficients for the pinned VBD hinge energy.

Discrete-shell edge measure follows Grinspun et al. (2003),
https://multires.caltech.edu/pubs/ds.pdf . Material values need calibration;
this conversion alone does not certify that a scanned solid skin is a midsurface.
"""
import numpy as np


def plane_stress_membrane(young_pa,thickness_m,poisson):
    if not np.isfinite([young_pa,thickness_m,poisson]).all() or min(young_pa,thickness_m)<=0 or not -1<poisson<.5:
        raise ValueError('Invalid isotropic shell material')
    mu=young_pa*thickness_m/(2*(1+poisson))
    lam=young_pa*thickness_m*poisson/(1-poisson**2)
    return mu,lam


def metric_hinge_stiffness(vertices,edges,young_pa,thickness_m,poisson):
    """Return VBD edge_ke in N, not plate rigidity in N*m.

VBD energy is 0.5 * edge_ke * rest_edge_length * angle_change^2.
The discrete shell uses plate rigidity times edge_length/dual_height.
Dual height is one third of the mean incident triangle altitude.
Boundary edges have no bending pair and return zero.
"""
    plane_stress_membrane(young_pa,thickness_m,poisson)
    vertices=np.asarray(vertices,dtype=np.float64)
    edges=np.asarray(edges,dtype=np.int64)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or edges.ndim!=2 or edges.shape[1]!=4:
        raise ValueError('Expected vertex xyz and four-index hinge stencils')
    if not np.isfinite(vertices).all() or np.any(edges>=len(vertices)) or np.any(edges<-1):
        raise ValueError('Invalid shell geometry')
    valid=(edges>=0).all(axis=1)
    q=vertices[edges[valid]]
    length=np.linalg.norm(q[:,3]-q[:,2],axis=1)
    area_sum=.5*(np.linalg.norm(np.cross(q[:,2]-q[:,0],q[:,3]-q[:,0]),axis=1)
                  +np.linalg.norm(np.cross(q[:,3]-q[:,1],q[:,2]-q[:,1]),axis=1))
    if np.any(length<=0) or np.any(area_sum<=0):
        raise ValueError('Degenerate hinge geometry')
    dual_height=area_sum/(3*length)
    rigidity=young_pa*thickness_m**3/(12*(1-poisson**2))
    result=np.zeros(len(edges))
    result[valid]=rigidity/dual_height
    return result
