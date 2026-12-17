import numpy as np
def scaled_inertia(inertia, scale):
    # Uniform density under an affine scaling about the body's centre of mass.
    s=np.asarray(scale,dtype=float)
    I=np.asarray(inertia,dtype=float).reshape(3,3)
    if s.shape!=(3,) or np.any(s<=0) or not np.isfinite(s).all():raise ValueError('invalid scale')
    covariance=np.trace(I)*np.eye(3)*0.5-I
    a=np.diag(s)
    result=np.linalg.det(a)*(a@covariance@a.T)
    return np.trace(result)*np.eye(3)-result
def apply(builder, scale):
    import warp as wp
    s=np.asarray(scale,dtype=float)
    factor=float(np.prod(s))
    if s.shape!=(3,) or not np.isfinite(s).all() or np.any(s<=0):raise ValueError('invalid scale')
    for i, old_mass in enumerate(builder.body_mass):
        old_inv=float(builder.body_inv_mass[i])
        I=scaled_inertia(builder.body_inertia[i],s)
        if not np.isfinite(I).all() or not np.allclose(I,I.T,atol=1e-5) or np.linalg.eigvalsh(I).min()<=0:
            raise ValueError('invalid inertia for body '+str(i))
        builder.body_mass[i]=float(old_mass)*factor
        builder.body_inv_mass[i]=old_inv/factor
        builder.body_inertia[i]=wp.mat33(*I.reshape(-1).tolist())
        builder.body_inv_inertia[i]=wp.mat33(*np.linalg.inv(I).reshape(-1).tolist())
