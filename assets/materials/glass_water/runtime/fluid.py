"""Newton SolverBase extension: GPU PBF with original triangle-mesh boundaries.

Density constraints follow Macklin & Mueller, Position Based Fluids (2013).
Mesh distance queries follow NVIDIA Warp's example_mesh.py (Apache-2.0).
All lengths are metres; particle mass is rho0 * spacing**3. Kinematic
containers prescribe motion, with no claimed two-way rigid-body dynamics.
"""
import warp as wp
from newton.solvers import SolverBase
from collision_field import CollisionField,sample_field

@wp.func
def poly2(r2:float,h:float):
    a=wp.max(1.0-r2/(h*h),0.0)
    return 1.566681471/(h*h*h)*a*a*a

@wp.func
def gradient(r:wp.vec3,h:float):
    r2=wp.dot(r,r);g=wp.vec3(0.0)
    if r2>1.e-14 and r2<h*h:
        # Derivative of the SAME poly6 density kernel used for the fluid and
        # integrated wall mass. Mixing spiky and poly6 gradients here gives
        # incompatible pressure corrections at a thin, curved container wall.
        a=1.0-r2/(h*h)
        g=-9.400088826/(h*h*h*h*h)*a*a*r
    return g

@wp.func
def mesh_distance(mesh:wp.uint64,p:wp.vec3,q:wp.transform,limit:float):
    local=wp.transform_point(wp.transform_inverse(q),p)
    query=wp.mesh_query_point_sign_normal(mesh,local,limit)
    distance=limit;normal=wp.vec3(0.0)
    if query.result:
        closest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
        delta=local-closest
        distance=wp.length(delta)*query.sign
        normal=wp.transform_vector(q,wp.normalize(delta)*query.sign)
    return distance,normal

@wp.func
def closest_boundary(p:wp.vec3,q:wp.array[wp.transform],fields:wp.array[CollisionField],limit:float):
    d=p[2];n=wp.vec3(0.0,0.0,1.0);body=int(-1)
    for k in range(2):
        md,mn=sample_field(fields[k],p,q[k],limit)
        if md<d:
            d=md;n=mn;body=k
    return d,n,body

@wp.func
def boundary_density(d:float,h:float):
    x=wp.clamp(d/h,0.0,1.0);x2=x*x
    value=.5-(315.0/256.0)*x*(1.0+x2*(-4.0/3.0+x2*(6.0/5.0+x2*(-4.0/7.0+x2/9.0))))
    deriv=-(315.0/256.0)/h*wp.pow(1.0-x2,4.0)
    return value,deriv

@wp.func
def sweep(mesh:wp.uint64,old:wp.vec3,p:wp.vec3,previous:wp.transform,current:wp.transform,radius:float):
    a=wp.transform_point(wp.transform_inverse(previous),old)
    b=wp.transform_point(wp.transform_inverse(current),p)
    delta=b-a;length=wp.length(delta)
    if length>1.e-7:
        direction=delta/length
        query=wp.mesh_query_ray(mesh,a,direction,length)
        if query.result and wp.dot(query.normal,direction)<0.0:
            hit=a+direction*query.t
            remaining=b-hit
            b=hit+query.normal*(radius+1.e-5)+remaining-query.normal*wp.min(wp.dot(remaining,query.normal),0.0)
    return wp.transform_point(current,b)

@wp.kernel
def predict(p:wp.array[wp.vec3],v:wp.array[wp.vec3],old:wp.array[wp.vec3],q:wp.array[wp.transform],
            previous:wp.array[wp.transform],meshes:wp.array[wp.uint64],radius:float,dt:float):
    i=wp.tid();origin=p[i];old[i]=origin
    vel=v[i]+wp.vec3(0.0,0.0,-9.81)*dt
    target=origin+vel*dt
    for k in range(2):
        target=sweep(meshes[k],origin,target,previous[k],q[k],radius)
    p[i]=target

@wp.kernel
def boundaries(p:wp.array[wp.vec3],delta:wp.array[wp.vec3],q:wp.array[wp.transform],
               qd:wp.array[wp.spatial_vector],meshes:wp.array[wp.uint64],fields:wp.array[CollisionField],
               radius:float,h:float,wall:wp.array[wp.vec4],wall_v:wp.array[wp.vec3]):
    i=wp.tid();origin=p[i];target=origin+delta[i]
    # Constraint updates can also cross thin glass: sweep corrections as well.
    if wp.length(delta[i])>radius*.25:
        for k in range(2):
            target=sweep(meshes[k],origin,target,q[k],q[k],radius)
    for k in range(2):
        d,n,body=closest_boundary(target,q,fields,h)
        if d<radius:
            target+=n*(radius-d)
    d,n,body=closest_boundary(target,q,fields,h)
    rho,deriv=boundary_density(d,h)
    g=n*deriv
    wall[i]=wp.vec4(g[0],g[1],g[2],rho)
    velocity_wall=wp.vec3(0.0)
    if body>=0:
        velocity_wall=wp.spatial_top(qd[body])+wp.cross(wp.spatial_bottom(qd[body]),target-wp.transform_get_translation(q[body]))
    wall_v[i]=velocity_wall
    p[i]=target

@wp.kernel
def density_lambdas(grid:wp.uint64,p:wp.array[wp.vec3],wall:wp.array[wp.vec4],h:float,volume:float,
                    lam:wp.array[float],density:wp.array[float],neighbors:wp.array2d[wp.int32],counts:wp.array[wp.int32]):
    i=wp.hash_grid_point_id(grid,wp.tid());pi=p[i];w=wall[i]
    rho=w[3];gi=wp.vec3(w[0],w[1],w[2]);denom=float(0.0)
    query=wp.hash_grid_query(grid,pi,h);j=int(0);count=int(0)
    while wp.hash_grid_query_next(query,j):
        r=pi-p[j];r2=wp.dot(r,r)
        if r2<h*h:
            rho+=volume*poly2(r2,h)
            if j!=i:
                g=volume*gradient(r,h);gi+=g;denom+=wp.dot(g,g)
                if count<128:neighbors[i,count]=j
                count+=1
    denom+=wp.dot(gi,gi)
    lam[i]=-wp.max(rho-1.0,0.0)/(denom+.01/(h*h))
    density[i]=rho
    counts[i]=count

@wp.func
def pressure_delta(r:wp.vec3,a:float,b:float,h:float,volume:float):
    r2=wp.dot(r,r);result=wp.vec3(0.0)
    if r2<h*h:
        ratio=poly2(r2,h)/poly2(.09*h*h,h);ratio2=ratio*ratio
        tensile=-.00001*h*h*ratio2*ratio2
        result=volume*(a+b+tensile)*gradient(r,h)
    return result

@wp.kernel
def correct(grid:wp.uint64,p:wp.array[wp.vec3],lam:wp.array[float],wall:wp.array[wp.vec4],
            h:float,volume:float,delta:wp.array[wp.vec3],neighbors:wp.array2d[wp.int32],counts:wp.array[wp.int32]):
    i=wp.hash_grid_point_id(grid,wp.tid());pi=p[i];dp=wp.vec3(0.0)
    # Positions have not changed since the density pass: its neighbor list is
    # exact and avoids a second spatial search. Overflow uses the full query.
    if counts[i]<=128:
        for k in range(counts[i]):
            j=neighbors[i,k]
            dp+=pressure_delta(pi-p[j],lam[i],lam[j],h,volume)
    else:
        query=wp.hash_grid_query(grid,pi,h);j=int(0)
        while wp.hash_grid_query_next(query,j):
            if j!=i:dp+=pressure_delta(pi-p[j],lam[i],lam[j],h,volume)
    w=wall[i]
    # Relax the parallel Jacobi update; neighbouring pressure constraints are
    # solved simultaneously and otherwise over-correct a confined fluid column.
    correction=.2*(dp+lam[i]*wp.vec3(w[0],w[1],w[2]))
    length=wp.length(correction)
    if length>h*.025:correction*=h*.025/length
    delta[i]=correction

@wp.kernel
def velocity(p:wp.array[wp.vec3],old:wp.array[wp.vec3],v:wp.array[wp.vec3],dt:float):
    i=wp.tid();v[i]=(p[i]-old[i])/dt

@wp.kernel
def smooth_velocity(grid:wp.uint64,p:wp.array[wp.vec3],v:wp.array[wp.vec3],out:wp.array[wp.vec3],
                    wall:wp.array[wp.vec4],wall_v:wp.array[wp.vec3],h:float,volume:float,strength:float):
    i=wp.hash_grid_point_id(grid,wp.tid());pi=p[i];vi=v[i];dv=wp.vec3(0.0);weight=float(0.)
    query=wp.hash_grid_query(grid,pi,h);j=int(0)
    while wp.hash_grid_query_next(query,j):
        if j!=i:
            r=pi-p[j];r2=wp.dot(r,r)
            if r2<h*h:
                w=volume*poly2(r2,h);dv+=w*(v[j]-vi);weight+=w
    # Water needs weak wall shear; using the full numerical XSPH coefficient
    # here makes it cling to the rotating bottle like syrup.
    out[i]=vi+strength*dv/wp.max(weight,1.)+.02*wall[i][3]*(wall_v[i]-vi)


@wp.kernel
def remove_contact_rebound(p:wp.array[wp.vec3],v:wp.array[wp.vec3],incoming:wp.array[wp.vec3],
                           q:wp.array[wp.transform],qd:wp.array[wp.spatial_vector],
                           fields:wp.array[CollisionField],radius:float,dt:float):
    i=wp.tid();point=p[i]
    d,n,body=closest_boundary(point,q,fields,radius*1.5)
    if d<radius*1.2:
        wall=wp.vec3(0.)
        if body>=0:
            wall=wp.spatial_top(qd[body])+wp.cross(wp.spatial_bottom(qd[body]),point-wp.transform_get_translation(q[body]))
        before=incoming[i]+wp.vec3(0.,0.,-9.81)*dt-wall
        relative=v[i]-wall
        # Position projection must not turn an incoming contact into a bounce.
        if wp.dot(before,n)<0.:
            relative-=n*wp.max(wp.dot(relative,n),0.)
        v[i]=wall+relative

class SolverPBF(SolverBase):
    """Scoped prototype solver, operating on Newton Model/State on CUDA."""
    def __init__(self,model,meshes,fields,spacing,iterations=6,viscosity=.45):
        super().__init__(model)
        self.meshes=meshes;self.fields=fields;self.h=spacing*2.4;self.volume=spacing**3
        self.radius=spacing*.45;self.iterations=iterations;self.viscosity=viscosity
        n=model.particle_count
        self.grid=wp.HashGrid(64,32,64);self.grid.reserve(n)
        self.old=wp.empty(n,dtype=wp.vec3);self.delta=wp.zeros(n,dtype=wp.vec3)
        self.incoming=wp.empty(n,dtype=wp.vec3)
        self.wall=wp.zeros(n,dtype=wp.vec4);self.lam=wp.zeros(n,dtype=float)
        self.wall_v=wp.zeros(n,dtype=wp.vec3)
        self.density=wp.zeros(n,dtype=float);self.tempv=wp.empty(n,dtype=wp.vec3)
        self.neighbors=wp.empty((n,128),dtype=wp.int32);self.counts=wp.zeros(n,dtype=wp.int32)
        self.previous=wp.clone(model.body_q)

    def step(self,state_in,state_out,control,contacts,dt):
        if state_in is not state_out:
            state_out.particle_q.assign(state_in.particle_q)
            state_out.particle_qd.assign(state_in.particle_qd)
            state_out.body_q.assign(state_in.body_q)
        s=state_out;n=self.model.particle_count;p=s.particle_q;v=s.particle_qd
        self.incoming.assign(v)
        wp.launch(predict,n,inputs=[p,v,self.old,s.body_q,self.previous,self.meshes,self.radius,dt])
        self.delta.zero_()
        wp.launch(boundaries,n,inputs=[p,self.delta,s.body_q,s.body_qd,self.meshes,self.fields,self.radius,self.h,self.wall,self.wall_v])
        for _ in range(self.iterations):
            self.grid.build(p,self.h)
            wp.launch(density_lambdas,n,inputs=[self.grid.id,p,self.wall,self.h,self.volume,self.lam,self.density,self.neighbors,self.counts])
            wp.launch(correct,n,inputs=[self.grid.id,p,self.lam,self.wall,self.h,self.volume,self.delta,self.neighbors,self.counts])
            wp.launch(boundaries,n,inputs=[p,self.delta,s.body_q,s.body_qd,self.meshes,self.fields,self.radius,self.h,self.wall,self.wall_v])
        wp.launch(velocity,n,inputs=[p,self.old,v,dt])
        self.grid.build(p,self.h)
        wp.launch(smooth_velocity,n,inputs=[self.grid.id,p,v,self.tempv,self.wall,self.wall_v,self.h,self.volume,self.viscosity])
        v.assign(self.tempv)
        wp.launch(remove_contact_rebound,n,inputs=[p,v,self.incoming,s.body_q,s.body_qd,self.fields,self.radius,dt])
        self.previous.assign(s.body_q)
