"""Continuous liquid surface with round cross-sections in free flight.

Local Newton 1.6 adapter; changes rendering kernels, never solver state.
"""
import newton
import warp as wp


@wp.kernel
def coherent_liquid(grid:wp.uint64,p:wp.array[wp.vec3],spacing:float,
                    flags:wp.array[wp.int32],radii:wp.array[float]):
    i=wp.tid();query=wp.hash_grid_query(grid,p[i],spacing*3.)
    j=int(0);count=int(0)
    while wp.hash_grid_query_next(query,j):
        if j!=i and wp.length_sq(p[j]-p[i])<spacing*spacing*9.:count+=1
    # Render the coherent liquid. Sparse spray remains simulated and conserved,
    # but is not inflated into individual visible beads. Fade density at edges.
    amount=wp.clamp((float(count)-10.)/14.,0.,1.)
    flags[i]=wp.where(amount>.01,1,0)
    radii[i]=spacing*.5*wp.pow(wp.max(amount,.001),1./3.)


@wp.kernel
def round_free_surface(grid:wp.uint64,p:wp.array[wp.vec3],v:wp.array[wp.vec3],
                       q:wp.array[wp.transform],flags:wp.array[wp.int32],spacing:float,
                       matrices:wp.array[wp.mat33],determinants:wp.array[float],
                       reach:wp.array[wp.vec3],fallback:wp.array[wp.int32]):
    i=wp.tid()
    if flags[i]==0:return
    point=p[i]
    local=wp.transform_point(wp.transform_inverse(q[0]),point)
    outside=local[2]>.194 or wp.length(wp.vec2(local[0],local[1]))>.035
    if outside and point[2]>.012:
        # Free jets use equal transverse axes: sparse PCA neighbourhoods must
        # not make flying discs. Isolated droplets approach round kernels.
        query=wp.hash_grid_query(grid,point,spacing*3.)
        j=int(0);count=int(0)
        while wp.hash_grid_query_next(query,j):
            if j!=i and wp.length_sq(p[j]-point)<spacing*spacing*9.:count+=1
        dense=wp.clamp((float(count)-2.)/10.,0.,1.)
        dense=dense*dense*(3.-2.*dense)
        speed=wp.length(v[i]);direction=wp.vec3(0.,0.,1.)
        if speed>1.e-5:direction=v[i]/speed
        connected=wp.clamp(float(count)/4.,0.,1.)
        connected=connected*connected*(3.-2.*connected)
        aspect=1.+2.5*connected*wp.clamp(speed/.7,0.,1.)
        radius=spacing*(.95+1.25*dense)
        b=radius/wp.pow(aspect,1./3.);a=b*aspect
        nn=wp.outer(direction,direction)
        identity=wp.identity(n=3,dtype=float)
        matrices[i]=identity/b+nn*(1./a-1./b)
        determinants[i]=1./(a*b*b)
        extent=wp.vec3(0.)
        for axis in range(3):
            extent[axis]=2.*wp.sqrt(b*b+(a*a-b*b)*direction[axis]*direction[axis])
        reach[i]=extent;fallback[i]=0


class RoundJetSurface(newton.geometry.ParticleSurface):
    def __init__(self,scene):
        self.scene=scene
        spacing=scene.spacing
        super().__init__(voxel_size=spacing*.4,kernel_radius=spacing*4.,
            threshold=.075,max_grid_cells=2097152,smooth_lambda=.8,kernel_scale=.55,
            anisotropic=True,anisotropy_min_neighbors=8,anisotropy_strength=.8,anisotropy_ratio=3.,
            field_smooth_iterations=0,mesh_smooth_iterations=2,mesh_smooth_lambda=.35,
            device=scene.model.device)

    def _prepare_particle_values(self,workspace,positions,particle_count,flags,use_flags,
                                 particle_world,use_worlds,device):
        super()._prepare_particle_values(workspace,positions,particle_count,flags,use_flags,
                                         particle_world,use_worlds,device)
        wp.launch(round_free_surface,particle_count,inputs=[self._hash_grid.id,self._smoothed,
            self.scene.state.particle_qd,self.scene.state.body_q,flags,self.scene.spacing,
            self._G,self._det_G,self._density_reach,self._isotropic_fallback],device=device)


def water_radii(scene):
    # Newton surface density uses 8*r**3 as the sample volume.
    return wp.full(scene.model.particle_count,scene.spacing*.5,dtype=float,device=scene.model.device)


class WaterSurface:
    def __init__(self,scene):
        self.scene=scene;self.surface=RoundJetSurface(scene);self.radii=water_radii(scene)
        self.flags=wp.ones(scene.model.particle_count,dtype=wp.int32,device=scene.model.device)
        self.filter_grid=wp.HashGrid(64,32,64,device=scene.model.device)
        self.filter_grid.reserve(scene.model.particle_count)

    def extract(self):
        scene=self.scene;p=scene.state.particle_q
        self.filter_grid.build(p,scene.spacing*3.)
        wp.launch(coherent_liquid,scene.model.particle_count,inputs=[self.filter_grid.id,p,scene.spacing,self.flags,self.radii])
        return self.surface.extract(p,self.radii,particle_flags=self.flags)
