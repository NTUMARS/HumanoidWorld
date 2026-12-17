"""Newton tiled sensor on a USD visual model, independent of physical geometry."""
import numpy as np
import warp as wp
from .opengl_capture import USDVisualCapture


class WarpVisualCapture(USDVisualCapture):
    def __init__(self, sim, task):
        from newton.sensors import SensorTiledCamera
        super().__init__(sim, task)
        self.soft_bindings = []
        props = getattr(self.physics.get_model(), 'soft_props', ())
        if props:
            from scipy.spatial import cKDTree
            from scipy.spatial.transform import Rotation
            transforms = self.model.shape_transform.numpy()
            scales = self.model.shape_scale.numpy()
            bodies = self.model.shape_body.numpy()
            for prop in props:
                matches = [i for i, label in enumerate(self.model.shape_label)
                           if label == prop.path + '/soft_surface']
                if len(matches) != 1 or int(bodies[matches[0]]) != -1:
                    raise ValueError(f'Missing static deformable visual mesh: {prop.key}')
                i = matches[0]
                mesh = self.model.shape_source[i].mesh
                rotation = Rotation.from_quat(transforms[i, 3:])
                world = rotation.apply(mesh.points.numpy() * scales[i]) + transforms[i, :3]
                error, indices = cKDTree(prop.vertices).query(world)
                if np.max(error) > 1e-4:
                    raise ValueError(f'Deformable camera mesh mapping mismatch: {prop.key}')
                self.soft_bindings.append((prop, i, mesh, indices, rotation,
                                           transforms[i, :3], scales[i]))
                self.model.shape_source[i]._normals = None
        self.soft_lower = self.model.shape_collision_aabb_lower.numpy().copy()
        self.soft_upper = self.model.shape_collision_aabb_upper.numpy().copy()
        self.soft_ray_bounds = self.model.bvh_shape_bounds.numpy().copy()
        self.sensor = SensorTiledCamera(self.model, default_render_config=SensorTiledCamera.RenderConfig(
            enable_textures=True, enable_shadows=False, enable_ambient_lighting=True,
            enable_backface_culling=False))
        self.sensor.utils.create_default_light()
        p = self.profile
        self.rays = {}
        self.color = self.sensor.utils.create_color_image_output(p['width'], p['height'], 1)
        self.transforms = wp.empty((1, self.model.world_count), dtype=wp.transformf, device='cuda:0')

    def close(self):
        pass  # No window or external renderer process is owned by this sensor.

    def sync(self):
        super().sync()
        if not self.soft_bindings:
            return
        particles = self.physics.get_state_0().particle_q.numpy()
        if not np.isfinite(particles).all():
            raise ValueError('Non-finite deformable render snapshot')
        for prop, i, mesh, mapping, rotation, translation, scale in self.soft_bindings:
            points = particles[prop.start:prop.stop][mapping]
            local = rotation.inv().apply(points - translation) / scale
            mesh.points.assign(local.astype(np.float32))
            mesh.refit()
            self.soft_lower[i], self.soft_upper[i] = local.min(axis=0), local.max(axis=0)
            self.soft_ray_bounds[i, 0] = self.soft_lower[i]
            self.soft_ray_bounds[i, 1] = self.soft_upper[i]
        self.model.shape_collision_aabb_lower.assign(self.soft_lower)
        self.model.shape_collision_aabb_upper.assign(self.soft_upper)
        self.model.bvh_shape_bounds.assign(self.soft_ray_bounds)

    def render(self, camera):
        self.sync()
        self.model.bvh_refit_shapes(self.state)
        self.transforms.assign(np.array([[np.concatenate([camera.position, camera.rotation])]], dtype=np.float32))
        p = self.profile
        if camera.calibrated not in self.rays:
            # Author exact pinhole rays (OpenGL: -Z forward, +Y up).
            fx, fy, cx, cy = p['fx'], p['fy'], p['cx'], p['cy']
            if not camera.calibrated:
                fx = fy = p['width'] * 24. / 36.
                cx, cy = p['width']/2, p['height']/2
            y, x = np.mgrid[:p['height'], :p['width']]
            direction = np.stack([(x+.5-cx)/fx, -(y+.5-cy)/fy, -np.ones_like(x)], axis=-1)
            direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
            rays = np.zeros((1, p['height'], p['width'], 2, 3), dtype=np.float32)
            rays[0, :, :, 1] = direction
            self.rays[camera.calibrated] = wp.array(rays, dtype=wp.vec3f, device='cuda:0')
        self.sensor.update(self.state, self.transforms, self.rays[camera.calibrated], color_image=self.color)
        rgba = self.sensor.utils.to_rgba_from_color(self.color)
        return rgba.reshape((p['height'], p['width'], 4))
