"""Original SIMPLE xfrc_applied, applied by the native manager each substep."""


def object_force_vectors(object_bodies):
    if len(set(object_bodies.values())) != len(object_bodies):
        raise ValueError('Multiple objects resolve to the same body')
    return {body: (0., 0., -9.81 if key == 'container' else -.981, 0., 0., 0.)
            for key, body in object_bodies.items()}


class SimpleForceBridge:
    """Owns no Model, State or Control; callback is registered before finalize."""
    def __init__(self, manager, object_bodies):
        import warp as wp
        self.vectors = object_force_vectors(object_bodies)
        # Scalar launch arguments are capture-safe and do not duplicate state.
        @wp.kernel
        def add_force(body: int, z: float, forces: wp.array(dtype=wp.spatial_vector)):
            forces[body] = forces[body] + wp.spatial_vector(0., 0., z, 0., 0., 0.)
        self._kernel = add_force
        manager.register_state_force_callback(self.apply)

    def apply(self, state):
        import warp as wp
        for body, vector in self.vectors.items():
            wp.launch(self._kernel, dim=1, inputs=[body, vector[2], state.body_f], device=state.body_f.device)
