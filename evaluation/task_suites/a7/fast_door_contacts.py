"""Read A7 door contact body IDs from the same native buffers in one GPU transfer."""
import numpy as np
import warp as wp


@wp.kernel
def door_contacts(
    nacon: wp.array[wp.int32],
    geom: wp.array[wp.vec2i],
    world: wp.array[wp.int32],
    to_shape: wp.array2d[wp.int32],
    shape_body: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
    door_body: int,
    result: wp.array[wp.int32],
):
    i = wp.tid()
    if i == 0:
        result[0] = nacon[0]
        result[1] = overflow[0]
    if i >= nacon[0]:
        return
    if world[i] < 0 or world[i] >= to_shape.shape[0]:
        wp.atomic_max(result, 2, 1)
        return
    g = geom[i]
    if g[0] < 0 or g[1] < 0 or g[0] >= to_shape.shape[1] or g[1] >= to_shape.shape[1]:
        wp.atomic_max(result, 2, 1)
        return
    a = to_shape[world[i], g[0]]
    b = to_shape[world[i], g[1]]
    if a < 0 or b < 0 or a >= shape_body.shape[0] or b >= shape_body.shape[0]:
        wp.atomic_max(result, 2, 1)
        return
    body_a = shape_body[a]
    body_b = shape_body[b]
    if body_a == door_body:
        wp.atomic_max(result, body_b + 4, 1)
    if body_b == door_body:
        wp.atomic_max(result, body_a + 4, 1)


class DoorContactReader:
    def __init__(self, scene, door_body):
        manager = scene.manager
        solver = manager._solver
        self.data = solver.mjw_data
        self.model = manager.get_model()
        if solver.use_mujoco_cpu or self.data.overflow.shape != (1,):
            raise ValueError('The fast door reader requires a single GPU simulation world')
        self.capacity = self.data.naconmax
        self.result = wp.zeros(self.model.body_count + 4, dtype=wp.int32, device=self.model.device)
        self.inputs = [self.data.nacon, self.data.contact.geom, self.data.contact.worldid,
                       solver.mjc_geom_to_newton_shape, self.model.shape_body, self.data.overflow,
                       door_body]

    def read(self):
        self.result.zero_()
        wp.launch(door_contacts, dim=self.capacity, inputs=self.inputs, outputs=[self.result],
                  device=self.model.device)
        received = self.result.numpy()
        if not 0 <= received[0] <= self.capacity or received[1] != 0 or received[2] != 0:
            raise ValueError(f'Invalid native contacts: {received[:3].tolist()}, capacity {self.capacity}')
        return set(np.flatnonzero(received[3:]) - 1)
