"""Fixed-storage Warp reduction: no native scratch allocation during capture."""
import warp as wp


@wp.kernel
def reduce_vec4_tile(values: wp.array[wp.vec4], result: wp.array[wp.vec4]):
    block = wp.tid()
    values_tile = wp.tile_load(values, shape=256, offset=block * 256)
    total = wp.tile_reduce(wp.add, values_tile)
    wp.tile_store(result, total, offset=block)


class Vec4Reduction:
    """Hierarchical sum with all intermediate buffers owned by the solver."""
    def __init__(self, count, device):
        if count <= 0:
            raise ValueError('A nonempty reduction is required')
        self.count = count
        self.levels = []
        while True:
            count = (count + 255) // 256
            self.levels.append(wp.zeros(count, dtype=wp.vec4, device=device))
            if count == 1:
                break
        self.output = self.levels[-1]

    def __call__(self, values):
        if values.shape != (self.count,) or values.dtype != wp.vec4 or values.device != self.output.device:
            raise ValueError('Reduction input layout changed')
        for level in self.levels:
            wp.launch_tiled(reduce_vec4_tile, dim=level.size, inputs=[values, level],
                            block_dim=256, device=level.device)
            values = level
        return self.output
