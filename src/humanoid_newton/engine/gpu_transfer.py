"""Small explicit GPU/host boundaries for the CPU DDS controller.

No physics or control law lives here. Buffers remain owned by Newton; writes
touch only selected motor slots, so unrelated actuators cannot be overwritten.
"""
import numpy as np
import warp as wp


@wp.kernel
def _gather(source: wp.array(dtype=float), indices: wp.array(dtype=int),
            output: wp.array(dtype=float), offset: int):
    i = wp.tid()
    output[offset + i] = source[indices[i]]


@wp.kernel
def _scatter(values: wp.array(dtype=float), indices: wp.array(dtype=int),
             output: wp.array(dtype=float)):
    i = wp.tid()
    output[indices[i]] = values[i]


class SelectedReadback:
    """Gather requested scalar components on GPU, then do one small readback.

    Selection maps field names to scalar indices (vectors/matrices flattened).
    A private graph batches the gather launches, not the simulation or DDS.
    """
    def __init__(self, data, selection):
        self.data = data
        self.sources = {name: getattr(data, name).view(wp.float32).flatten()
                        for name in selection}
        self.device = next(iter(self.sources.values())).device
        self.indices, self.slices = {}, {}
        size = 0
        for name, selected in selection.items():
            indices = np.asarray(selected, dtype=np.int32)
            source = self.sources[name]
            if source.device != self.device or np.any(indices < 0) or np.any(indices >= source.size):
                raise ValueError(f'Invalid Sonic GPU read selection: {name}')
            self.indices[name] = wp.array(indices, dtype=wp.int32, device=self.device)
            self.slices[name] = slice(size, size + len(indices))
            size += len(indices)
        self.output = wp.empty(size, dtype=wp.float32, device=self.device)
        self._launch()  # Compile before capture; only scratch output is modified.
        with wp.ScopedCapture(device=self.device) as capture:
            self._launch()
        self.graph = capture.graph

    def _launch(self):
        for name, source in self.sources.items():
            wp.launch(_gather, dim=self.indices[name].size,
                      inputs=[source, self.indices[name], self.output, self.slices[name].start],
                      device=self.device)

    def read(self):
        for name, source in self.sources.items():
            if getattr(self.data, name).ptr != source.ptr:
                raise RuntimeError('Sonic solver buffers changed; recreate the state view')
        wp.capture_launch(self.graph)
        host = self.output.numpy()
        return {name: host[region] for name, region in self.slices.items()}


class IndexedControlWriter:
    """Upload just motor values; never read the full control buffer to CPU."""
    def __init__(self, ctrl, slots):
        indices = np.asarray(slots, dtype=np.int32)
        if len(set(indices.tolist())) != len(indices) or np.any(indices < 0) or np.any(indices >= ctrl.size):
            raise ValueError('Invalid or duplicate Sonic control slots')
        self.ctrl = ctrl
        self.indices = wp.array(indices, dtype=wp.int32, device=ctrl.device)
        self.values = wp.empty(len(indices), dtype=wp.float32, device=ctrl.device)

    def write(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (self.values.size,) or not np.isfinite(values).all():
            raise ValueError('Invalid Sonic control upload')
        self.values.assign(values)
        wp.launch(_scatter, dim=self.values.size,
                  inputs=[self.values, self.indices, self.ctrl], device=self.ctrl.device)
