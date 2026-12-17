"""Live head (ego_view) and chest D455 frames of a running episode whose scene has v2 garments
(engine/home_soft/garment.py: task a4), for a camera-conditioned policy (a4_policy_eval.py).

rigid_live_cameras.LiveCameras (the stage of rendering.episode_render.build_stage at the first frame; robot links,
scene bodies and the two cameras through OVRTX transform bindings; the project splat profile) plus each garment as
the offline renderer draws a recorded one (rendering/garment_display.author_garments: one Loop subdivision of the
physics mesh, the tinted linen texture, the stand's rigid scan splats of that garment hidden). Here the display mesh
is authored once from the first frame's particles and its points and vertex normals are written every frame from
the live particles (``frame['particle_q']``), through the renderer's array attributes (as b8_policy_eval.py and
eai_robot_camera_live_mesh.py write a deforming mesh).

The init dict of LiveCameraProcess gets ``first['garments']``: ``garment_frames(scene)`` at the first frame.
"""
import numpy as np

from rigid_live_cameras import LiveCameras


def garment_frames(scene) -> dict:
    """The scene's garments at this moment in garment_display's recorded-states layout (one frame)."""
    solver = scene.garments
    garments = solver.garments
    out = dict(names=np.array([g.name for g in garments]), stands=np.array([g.stand for g in garments]),
               sources=np.array([g.source for g in garments]),
               ranges=np.array([[g.start, g.stop] for g in garments], np.int32),
               positions=np.asarray(scene.host('particle_q'), np.float32)[None].copy())
    out.update({f'faces{k}': np.asarray(g.faces, np.int32) for k, g in enumerate(garments)})
    return out


class GarmentLiveCameras(LiveCameras):

    def setup_stage(self, stage, first):
        from pxr import Usd
        from humanoid_newton.rendering.garment_display import author_garments, loop_subdivision
        states = first['garments']
        record = author_garments(stage, states, [0])
        self.garment_paths, self.garment_maps = [], []
        for k, (name, (a, b)) in enumerate(zip(states['names'], states['ranges'])):
            path = f'/World/Garments/{name}'
            mesh = stage.GetPrimAtPath(path)
            for attribute in ('points', 'normals'):  # one default value, written live (no time samples)
                attr = mesh.GetAttribute(attribute)
                value = attr.Get(Usd.TimeCode(0))
                attr.Clear()
                attr.Set(value)
            W, faces = loop_subdivision(np.asarray(states[f'faces{k}'], np.int32), int(b) - int(a))
            self.garment_paths.append(path)
            self.garment_maps.append((int(a), int(b), W, faces))
        stage.GetRootLayer().Save()
        self.garment_record, self._garment_frame = record, None

    def _write(self, frame):
        super()._write(frame)
        if frame.get('particle_q') is None:
            return
        if self._garment_frame != frame.get('index'):
            from humanoid_newton.rendering.garment_display import vertex_normals
            q = np.asarray(frame['particle_q'], float)
            points, normals = [], []
            for a, b, W, faces in self.garment_maps:
                x = np.asarray(W @ q[a:b])
                points.append(x.astype(np.float32))
                normals.append(vertex_normals(x, faces).astype(np.float32))
            self._garment_arrays, self._garment_frame = (points, normals), frame.get('index')
        points, normals = self._garment_arrays
        self.renderer.write_array_attribute(self.garment_paths, 'points', points)
        self.renderer.write_array_attribute(self.garment_paths, 'normals', normals)
