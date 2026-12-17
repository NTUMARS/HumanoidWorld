"""Rigid snapshot rendering through OVRTX without a Newton model or solver.

The physics owner supplies a composed USD stage and ordered body paths once.
Only visual transforms and independent camera products live in this process.
Uses the renderer-owned OVRTX scene API without constructing a SimulationContext.
"""
import os
from contextlib import contextmanager
from pathlib import Path

from .stage_dump import render_stage_dump_dir

import numpy as np


@contextmanager
def snapshot_renderer(task, scene, output, descriptor=None):
    if descriptor is not None and task['cameras']['renderer'] == 'ovrtx':
        renderer = VisualSnapshotRenderer(task, descriptor, output)
        try:
            yield renderer
        finally:
            renderer.close()
    else:
        from humanoid_newton.runtime.project_scene import project_simulation
        with project_simulation(task, scene, output, render=True) as (sim, cameras):
            yield LegacySnapshotRenderer(sim, cameras, task)


class LegacySnapshotRenderer:
    """Compatibility path for lightweight backends and explicit A/B tests."""
    solver_initialized = True

    def __init__(self, sim, cameras, task):
        self.sim, self.cameras, self.task = sim, cameras, task
        model = sim.physics_manager.get_model()
        self.labels = list(model.body_label)
        self.joint_layout = dict(labels=list(model.joint_label),
            q_start=model.joint_q_start.numpy().tolist(), qd_start=model.joint_qd_start.numpy().tolist(),
            convention='Native Newton generalized coordinates and velocities; floating quaternion xyzw')
        self.camera_paths = dict.fromkeys(cameras)

    @property
    def physics_steps(self):
        return self.sim.get_physics_step_count()

    def render(self, body_q, camera_poses):
        self.sim.physics_manager.get_state_0().body_q.assign(body_q)
        self.sim.render_context.reset_scene_state_cadence()
        for name, camera in self.cameras.items():
            pose = camera_poses[name]
            camera.set_world_poses(np.array([pose[:3]], dtype=np.float32),
                                  np.array([pose[3:]], dtype=np.float32), convention='opengl')
        if self.task['cameras']['renderer'] == 'ovrtx':
            self.sim.render()
        images = {}
        for name, camera in self.cameras.items():
            camera.update(1. / self.task['cameras']['fps'], force_recompute=True)
            images[name] = camera.data.output['rgb'].warp.numpy()[0, :, :, :3].copy()
        return images


def describe_visual_scene(sim, binary_dir=None):
    """With `binary_dir` the flattened stage is written there as crate (.usdc) and passed by path: the eai scenes
    export ~0.9 GB of USDA text, and each text export or parse takes 7-9 s. The directory must outlive the renderer."""
    model = sim.physics_manager.get_model()
    if binary_dir is None:
        scene = dict(usd=sim.stage.ExportToString())
    else:
        path = Path(binary_dir, 'visual_scene.usdc')
        sim.stage.Flatten().Export(str(path))
        scene = dict(usd_file=str(path))
    return dict(**scene, body_labels=list(model.body_label),
                joint_layout=dict(labels=list(model.joint_label),
                    q_start=model.joint_q_start.numpy().tolist(),
                    qd_start=model.joint_qd_start.numpy().tolist(),
                    convention='Native Newton generalized coordinates and velocities; floating quaternion xyzw'))


def pose_matrices(poses, scales=None):
    """World metre/xyzw poses to USD row-vector matrices, preserving visual scale."""
    from scipy.spatial.transform import Rotation
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7 or not np.isfinite(poses).all():
        raise ValueError('Expected finite [N,7] visual poses')
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-3):
        raise ValueError('Visual pose quaternion is not normalized')
    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    matrices[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix().transpose(0, 2, 1)
    if scales is not None:
        matrices[:, :3, :3] *= np.asarray(scales)[:, :, None]
    matrices[:, 3, :3] = poses[:, :3]
    return matrices


class VisualSnapshotRenderer:
    solver_initialized = False
    physics_steps = 0
    def __init__(self, task, descriptor, output):
        from pxr import Gf, Sdf, Usd, UsdGeom
        from isaaclab.sim.utils.stage import use_stage
        from isaaclab_ov.renderers.ovrtx_usd import build_render_product_as_string
        from isaaclab_ov.renderers.ovrtx_usd import create_scene_partition_attributes, export_stage_to_string
        from ovrtx import Renderer, RendererConfig, Semantic, PrimMode, TextureStreamingMode
        from .camera_spawns import camera_spawns
        self.renderer = None
        self.bindings = []
        self.task = task
        self.labels = descriptor['body_labels']
        self.joint_layout = descriptor['joint_layout']
        binary = 'usd_file' in descriptor  # crate stage from describe_visual_scene(sim, binary_dir); no text passes
        if binary:
            stage = Usd.Stage.Open(descriptor['usd_file'])
        else:
            stage = Usd.Stage.CreateInMemory()
            if not stage.GetRootLayer().ImportFromString(descriptor['usd']):
                raise ValueError('Invalid visual scene descriptor')
        if len(set(self.labels)) != len(self.labels) or not self.labels:
            raise ValueError('Invalid visual body layout')
        cache = UsdGeom.XformCache()
        self.scales = []
        for path in self.labels:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Xformable):
                raise ValueError(f'Missing visual body: {path}')
            self.scales.append(tuple(Gf.Transform(cache.GetLocalToWorldTransform(prim)).GetScale()))
        self.camera_paths = {}
        with use_stage(stage):
            for name, spawn in camera_spawns(task).items():
                path = '/World/envs/env_0/' + ('camera' if name == 'third_person' else name)
                # Camera normally derives this aperture from the requested aspect ratio.
                spawn.vertical_aperture = spawn.horizontal_aperture * task['cameras']['height'] / task['cameras']['width']
                spawn.func(path, spawn)
                self.camera_paths[name] = path
        create_scene_partition_attributes(stage, 1)
        if binary:
            authored = Usd.Stage.Open(stage.Flatten())  # what export_stage_to_string writes for one env, in memory
        else:
            source = export_stage_to_string(stage, 1, source_paths=(), keep_env_roots=True)
        self.products = {}
        for i, (name, path) in enumerate(self.camera_paths.items()):
            snippet, product = build_render_product_as_string(width=task['cameras']['width'],
                height=task['cameras']['height'], num_envs=1, data_types=['rgb'],
                camera_rel_path=path.rsplit('/', 1)[1], device_id=0)
            scope = 'Render' if i == 0 else f'RenderExtra{i-1}'
            snippet = snippet.replace('def Scope "Render"', f'def Scope "{scope}"').replace('/Render/', f'/{scope}/')
            if binary:
                piece = Usd.Stage.CreateInMemory()
                if not (piece.GetRootLayer().ImportFromString('#usda 1.0\n' + snippet)
                        and Sdf.CopySpec(piece.GetRootLayer(), f'/{scope}', authored.GetRootLayer(), f'/{scope}')):
                    raise ValueError('Invalid visual render products')
            else:
                source += '\n' + snippet
            self.products[name] = product.replace('/Render/', f'/{scope}/')
        if not binary:
            authored = Usd.Stage.CreateInMemory()
            if not authored.GetRootLayer().ImportFromString(source):
                raise ValueError('Invalid visual render products')
        for product in self.products.values():
            authored.GetPrimAtPath(product).CreateAttribute('omni:rtx:rtpt:spp', Sdf.ValueTypeNames.Int).Set(task['cameras']['samples_per_pixel'])
        if task['cameras'].get('splat_render_profile', False):
            from .splat_render import apply_splat_render_profile
            apply_splat_render_profile(authored, self.products.values())
        dump = render_stage_dump_dir(output)
        if binary:
            stage_file = Path(descriptor['usd_file']).with_name('ovrtx_renderer_stage.usdc')
            authored.GetRootLayer().Export(str(stage_file))
            if dump is not None:
                Path(dump, 'ovrtx_renderer_stage.usda').write_text(authored.GetRootLayer().ExportToString())
        else:
            source = authored.GetRootLayer().ExportToString()
            if dump is not None:
                Path(dump, 'ovrtx_renderer_stage.usda').write_text(source)
        setting = os.environ.get('ISAAC_LAB_OVRTX_READ_GPU_TRANSFORMS', '0')
        if setting not in ('0', '1'):
            raise ValueError('ISAAC_LAB_OVRTX_READ_GPU_TRANSFORMS must be 0 or 1')
        try:
            self.renderer = Renderer(RendererConfig(log_level='warning', log_file_path=str(Path(output, 'ovrtx.log')),
                read_gpu_transforms=setting == '1', keep_system_alive=True, suppress_deprecation_warnings=True,
                texture_streaming_mode=TextureStreamingMode.SYNCHRONOUS))
            if binary:
                self.renderer.open_usd(str(stage_file))
            else:
                self.renderer.open_usd_from_string(source)
            for paths in (self.labels, list(self.camera_paths.values())):
                self.renderer.write_attribute(paths, 'omni:resetXformStack', np.ones(len(paths), dtype=np.bool_))
                binding = self.renderer.bind_attribute(paths, 'omni:xform', semantic=Semantic.XFORM_MAT4x4,
                                                       prim_mode=PrimMode.EXISTING_ONLY)
                if binding is None:
                    raise RuntimeError('Visual transform binding failed')
                self.bindings.append(binding)
            actual = np.from_dlpack(self.renderer.read_attribute('omni:rtx:rtpt:spp', list(self.products.values())))
            if not np.all(actual == task['cameras']['samples_per_pixel']):
                raise RuntimeError('Visual-only SPP readback mismatch')
        except BaseException:
            self.close()
            raise

    def render(self, body_q, camera_poses):
        from humanoid_newton.rendering.render_vars import render_var
        import warp as wp
        from ovrtx import Device
        if len(body_q) != len(self.labels) or set(camera_poses) != set(self.camera_paths):
            raise ValueError('Snapshot body/camera layout mismatch')
        self.bindings[0].write(pose_matrices(body_q, self.scales))
        self.bindings[1].write(pose_matrices([camera_poses[name] for name in self.camera_paths]))
        batch = self.renderer.step(render_products=set(self.products.values()), delta_time=1. / self.task['cameras']['fps'])
        images = {}
        for name, product in self.products.items():
            frame = batch[product].frames[0]
            with render_var(frame, 'LdrColor').map(device=Device.CUDA, sync_stream=0) as mapping:
                mapping.wait()
                pixels = wp.from_dlpack(mapping).numpy()
                if pixels.dtype == np.uint32:
                    pixels = pixels.view(np.uint8).reshape(*pixels.shape, 4)
                expected = (self.task['cameras']['height'], self.task['cameras']['width'])
                if pixels.shape[:2] != expected or pixels.dtype != np.uint8:
                    raise RuntimeError(f'Unexpected visual RGB layout: {pixels.shape}, {pixels.dtype}')
                images[name] = pixels[:, :, :3].copy()
        return images

    def close(self):
        for binding in self.bindings:
            binding.unbind()
        self.bindings.clear()
        if self.renderer is not None:
            self.renderer.destroy()
            self.renderer = None
