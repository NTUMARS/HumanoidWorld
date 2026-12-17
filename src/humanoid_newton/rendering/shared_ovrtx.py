"""Reusable independent camera products on one OVRTX instance for the locked Lab version.

Uses the official OVRTX step(render_products={...}) API and Isaac Lab's USD
product builder, camera transforms, Newton bindings and frame extraction.
Scope: one environment, RGB, legacy (non-ovstage) path; not a general Lab patch.
"""
import numpy as np
from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
from isaaclab_ov.renderers.ovrtx_usd import build_render_product_as_string
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab.utils.configclass import configclass
from isaaclab.sim import SimulationContext
from ovrtx import BindingFlag, DataAccess, Semantic, PrimMode


class SharedCameraOVRTX(OVRTXRenderer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._camera_products = {}
        self._batch_generation = None
        self._batch = None
        self.batch_steps = 0
        self._soft_volume_skins = []
        self._soft_volume_points_binding = None
        self._soft_volume_normals_binding = None
        self._soft_volume_generation = None

    def _setup_deformable_bindings_legacy(self, num_envs):
        super()._setup_deformable_bindings_legacy(num_envs)
        self._setup_soft_volume_bindings()

    def _setup_soft_volume_bindings(self):
        from humanoid_newton.rendering.soft_volume_skin import SoftVolumeSkin

        self._close_soft_volume_bindings()
        context = SimulationContext.instance()
        manager = getattr(context, 'physics_manager', None)
        model = manager.get_model() if manager is not None else None
        volumes = getattr(model, 'soft_volumes', ())
        self._soft_volume_skins = [SoftVolumeSkin(volume, self._device) for volume in volumes
                                   if volume.visual_binding is not None]
        if not self._soft_volume_skins:
            return
        paths = [skin.prim_path for skin in self._soft_volume_skins]
        self._renderer.write_attribute(prim_paths=paths, attribute_name='omni:resetXformStack',
            tensor=np.full(len(paths), True, dtype=np.bool_), prim_mode=PrimMode.MUST_EXIST)
        self._renderer.write_attribute(prim_paths=paths, attribute_name='omni:xform',
            tensor=np.tile(np.eye(4, dtype=np.float64), (len(paths), 1, 1)),
            semantic=Semantic.XFORM_MAT4x4, prim_mode=PrimMode.MUST_EXIST)
        for field, attribute in (('_soft_volume_points_binding', 'points'),
                                 ('_soft_volume_normals_binding', 'normals')):
            binding = self._renderer.bind_array_attribute(prim_paths=paths, attribute_name=attribute,
                dtype=np.float32, shape=(3,), prim_mode=PrimMode.MUST_EXIST, flags=BindingFlag.OPTIMIZE)
            if binding is None:
                self._close_soft_volume_bindings()
                raise RuntimeError(f'Cannot bind tetrahedral visual {attribute}')
            setattr(self, field, binding)

    def _update_geometries_legacy(self):
        super()._update_geometries_legacy()
        self._update_soft_volume_bindings()

    def _update_soft_volume_bindings(self):
        import warp as wp

        if not self._soft_volume_skins:
            return
        context = SimulationContext.instance()
        generation = context.render_generation
        if generation == self._soft_volume_generation:
            return
        # Read the active child manager rather than NewtonManager's base-class singleton fields.
        state = context.physics_manager.get_state()
        for skin in self._soft_volume_skins:
            skin.update(state)
        access = dict(data_access=DataAccess.ASYNC)
        if wp.get_device(self._device).is_cuda:
            access['cuda_stream'] = wp.get_stream(self._device).cuda_stream
        self._soft_volume_points_binding.write([skin.points for skin in self._soft_volume_skins], **access)
        self._soft_volume_normals_binding.write([skin.normals for skin in self._soft_volume_skins], **access)
        self._soft_volume_generation = generation

    def _close_soft_volume_bindings(self):
        errors = []
        for field in ('_soft_volume_points_binding', '_soft_volume_normals_binding'):
            binding = getattr(self, field, None)
            if binding is not None:
                try:
                    binding.unbind()
                except Exception as error:
                    errors.append(error)
            setattr(self, field, None)
        self._soft_volume_skins = []
        self._soft_volume_generation = None
        if errors:
            raise RuntimeError('Failed to release tetrahedral display bindings') from errors[0]

    def _initialize_from_spec_legacy(self, spec):
        if spec.num_instances != 1 or spec.cfg.data_types != ['rgb'] or spec.cfg.isp_cfg is not None:
            raise ValueError('Shared camera adapter currently supports one environment, RGB, no ISP')
        first = spec.camera_path_relative_to_env_0
        if first not in self.cfg.camera_paths:
            raise ValueError(f'Unregistered camera {first}')
        extra_paths = [p for p in self.cfg.camera_paths if p != first]
        extra_products = {}
        for i, path in enumerate(extra_paths):
            snippet, product = build_render_product_as_string(
                width=spec.cfg.width, height=spec.cfg.height, num_envs=1,
                data_types=['rgb'], camera_rel_path=path, device_id=0)
            # Each product and its AOVs need a unique USD namespace.
            scope = f'RenderExtra{i}'
            snippet = snippet.replace('def Scope "Render"', f'def Scope "{scope}"').replace('/Render/', f'/{scope}/')
            self._exported_usd_string += '\n' + snippet
            extra_products[path] = product.replace('/Render/', f'/{scope}/')
        # Author settings before ingestion: runtime writes to absent settings
        # attributes are not retained by the pinned legacy OVRTX backend.
        from pxr import Usd, Sdf
        open_scene = self._renderer.open_usd_from_string
        def open_with_samples(source):
            stage = Usd.Stage.CreateInMemory()
            if not stage.GetRootLayer().ImportFromString(source):
                raise RuntimeError('Cannot parse camera render products')
            for prim in stage.Traverse():
                if prim.GetTypeName() == 'RenderProduct':
                    prim.CreateAttribute('omni:rtx:rtpt:spp', Sdf.ValueTypeNames.Int).Set(self.cfg.samples_per_pixel)
            authored = stage.GetRootLayer().ExportToString()
            if self.cfg.temp_usd_dir is not None:
                from pathlib import Path
                (Path(self.cfg.temp_usd_dir) / 'ovrtx_renderer_stage.usda').write_text(authored)
            return open_scene(authored)
        self._renderer.open_usd_from_string = open_with_samples
        try:
            super()._initialize_from_spec_legacy(spec)  # Opens the scene exactly once.
        finally:
            self._renderer.open_usd_from_string = open_scene
        self._camera_products[first] = (self._render_product_paths[0], self._camera_xform_binding)
        for path, product in extra_products.items():
            full_path = '/World/envs/env_0/' + path
            binding = self._renderer.bind_attribute(prim_paths=[full_path], attribute_name='omni:xform',
                semantic=Semantic.XFORM_MAT4x4, prim_mode=PrimMode.EXISTING_ONLY)
            if binding is None:
                raise RuntimeError(f'Cannot bind camera {full_path}')
            self._renderer.write_attribute(prim_paths=[full_path], attribute_name='omni:resetXformStack',
                tensor=np.array([True], dtype=np.bool_))
            self._camera_products[path] = (product, binding)
            self._render_product_paths.append(product)
        values = self._renderer.read_attribute('omni:rtx:rtpt:spp', list(self._render_product_paths))
        actual = np.from_dlpack(values).copy()
        if not np.all(actual == self.cfg.samples_per_pixel):
            raise RuntimeError(f'OVRTX SPP readback mismatch: {actual.tolist()}')
        print(f'[OVRTX] RTPT SPP verified per camera: {actual.tolist()}', flush=True)

    def create_render_data(self, spec):
        if self._use_ovstage:
            raise ValueError('Shared camera adapter has not been validated with ovstage')
        if spec.num_instances != 1 or spec.cfg.data_types != ['rgb'] or spec.cfg.isp_cfg is not None:
            raise ValueError('Shared camera adapter currently supports one environment, RGB, no ISP')
        data = super().create_render_data(spec)
        data.spec = spec
        return data

    def _update_camera_legacy(self, render_data, positions, orientations, intrinsics):
        path = render_data.spec.camera_path_relative_to_env_0
        previous = self._camera_xform_binding
        try:
            self._camera_xform_binding = self._camera_products[path][1]
            super()._update_camera_legacy(render_data, positions, orientations, intrinsics)
        finally:
            self._camera_xform_binding = previous

    def _render_legacy(self, render_data):
        generation = SimulationContext.instance().render_generation
        if generation != self._batch_generation:
            # Official multi-product API: both persistent cameras, one renderer step.
            self._batch = self._renderer.step(render_products=set(self._render_product_paths),
                                             delta_time=1. / self.cfg.camera_fps)
            self._batch_generation = generation
            self.batch_steps += 1
        product = self._camera_products[render_data.spec.camera_path_relative_to_env_0][0]
        if product not in self._batch or not self._batch[product].frames:
            raise RuntimeError(f'OVRTX did not return {product}')
        self._process_render_frame(render_data, self._batch[product].frames[0], render_data.warp_buffers)

    def _close_legacy(self):
        try:
            self._close_soft_volume_bindings()
        finally:
            try:
                for _, binding in self._camera_products.values():
                    if binding is not self._camera_xform_binding:
                        binding.unbind()
            finally:
                self._camera_products.clear()
                self._batch = None
                super()._close_legacy()


@configclass
class SharedCameraOVRTXCfg(OVRTXRendererCfg):
    class_type: type = SharedCameraOVRTX
    camera_paths: tuple[str, ...] = ('camera', 'head_camera')
    camera_fps: float = 30.
    samples_per_pixel: int = 1
