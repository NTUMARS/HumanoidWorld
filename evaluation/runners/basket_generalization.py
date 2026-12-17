"""Frozen A20 generalization cases, applied through the shared task and renderer."""
from copy import deepcopy
import tempfile
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from generalization_cases import case_appearance
from rigid_live_cameras import LiveCameras

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT/'configs/examples/basket_generalization_original60.json'


def cross_scene_lock_path():
    """Serialize large scans on the same GPU for both numeric and UUID queue assignments."""
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if re.fullmatch(r'[0-9]{1,4}', device):
        device = str(int(device))
    elif not re.fullmatch(r'GPU-[0-9a-fA-F-]+', device):
        device = ''
    suffix = f'_{device}' if device else ''
    return Path(tempfile.gettempdir()) / f'hb_a20_cross_scene_gpu{suffix}.lock'


def case_seed(case):
    return case['scene_seed'] if 'scene_seed' in case else case['policy_seed']


def inference_base(case, default):
    return default if 'scene_seed' in case else case['policy_seed']


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Generalization:
    def __init__(self, name, seed, plan_path=None):
        self.plan_path = Path(plan_path) if plan_path else PLAN
        self.plan = json.loads(self.plan_path.read_text())
        case_id = name.rsplit('/', 1)[-1]
        case = next((c for c in self.plan['cases'] if c['id'] == case_id), None)
        if case is None:
            raise ValueError(f'No prepared initial scene for {case_id} in {self.plan_path}')
        self.case = deepcopy(case)
        if seed is not None and case_seed(self.case) != seed:
            raise ValueError('The scene seed must match the frozen case manifest')
        self.locked_start = None
        self.input_notices = []
        if 'locked_starts' in self.plan:
            from basket_scene_lock import case_start, verify_inputs
            self.input_notices = verify_inputs(self.plan)
            self.locked_start = case_start(self.plan, self.case)
        if self.case['condition'] == 'cross_scene':
            # Scan collision meshes are large: serialize these cases even if both queue
            # workers pass the free-memory gate before either allocates its renderer.
            import fcntl
            self.scene_lock = cross_scene_lock_path().open('a+')
            fcntl.flock(self.scene_lock, fcntl.LOCK_EX)
        self.source = ROOT/self.plan['base_state']
        self.frame = json.loads(next((self.source/'frames.jsonl').open()))
        self.state = json.loads(next((self.source/'states.jsonl').open()))
        self.metadata = json.loads((self.source/'metadata.json').read_text())
        self.spec = case_appearance(self.plan, self.case)

    def configure(self, config):
        if self.locked_start is not None:
            return deepcopy(self.plan['locked_task_config'])
        config = deepcopy(config)
        if self.case['condition'] == 'distractors':
            config['layout']['add_fixed_objects'].extend(deepcopy(self.spec['fixed_objects']))
        if self.case['condition'] == 'object_geometry':
            adapter = ROOT/self.case['adapter_usd']
            if digest(adapter) != self.case['sha256']:
                raise ValueError('Frozen geometry adapter changed')
            basket = next(obj for obj in config['layout']['add_instances'] if obj['name'] == 'basket')
            basket['adapter_usd'] = self.case['adapter_usd']
        return config

    def run_options(self):
        if self.locked_start is not None:
            from basket_scene_lock import case_definition
            return dict(scene_definition=case_definition(self.plan, self.case), profile=self.plan['locked_profile']['id'])
        if self.case['condition'] == 'cross_scene':
            path = self.plan_path.parent/self.plan['scene_definitions'][self.case['scene']]
            return dict(scene_definition=json.loads(path.read_text()))
        return {}

    def restore(self, env, report):
        """Restore by native joint labels, including passive hands and all articulated fixtures."""
        scene = env.scene
        q = scene.host('joint_q').copy()
        # The registered robot precedes the task objects in both compiled scenes.
        # Verify names rather than silently relying on a task-local ordering.
        original_labels = self.metadata.get('joint_labels')
        if original_labels is not None and list(original_labels[:54]) != list(scene.joint_labels[:54]):
            raise ValueError('Registered robot joint ordering changed since the approved snapshot')
        if self.locked_start is not None:
            if scene.profile != self.plan['locked_profile']:
                raise ValueError('Resolved physics profile differs from the locked initial scene')
            q[:60] = self.locked_start['robot_joint_q']
            for label, coordinate in self.locked_start['articulation_q'].items():
                q[scene.joint_q_index(label)] = coordinate
        else:
            q[:60] = self.frame['joint_q_full'][:60]
            if self.case['condition'] == 'initial_posture':
                poses = json.loads((self.plan_path.parent/self.plan['postures_file']).read_text())['poses']
                pose = next(p for p in poses if p['id'] == self.case['source_pose_id'])
                native = np.asarray(pose['mjcf_qpos'], np.float32)
                native[3:7] = native[[4, 5, 6, 3]]
                q[:60] = native
            elif self.case['condition'] == 'robot_position':
                q[:2] = self.case['absolute_xy_m']
        scene.write_joint_state(q)
        basket_label = next(n for n in scene.labels if n.endswith('/basket'))
        if self.locked_start is not None:
            basket = np.asarray(self.locked_start['basket_pose_xyz_xyzw'], float)
        else:
            source_bodies = dict(zip(self.metadata['body_labels'], self.state['body_q']))
            basket = np.asarray(source_bodies[basket_label], float).copy()
            if self.case['condition'] == 'basket_position':
                basket[:2] = self.case['absolute_xy_m']
                if 'basket_support_pose' in self.case:
                    support = self.case['basket_support_pose']
                    basket[2] = support['z_m']
                    basket[3:] = support['quat_xyzw']
        scene.set_free_body_pose(basket_label, basket[:3], basket[[6, 3, 4, 5]])
        env.robot.reseed(preserve_hands=True)
        if self.case['condition'] == 'initial_finger_configuration':
            # The warm-up observes open hands. The first policy observation should read the restored pose.
            env.robot._hand_state = None
        actual = scene.host('joint_q')[:60]
        if not np.allclose(actual, q[:60], atol=1e-6, rtol=0):
            raise ValueError('Initial robot pose was not preserved at the policy boundary')
        actual_basket = scene.body_q()[scene.body_index(basket_label)]
        if self.locked_start is not None:
            if not np.allclose(actual_basket, basket, atol=1e-6, rtol=0) or np.any(scene.host('joint_qd')):
                raise ValueError('Initial basket pose or velocities differ from the locked initial scene')
            actual_articulation = scene.articulation_q()
            expected_articulation = self.locked_start['articulation_q']
            if actual_articulation.keys() != expected_articulation.keys() or not np.allclose(
                [actual_articulation[label] for label in expected_articulation],
                list(expected_articulation.values()), atol=1e-6, rtol=0
            ):
                raise ValueError('Initial fixture coordinates differ from the locked initial scene')
        report['generalization'] = dict(case=self.case, condition=self.spec,
            plan_sha256=digest(self.plan_path), source=str(self.source.relative_to(ROOT)),
            source_frames_sha256=digest(self.source/'frames.jsonl'),
            source_model_sha256=digest(ROOT/self.metadata['robot_mjcf']),
            robot_joint_q=actual.tolist(), basket_body_pose=actual_basket.tolist(),
            zero_initial_velocities=True, camera_source='live_perturbed')
        if self.locked_start is not None:
            report['generalization']['articulation_q'] = actual_articulation
        if getattr(self, 'input_notices', None):
            report['generalization']['input_notices'] = self.input_notices

    def camera_options(self):
        return dict(case=self.case, spec=self.spec)


class GeneralizationCameras(LiveCameras):
    def __init__(self, directory, metadata, first, steps_per_frame=1, *, case, spec, colour_look_views=()):
        self.case, self.spec = case, spec
        super().__init__(directory, metadata, first, steps_per_frame, colour_look_views=colour_look_views)

    def setup_stage(self, stage, first):
        from pxr import UsdLux
        from humanoid_newton.rendering.scene_appearance import ALGORITHM, apply_scene_appearance

        condition, spec = self.case['condition'], self.spec
        evidence = dict(case=self.case, spec=spec)
        if condition in ('lighting', 'color', 'overexposure'):
            tint = np.asarray(UsdLux.BlackbodyTemperatureAsRgb(spec['temperature_k']), np.float32)
            neutral = np.asarray(UsdLux.BlackbodyTemperatureAsRgb(6500), np.float32)
            gain = spec['splat_brightness_gain']*(tint/neutral)**spec['splat_tint_strength']
            appearance = dict(schema_version=1, algorithm=ALGORITHM, preset=condition,
                              parameters=dict(light_intensity_scale=spec['intensity_scale'],
                                              light_temperature_k=spec['temperature_k'],
                                              scan_rgb_gain=gain.tolist(),
                                              camera_exposure_ev=spec.get('camera_exposure_ev')))
            evidence['appearance'] = apply_scene_appearance(stage, appearance, self.directory)
        elif condition == 'camera_pose':
            from scipy.spatial.transform import Rotation
            # Positive device pitch is downward about torso +Y. Keep imager positions fixed.
            for view, local in zip(('head', 'chest'), self.camera_local, strict=True):
                delta = Rotation.from_euler('y', spec[f'{view}_pitch_delta_deg'], degrees=True).as_matrix()
                local[:3, :3] = delta @ local[:3, :3]
            evidence['camera_local_matrices'] = [m.tolist() for m in self.camera_local]
        elif condition == 'floor_texture':
            evidence['floor'] = wood_floor(stage, spec)
        stage.GetRootLayer().Save()
        (self.directory/'generalization_visual.json').write_text(json.dumps(evidence, indent=2))

    def render(self, frame):
        images = super().render(frame)
        if self.case['condition'] == 'noise_blur':
            from scipy.ndimage import gaussian_filter
            for k, (view, pixels) in enumerate(images.items()):
                rng = np.random.default_rng([case_seed(self.case), frame['index'], k])
                blurred = gaussian_filter(pixels.astype(np.float32)/255., (self.spec['blur_sigma_px'], self.spec['blur_sigma_px'], 0))
                images[view] = np.rint(np.clip(blurred+rng.normal(0, self.spec['noise_std_uint8']/255., blurred.shape), 0, 1)*255).astype(np.uint8)
        if frame['index'] == 0:
            from PIL import Image
            for view, pixels in images.items():
                Image.fromarray(pixels).save(self.directory/f'initial_{view}.png')
        return images


def wood_floor(stage, spec):
    """Replace floor appearance only; physics stays in the original compiled scene."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    cache, masked = UsdGeom.XformCache(), 0
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'ParticleField3DGaussianSplat':
            continue
        positions = prim.GetAttribute('positions')
        if not positions:
            continue
        points = np.asarray(positions.Get())
        m = np.asarray(cache.GetLocalToWorldTransform(prim))
        world = points @ m[:3, :3] + m[3, :3]
        low, high = spec['splat_mask_z_m']
        mask = (world[:, 2] < high) & (world[:, 2] > low)
        opacity = prim.GetAttribute('opacities')
        if opacity and np.any(mask):
            values = np.asarray(opacity.Get()).copy()
            values[mask] = 0
            opacity.Set(Vt.FloatArray.FromNumpy(values))
            masked += int(mask.sum())
    path = '/GeneralizationFloor'
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(spec['points_m'])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr('none')
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(spec['uv'])
    material = UsdShade.Material.Define(stage, path+'/Material')
    shader = UsdShade.Shader.Define(stage, path+'/Material/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(spec['roughness'])
    texture = UsdShade.Shader.Define(stage, path+'/Material/Texture')
    texture.CreateIdAttr('UsdUVTexture')
    source = ROOT/spec['texture']
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(source)))
    texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    reader = UsdShade.Shader.Define(stage, path+'/Material/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), 'rgb')
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return dict(masked_splats=masked, texture=str(source), sha256=digest(source), physics_changed=False)


def historical_score(report, trace):
    """Historical 60 s score from final upward support and right-hand loads."""
    if report['stop_reason'] != 'policy budget elapsed':
        return dict(success=False, reached_cutoff=False)
    if not trace or not np.isclose(trace[-1]['time_s'], report['budget_s'] - .02):
        raise ValueError('Missing native final contact sample at the historical cutoff')
    final = trace[-1]
    reactions = {}
    for pair in final['basket_contact_pairs']:
        a, b = pair['shape_a'], pair['shape_b']
        basket_a, basket_b = '/objects/basket/' in a, '/objects/basket/' in b
        if basket_a != basket_b:
            shape, force = (b, pair['force_native'][2]) if basket_a else (a, -pair['force_native'][2])
            reactions[shape] = reactions.get(shape, 0.) + force
    top = '/basket_table/collision/top'
    tabletop = sum(force for shape, force in reactions.items() if shape.endswith(top))
    others = sum(force for shape, force in reactions.items() if not shape.endswith(top) and force > 0.)
    independent = tabletop > 0. and others == 0. and not final['loaded_right_hand_pairs']
    static = report['max_other_prop_displacement_m'] == 0.
    return dict(success=independent and static, reached_cutoff=True, independent_destination_support=independent,
                props_exactly_static=static, tabletop_n=tabletop, other_upward_n=others)
