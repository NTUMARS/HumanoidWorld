"""Compile an original restored SIMPLE Layout into the native Newton builder."""
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType


def unique_alias(aliases, name, target):
    if not name or name in aliases:
        raise ValueError(f'Missing or duplicate semantic name: {name!r}')
    aliases[name] = target


def source_ground_height(task):
    if task.robot.uid == 'g1_sonic':
        return 0.
    table = task.layout.scene.table
    minus = 0. if getattr(task, 'keep_ground_at_world_origin', False) else table.pose.position[2] + .5 * table.size[2]
    if hasattr(task.robot, 'z_offset'):
        minus += task.robot.z_offset - task.layout.robot.pose.position[2]
    return -float(minus)


def source_initial_joints(robot):
    """WholeBodyEEFController.set_initial_qpos uses child cfgs, not class zeros."""
    result = {}
    for part in ('left_leg', 'right_leg', 'waist', 'left_arm', 'right_arm', 'left_eef', 'right_eef'):
        cfg = getattr(robot.controller_cfg, part + '_cfg', None)
        if cfg is not None:
            for name, value in zip(cfg.joint_names, cfg.init_qpos, strict=True):
                unique_alias(result, name, float(value))
    if set(result) != set(robot.init_joint_states):
        raise ValueError('Controller initial qpos does not cover robot joints exactly')
    return result


def scene_fingerprint(task):
    """Model identity excluding authored actor poses; ground is a shape parameter."""
    import hashlib
    import json
    actors = {}
    for key, actor in task.layout.actors.items():
        asset = getattr(actor, 'asset', getattr(actor, 'robot', actor))
        fields = {name: getattr(asset, name) for name in
                  ('uid', 'label', 'mjcf_path', 'usd_path', 'size', 'collision_meshes_mujoco')
                  if hasattr(asset, name)}
        actors[key] = dict(type=type(actor).__name__, asset=fields)
    scene = task.layout.scene
    identity = dict(actors=actors, scene_visual_uri=f'{scene.data_dir}/{scene.name}.usd', ground=source_ground_height(task),
                    physics_dt=task.metadata['physics_dt'], initial_robot_joints=source_initial_joints(task.robot))
    encoded = json.dumps(identity, sort_keys=True, default=lambda value: value.tolist()
                         if hasattr(value, 'tolist') else str(value))
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass
class TaskSceneBindings:
    """Pre-finalize paths become immutable name/index maps in bind().

    object_bodies and object_names use Layout actor keys for Task info.
    object_labels preserves MujocoSimulator.obj_names semantic export order.
    body_aliases includes semantic names and hands.
    """
    scene_root: str = '/World/envs/env_0'
    index: object = None
    robot: object = None
    body_aliases: object = field(default_factory=dict)
    joint_aliases: object = field(default_factory=dict)
    object_bodies: object = field(default_factory=dict)
    object_names: tuple = ()
    object_labels: tuple = ()
    initial_state: object = None
    initial_control: object = None
    asset_manifest: dict = field(default_factory=dict)
    hssd: dict = field(default_factory=dict)
    fixed_visuals: list = field(default_factory=list)
    force_bridge: object = None


class TaskSceneCompiler:
    def __init__(self, sim, task, data_root, output):
        self.sim, self.task = sim, task
        self.data_root, self.output = Path(data_root), Path(output)
        self.bindings = TaskSceneBindings()
        self.scene = None
        self.assets = set()
        self.components = []
        self._object_labels = []
        self._object_paths = {}

    def _path(self, value):
        path = Path(value)
        path = path if path.is_absolute() else self.data_root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        self.assets.add(path)
        return str(path)

    def build(self):
        """Build exactly once, register forces, set native builder; never finalize."""
        import numpy as np
        import warp as wp
        from pxr import UsdGeom
        from simple.core.actor import RobotActor, ObjectActor, ArticulatedObjectActor
        from simple.assets.primitive import Primitive
        from simple.core.object import SemanticAnnotated
        from .scene_builder import AssetSceneBuilder, AssetBinding
        from .rendering import attach_fixed_visuals
        from .forces import SimpleForceBridge
        if self.scene is not None:
            raise RuntimeError('TaskSceneCompiler.build may only run once')
        self.output.mkdir(parents=True, exist_ok=True)
        self.scene = AssetSceneBuilder(self.sim.physics_manager, self.sim.stage, load_visual_shapes=True)
        b = self.scene.builder
        scene_root = self.bindings.scene_root
        UsdGeom.Xform.Define(self.sim.stage, scene_root)
        b.begin_world()
        object_bodies = {}
        for key, actor in self.task.layout.actors.items():
            if isinstance(actor, RobotActor):
                root, prefix = scene_root + '/g1', 'g1'
                asset = AssetBinding(key, 'mjcf', self._path(actor.robot.mjcf_path),
                                     self._path(actor.robot.usd_path), root, prefix,
                                     tuple(actor.robot.joint_names))
                start = b.body_count
                friction = native = None
                if actor.robot.uid == 'g1_sonic':
                    from .joint_friction import applied_joint_friction, joint_friction_application
                    from humanoid_newton.runtime.project_catalog import asset_file
                    profile_path = asset_file('robot:g1', 'motor_friction')
                    friction = applied_joint_friction(profile_path)
                    if joint_friction_application(profile_path) == 'mujoco_native':
                        native, friction = friction, None
                self.scene.add(asset, actor.pose.position, actor.pose.quaternion, joint_friction=friction,
                               native_joint_friction=native)
                self.bindings.robot = asset
                paths = b.body_label[start:]
                self.bindings.fixed_visuals = attach_fixed_visuals(self.sim.stage, paths, root)
                for path in paths:
                    unique_alias(self.bindings.body_aliases, path.rsplit('/', 1)[-1], path)
                self.components.append((key, asset.physics_uri, prefix, paths))
            elif isinstance(actor, ArticulatedObjectActor):
                mapping = {'articulate_base': 'base', 'link_5': None,
                           **{f'link_{i}': f'link_{i}' for i in range(5)}}
                asset = AssetBinding(key, 'mjcf', self._path(actor.asset.mjcf_path),
                                     self._path(actor.asset.usd_path), scene_root + '/articulated', 'articulated',
                                     tuple(f'articulate_joint_{i}' for i in range(5)))
                start = b.body_count
                self.scene.add(asset, actor.pose.position, actor.pose.quaternion,
                               body_visual_names=mapping, marker_bodies=('link_5',), source_inertias=True)
                paths = b.body_label[start:]
                # Names are explicit: no base -> link_5 heuristic.
                for source, visual in mapping.items():
                    path = next(p for p in paths if p.rsplit('/', 1)[-1] == (visual or source))
                    unique_alias(self.bindings.body_aliases, source, path)
                self.components.append((key, asset.physics_uri, 'articulated', paths))
            elif isinstance(actor, ObjectActor):
                label = actor.asset.label if isinstance(actor.asset, SemanticAnnotated) else actor.asset.uid
                root = f'{scene_root}/objects/{key}'
                unique_alias(self.bindings.body_aliases, label, root)
                self._object_labels.append(label)
                self._object_paths[key] = root
                object_bodies[key] = self._procedural(key, actor, root, dynamic=True)
            elif isinstance(actor, Primitive):
                root = f'{scene_root}/{key}'
                unique_alias(self.bindings.body_aliases, key, root)
                self._procedural(key, actor, root, dynamic=False)
            else:
                raise TypeError(f'Unsupported original Layout actor: {key}: {type(actor)}')
        b.end_world()
        ground = source_ground_height(self.task)
        cfg = b.ShapeConfig(mu=1., mu_torsional=.005, mu_rolling=.0001, gap=0., margin=0.)
        b.add_shape_plane(xform=wp.transform((0., 0., ground), wp.quat_identity()),
                          cfg=cfg, label=scene_root + '/ground', custom_attributes={
                              'mujoco:solref': wp.vec2(.02, 1.), 'mujoco:solref_mode': 1})
        UsdGeom.Xform.Define(self.sim.stage, scene_root + '/ground')
        scene = self.task.layout.scene
        hssd_uri = self._path(f'{scene.data_dir}/{scene.name}.usd')
        self.scene.add(AssetBinding('hssd', 'none', None, hssd_uri, scene_root + '/hssd', 'hssd'))
        self.bindings.hssd = dict(root_prim_path=scene_root + '/hssd', uri=hssd_uri,
            center_offset=list(scene.center_offset), center_orientation=list(scene.center_orientation),
            scale=scene.conf['scale'], config=scene.conf, physics_source='none',
            transform_owner='TaskCameras/native renderer setup')
        self.bindings.object_names = tuple(self._object_paths)
        self.bindings.object_labels = tuple(self._object_labels)
        self.bindings.force_bridge = SimpleForceBridge(self.sim.physics_manager, object_bodies)
        self.bindings.asset_manifest.update(ground_height=ground, counts=self.scene.import_counts,
            model_counts=self.scene.counts(), original_actors=list(self.task.layout.actors),
            task_class=type(self.task).__module__ + '.' + type(self.task).__name__, robot_uid=self.task.robot.uid,
            authored_poses={key: dict(position=list(actor.pose.position), quaternion_wxyz=list(actor.pose.quaternion))
                            for key, actor in self.task.layout.actors.items()},
            object_names=list(self._object_paths), object_labels=self._object_labels, object_forces=self.bindings.force_bridge.vectors,
            usd_physics_isolation='Explicit native set_builder; no USD physics import or PhysX step',
            tolerated_inactive_visual_apis=['RigidBodyAPI', 'CollisionAPI', 'ArticulationRootAPI',
                                           'MassAPI', 'USD joints; no joint drive writes'],
            articulated_inertia_source='Source MjModel compile parameter oracle; native builder mass/COM/tensor pre-finalize',
            noslip={'source': 2, 'target': 0, 'status': 'unsupported by MJWarp'})
        self.sim.physics_manager.set_builder(b)
        return self.bindings

    def _procedural(self, key, actor, root, *, dynamic):
        import numpy as np
        import newton
        import trimesh
        import warp as wp
        from pxr import UsdGeom, Gf
        from simple.assets.primitive import Primitive
        from .scene_builder import quaternion_xyzw
        b = self.scene.builder
        before = self.scene.counts()
        asset = actor.asset if dynamic else actor
        transform = wp.transform(actor.pose.position, wp.quat(*quaternion_xyzw(actor.pose.quaternion)))
        body = b.add_link(xform=transform, label=root)
        joint = b.add_joint_free(body, label=f'{self._object_labels[-1]}_joint') if dynamic else b.add_joint_fixed(
            -1, body, parent_xform=transform, label=f'{key}_fixed')
        b.add_articulation([joint], label=key)
        visual = UsdGeom.Xform.Define(self.sim.stage, root)
        attrs = {'mujoco:condim': 4 if dynamic else 6,
                 'mujoco:geom_priority': 0 if dynamic else 10,
                 'mujoco:solref': wp.vec2(.005, 2.) if dynamic else wp.vec2(.02, 1.),
                 'mujoco:solref_mode': 1}
        friction = (.8, .05, .005) if dynamic else (2., .04, .0005)
        if isinstance(asset, Primitive):
            from simple.assets.primitive import Box
            if not isinstance(asset, Box):
                raise TypeError(f'Unsupported primitive type: {type(asset)}')
            size = np.asarray(asset.size, dtype=float)
            cfg = b.ShapeConfig(density=.1 / np.prod(size) if dynamic else 1000.,
                mu=friction[0], mu_torsional=friction[1], mu_rolling=friction[2], gap=0., margin=0.)
            b.add_shape_box(body, hx=size[0]/2, hy=size[1]/2, hz=size[2]/2,
                            cfg=cfg, label=f'{key}/box', custom_attributes=attrs)
            cube = UsdGeom.Cube.Define(self.sim.stage, root + '/box')
            cube.CreateSizeAttr(1.)
            cube.AddScaleOp().Set(Gf.Vec3f(*size))
            cube.CreateDisplayColorAttr([Gf.Vec3f(.76, .6, .42)])
        else:
            meshes = list(asset.collision_meshes_mujoco)
            if not meshes:
                raise ValueError(f'Object has no convex collision meshes: {key}')
            visual.GetPrim().GetReferences().AddReference(self._path(asset.usd_path))
            for i, mesh_path in enumerate(meshes):
                loaded = trimesh.load(self._path(mesh_path), force='mesh', process=False)
                mesh = newton.Mesh(np.asarray(loaded.vertices, dtype=np.float32),
                                   np.asarray(loaded.faces, dtype=np.int32).flatten())
                if not np.isfinite(mesh.mass) or mesh.mass <= 0:
                    raise ValueError(f'Invalid convex unit-density mass: {mesh_path}')
                cfg = b.ShapeConfig(density=(.1 / len(meshes)) / mesh.mass,
                    mu=friction[0], mu_torsional=friction[1], mu_rolling=friction[2], gap=0., margin=0.)
                b.add_shape_mesh(body, mesh=mesh, cfg=cfg, label=f'{key}/convex_{i}', custom_attributes=attrs)
        after = self.scene.counts()
        self.scene.import_counts[key] = {k: after[k]-before[k] for k in before}
        return body

    def bind(self):
        """After native sim.reset(): index, apply authored qpos, FK and save reset state."""
        import numpy as np
        import mujoco
        from .model_index import ModelIndex
        from .state import check_finite
        if self.scene is None:
            raise RuntimeError('Build before binding')
        manager = self.sim.physics_manager
        model, state, solver = manager.get_model(), manager.get_state_0(), manager._solver
        if model is None or solver is None:
            raise RuntimeError('Call native sim.reset before bind')
        names = [None] * len(manager.get_control().mujoco.ctrl.numpy())
        for _, uri, prefix, _ in self.components:
            source = mujoco.MjModel.from_xml_path(uri)  # parameter/name oracle only
            for i in range(source.nu):
                joint = source.joint(int(source.actuator_trnid[i, 0])).name
                target_joint = mujoco.mj_name2id(solver.mj_model, mujoco.mjtObj.mjOBJ_JOINT, prefix + '_' + joint)
                targets = np.flatnonzero(solver.mj_model.actuator_trnid[:, 0] == target_joint)
                if len(targets) != 1:
                    raise ValueError(f'Ambiguous actuator binding: {joint}')
                slot = int(solver.mjc_actuator_to_newton_idx.numpy()[targets[0]])
                if names[slot] is not None:
                    raise ValueError(f'Duplicate actuator slot: {slot}')
                names[slot] = prefix + '/' + source.actuator(i).name
        index = ModelIndex.create(model.body_label, model.joint_label, model.shape_label, names,
                                  {str(p.GetPath()) for p in self.sim.stage.Traverse()})
        aliases = {name: index.body_by_name[path] for name, path in self.bindings.body_aliases.items()}
        joint_aliases = {}
        for name, i in index.joint_by_name.items():
            unique_alias(joint_aliases, name.rsplit('/', 1)[-1], i)
        q = state.joint_q.numpy()
        initial_joints = source_initial_joints(self.task.robot)
        articulated = self.task.layout.actors.get('articulated')
        if articulated is not None:
            initial_joints.update(articulated.asset.articulate_init_joint_qpos or {})
        starts = model.joint_q_start.numpy()
        for name, value in initial_joints.items():
            if name not in joint_aliases:
                raise ValueError(f'Missing initial joint: {name}')
            q[starts[joint_aliases[name]]] = value
        controls = manager.get_control().mujoco.ctrl.numpy()
        for name, value in source_initial_joints(self.task.robot).items():
            controls[index.actuator_by_name['g1/' + name]] = value
        manager.get_control().mujoco.ctrl.assign(controls)
        state.joint_q.assign(q)
        manager.invalidate_fk()
        self.sim.forward()
        self.bindings.initial_control = controls.copy()
        self.bindings.index = index
        self.bindings.body_aliases = MappingProxyType(aliases)
        self.bindings.joint_aliases = MappingProxyType(joint_aliases)
        self.bindings.object_bodies = MappingProxyType({k: index.body_by_name[p] for k, p in self._object_paths.items()})
        self.bindings.initial_state = {n: getattr(state, n).numpy().copy() for n in ('joint_q', 'joint_qd', 'body_q', 'body_qd')}
        self._authored_poses = {key: (list(actor.pose.position), list(actor.pose.quaternion))
                                for key, actor in self.task.layout.actors.items()}
        self._initial_joint_X_p = model.joint_X_p.numpy().copy()
        check_finite(manager)
        from humanoid_newton.validation.task_scene_parameters import collect_scene_parameters
        import json
        report = collect_scene_parameters(self.task, self.bindings, manager, self.data_root)
        (self.output / 'parameters.json').write_text(json.dumps(report, indent=2) + '\n')
        self.bindings.asset_manifest['parameter_parity'] = {'passed': report['passed'], 'failures': report['failures']}
        self._write_report()
        if not report['passed']:
            raise ValueError(f'Original scene parameter/frame mismatch: {report["failures"]}')
        return self.bindings

    def restore(self):
        """Restore fresh Task-authored poses into the pinned single-state MJWarp model.

        This is not a physics step. Caller performs the original one reset tick,
        which also drains JOINT_PROPERTIES changes for moved fixed roots.
        """
        import numpy as np
        import warp as wp
        import newton
        from .scene_builder import quaternion_xyzw
        manager = self.sim.physics_manager
        model, state, control = manager.get_model(), manager.get_state_0(), manager.get_control()
        q = self.bindings.initial_state['joint_q'].copy()
        frames = self._initial_joint_X_p.copy()
        starts = model.joint_q_start.numpy()
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        # Every imported component has one root joint; procedural actors one body/joint.
        roots = {}
        for key, _, _, paths in self.components:
            bodies = {self.bindings.index.body_by_name[path] for path in paths}
            candidates = [i for i, (p,c) in enumerate(zip(parents, children)) if c in bodies and p not in bodies]
            if len(candidates) != 1: raise ValueError(f'Ambiguous component root: {key}: {candidates}')
            roots[key] = candidates[0]
        for key in self.task.layout.actors:
            if key in roots: continue
            body = self.bindings.object_bodies.get(key, self.bindings.body_aliases.get(key))
            candidates = np.flatnonzero(children == body)
            if len(candidates) != 1: raise ValueError(f'Ambiguous procedural root: {key}')
            roots[key] = int(candidates[0])
        changed_fixed = False
        for key, actor in self.task.layout.actors.items():
            old_position, old_quaternion = self._authored_poses[key]
            old = wp.transform(old_position, quaternion_xyzw(old_quaternion))
            new = wp.transform(actor.pose.position, quaternion_xyzw(actor.pose.quaternion))
            delta = wp.transform_multiply(new, wp.transform_inverse(old))
            ji = roots[key]
            start, end = int(starts[ji]), int(starts[ji+1])
            if end-start == 7:
                original = wp.transform(q[start:start+3], q[start+3:end])
                q[start:end] = np.asarray(wp.transform_multiply(delta, original))
            elif end == start:
                original = wp.transform(frames[ji][:3], frames[ji][3:])
                frames[ji] = np.asarray(wp.transform_multiply(delta, original))
                changed_fixed |= not np.allclose(frames[ji], self._initial_joint_X_p[ji], atol=0, rtol=0)
            else:
                raise ValueError(f'Unsupported authored component root coordinates: {key}')
        articulated = self.task.layout.actors.get('articulated')
        joints = source_initial_joints(self.task.robot)
        if articulated is not None: joints.update(articulated.asset.articulate_init_joint_qpos or {})
        for name, value in joints.items(): q[starts[self.bindings.joint_aliases[name]]] = value
        # Also notify when returning a moved fixed root to the original transform.
        changed_fixed |= not np.array_equal(model.joint_X_p.numpy(), frames)
        model.joint_X_p.assign(frames)
        if changed_fixed: manager.add_model_change(newton.ModelFlags.JOINT_PROPERTIES)
        state.joint_q.assign(q)
        state.joint_qd.assign(self.bindings.initial_state['joint_qd'])
        state.clear_forces()
        control.clear(model)
        control.mujoco.ctrl.assign(self.bindings.initial_control)
        manager.invalidate_fk()
        self.sim.forward()
        return dict(joint_q=q.copy(), joint_qd=self.bindings.initial_state['joint_qd'].copy(),
                    control=control.mujoco.ctrl.numpy().copy(), fixed_root_change=bool(changed_fixed))

    def _write_report(self):
        import hashlib
        import json
        import xml.etree.ElementTree as ET
        import numpy as np
        for _, uri, _, _ in self.components:
            tree = ET.parse(uri)
            compiler = tree.find('compiler')
            meshdir = compiler.get('meshdir', '') if compiler is not None else ''
            for mesh in tree.iter('mesh'):
                if mesh.get('file'):
                    self.assets.add((Path(uri).parent / meshdir / mesh.get('file')).resolve())
        for layer in self.sim.stage.GetUsedLayers():
            if layer.realPath:
                self.assets.add(Path(layer.realPath))
        hashes = {}
        for path in sorted(self.assets):
            with path.open('rb') as f:
                hashes[str(path)] = hashlib.file_digest(f, 'sha256').hexdigest()
        self.bindings.asset_manifest['sha256'] = hashes
        self.bindings.asset_manifest['hssd'] = self.bindings.hssd
        for name, value in [('asset-manifest', self.bindings.asset_manifest), ('model-index', self.bindings.index.as_dict())]:
            (self.output / (name + '.json')).write_text(json.dumps(value, indent=2, default=lambda x: x.tolist()) + '\n')
        np.savez(self.output / 'initial-state.npz', **self.bindings.initial_state, mujoco_ctrl=self.bindings.initial_control)
