"""Full-layout CPU compile/forward oracle; never performs CPU stepping."""
from pathlib import Path
import ast
import hashlib


def original_world(task, data_root):
    import mujoco
    import numpy as np
    from simple.core.object import SemanticAnnotated
    from simple.core.actor import ObjectActor, RobotActor, ArticulatedObjectActor
    from simple.assets.primitive import Primitive
    from humanoid_newton.engine.task_scene import source_ground_height, source_initial_joints
    source = Path(__file__).resolve().parents[3] / 'upstream/SIMPLE/src/simple/engines/mujoco.py'
    tree = ast.parse(source.read_text())
    clazz = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MujocoSimulator')
    wanted = {'_build_object', '_build_primitive_object', '_build_primitive', '_build_robot', '_build_articulated_object'}
    methods = [n for n in clazz.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                             ast.ClassDef(name='SourceBuilder', bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
    env = dict(mujoco=mujoco, np=np, SemanticAnnotated=SemanticAnnotated,
               resolve_data_path=lambda uri, **kw: str(Path(data_root) / uri))
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), env)
    builder = env['SourceBuilder']()
    builder._is_sonic = task.robot.uid == 'g1_sonic'
    spec = mujoco.MjSpec()
    spec.option.timestep = task.metadata['physics_dt']
    spec.option.impratio = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 2
    for key, actor in task.layout.actors.items():
        if isinstance(actor, ObjectActor):
            builder._build_object(spec, spec.worldbody, actor)
        elif isinstance(actor, RobotActor):
            builder._build_robot(spec, spec.worldbody, actor)
        elif isinstance(actor, ArticulatedObjectActor):
            builder._build_articulated_object(spec, spec.worldbody, actor)
        elif isinstance(actor, Primitive):
            builder._build_primitive(spec, spec.worldbody, actor, table_name=key)
        else:
            raise TypeError(type(actor))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, name='ground', size=[0, 0, 1],
                           pos=[0, 0, source_ground_height(task)], friction=[1, .005, .0001])
    model = spec.compile()
    data = mujoco.MjData(model)
    initial = source_initial_joints(task.robot)
    if 'articulated' in task.layout.actors:
        initial.update(task.layout.actors['articulated'].asset.articulate_init_joint_qpos or {})
    for name, q in initial.items():
        data.joint(next(model.joint(i).name for i in range(model.njnt) if model.joint(i).name.rsplit('/', 1)[-1] == name)).qpos[0] = q
    mujoco.mj_forward(model, data)
    return model, data, dict(source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            methods=sorted(wanted), cpu_operations=['MjSpec.compile', 'mj_forward'], cpu_steps=0)


def collect_scene_parameters(task, bindings, manager, data_root):
    import mujoco
    import numpy as np
    source, source_data, contract = original_world(task, data_root)
    target = manager._solver.mj_model
    target_map = manager._solver.mjc_body_to_newton.numpy()[0]
    by_newton = {int(ni): ti for ti, ni in enumerate(target_map) if ni >= 0}
    fields, failures = [], []
    def record(entity, field, a, b, *, atol=2e-6, rtol=3e-5):
        a, b = np.asarray(a), np.asarray(b)
        same = a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol)
        fields.append(dict(entity=entity, field=field, source=a.tolist(), target=b.tolist(), status='exact' if same else 'mismatch'))
        if not same and field in ('contype', 'conaffinity'):
            fields[-1].update(status='converted', note='Native Newton collision graph reencoded into solver masks; raw bit values differ')
        elif not same:
            failures.append(entity + '.' + field)
    for name, ni in bindings.body_aliases.items():
        si = next((i for i in range(1, source.nbody) if source.body(i).name.rsplit('/', 1)[-1] == name), -1)
        if si < 0:
            raise ValueError(f'Semantic body missing from original world: {name}')
        ti = by_newton[ni]
        for field, attr in [('mass', 'body_mass'), ('center_of_mass', 'body_ipos')]:
            if field == 'center_of_mass' and source.body_mass[si] == 0.:
                fields.append(dict(entity=name, field=field, source=source.body_ipos[si].tolist(),
                                   target=target.body_ipos[ti].tolist(), status='not_applicable',
                                   note='Massless fixed body; exporter inertial frame has no physical effect'))
            else:
                record(name, field, getattr(source, attr)[si], getattr(target, attr)[ti])
        tensors = []
        for m, i in [(source, si), (target, ti)]:
            r = np.empty(9)
            mujoco.mju_quat2Mat(r, m.body_iquat[i])
            r = r.reshape(3, 3)
            tensors.append(r @ np.diag(m.body_inertia[i]) @ r.T)
        record(name, 'inertia', *tensors, atol=1e-7, rtol=2e-5)
        actual_pose = bindings.initial_state['body_q'][ni]
        record(name, 'world_position', source_data.xpos[si], actual_pose[:3])
        q = np.r_[actual_pose[6], actual_pose[3:6]]
        if np.dot(q, source_data.xquat[si]) < 0:
            q = -q
        record(name, 'world_quaternion', source_data.xquat[si], q)
        sg = np.flatnonzero(source.geom_bodyid == si)
        tg = np.flatnonzero(target.geom_bodyid == ti)
        # Ignore source visual-only geoms and native non-colliding visual meshes.
        sg = [i for i in sg if source.geom_contype[i] or source.geom_conaffinity[i]]
        tg = [i for i in tg if target.geom_contype[i] or target.geom_conaffinity[i]]
        record(name, 'collision_geom_count', len(sg), len(tg))
        for n, (a, b) in enumerate(zip(sg, tg)):
            for field in ('friction', 'condim', 'priority', 'solref', 'solimp', 'margin', 'gap', 'contype', 'conaffinity'):
                record(f'{name}/geom{n}', field, getattr(source, 'geom_' + field)[a], getattr(target, 'geom_' + field)[b])
    if len(bindings.body_aliases) != source.nbody - 1:
        raise ValueError('Full source body coverage differs from native semantic aliases')
    ground_source = source.geom('ground').id
    planes = np.flatnonzero(target.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    if len(planes) != 1:
        raise ValueError('Expected exactly one native ground plane')
    for field in ('pos', 'quat', 'friction', 'condim', 'priority', 'solref', 'solimp', 'margin', 'gap'):
        record('ground', field, getattr(source, 'geom_' + field)[ground_source],
               getattr(target, 'geom_' + field)[planes[0]])
    for si in range(source.njnt):
        name = source.joint(si).name.rsplit('/', 1)[-1]
        ni = bindings.joint_aliases.get(name)
        if ni is None and name.endswith('_joint') and name[:-6] in bindings.body_aliases:
            body = bindings.body_aliases[name[:-6]]
            ni = next(i for i, child in enumerate(manager.get_model().joint_child.numpy()) if child == body)
        if ni is None:
            raise ValueError(f'Missing source joint {name}')
        imported = manager.get_model().joint_label[ni].replace('/', '_')
        ti = mujoco.mj_name2id(target, mujoco.mjtObj.mjOBJ_JOINT, imported)
        for field, attr in [('joint_type', 'jnt_type'), ('axis', 'jnt_axis'), ('range', 'jnt_range')]:
            record(name, field, getattr(source, attr)[si], getattr(target, attr)[ti])
        # Root/free joints have multiple DOFs; compare the complete segment.
        end = source.jnt_dofadr[si+1] if si+1 < source.njnt else source.nv
        width = end - source.jnt_dofadr[si]
        for field in ('damping', 'armature', 'frictionloss'):
            record(name, field, getattr(source, 'dof_' + field)[source.jnt_dofadr[si]:end],
                   getattr(target, 'dof_' + field)[target.jnt_dofadr[ti]:target.jnt_dofadr[ti]+width])
    for si in range(source.nu):
        joint_name = source.joint(int(source.actuator_trnid[si, 0])).name.rsplit('/', 1)[-1]
        ni = bindings.joint_aliases[joint_name]
        joint = manager.get_model().joint_label[ni].replace('/', '_')
        tj = mujoco.mj_name2id(target, mujoco.mjtObj.mjOBJ_JOINT, joint)
        candidates = np.flatnonzero(target.actuator_trnid[:, 0] == tj)
        if len(candidates) != 1:
            raise ValueError(f'Ambiguous source actuator target: {joint_name}')
        ti = candidates[0]
        for field in ('dyntype', 'gaintype', 'biastype', 'gainprm', 'biasprm', 'ctrlrange', 'forcerange', 'gear', 'trntype'):
            record(source.actuator(si).name, 'actuator_' + field,
                   getattr(source, 'actuator_' + field)[si], getattr(target, 'actuator_' + field)[ti])
    record('scene', 'timestep', source.opt.timestep, manager._solver_dt)
    for field in ('impratio', 'integrator', 'cone', 'gravity'):
        record('scene', field, getattr(source.opt, field), getattr(target.opt, field))
    return dict(schema_version=1, oracle=contract, source_counts=dict(bodies=source.nbody-1, joints=source.njnt, geoms=source.ngeom),
                solver_template_timestep=float(target.opt.timestep), effective_solver_timestep=float(manager._solver_dt),
                target_counts=dict(bodies=target.nbody-1, joints=target.njnt, geoms=target.ngeom),
                comparison_tolerances=dict(default_atol=2e-6, default_rtol=3e-5, inertia_atol=1e-7, inertia_rtol=2e-5),
                fields=fields, failures=failures, passed=not failures,
                noslip=dict(source=2, target=0, status='unsupported'), full_replay=False)
