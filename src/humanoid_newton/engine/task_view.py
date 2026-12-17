"""Read-only physics queries consumed by the five original SIMPLE Tasks."""
import math
import operator
from types import MappingProxyType


class TaskViewError(AttributeError):
    pass


class _Fields:
    __slots__ = ('_guard', '_path', '_fields')

    def __init__(self, guard, path, **fields):
        object.__setattr__(self, '_guard', guard)
        object.__setattr__(self, '_path', path)
        object.__setattr__(self, '_fields', MappingProxyType(fields))

    def __getattr__(self, name):
        self._guard()
        if name not in self._fields:
            raise TaskViewError(f'{self._path}.{name}: unsupported Task physics field')
        return self._fields[name]

    def __setattr__(self, name, value):
        raise TaskViewError(f'{self._path}.{name}: Task physics view is read-only')


class NewtonTaskPhysicsView(_Fields):
    __slots__ = ('_snapshot', '_current_step_id')

    def __init__(self, task_id, snapshot, current_step_id, shape_body, body_names, joint_qpos):
        object.__setattr__(self, '_snapshot', snapshot)
        object.__setattr__(self, '_current_step_id', current_step_id)
        super().__init__(self.ensure_current, task_id)
        self.ensure_current()
        shape_body = tuple(operator.index(b) for b in shape_body)
        names = dict(body_names)
        if snapshot.overflow or any(b not in names or not names[b] for b in shape_body):
            raise TaskViewError(f'{task_id}: unmapped shape body or invalid contact status')
        for pair in snapshot.pairs:
            if (not 0 <= pair.shape_a < len(shape_body) or not 0 <= pair.shape_b < len(shape_body)
                    or shape_body[pair.shape_a] != pair.body_a or shape_body[pair.shape_b] != pair.body_b):
                raise TaskViewError(f'{task_id}: inconsistent contact shape/body identity')
        joints = {name: tuple(float(q) for q in values) for name, values in joint_qpos.items()}
        if any(not values or not all(math.isfinite(v) for v in values) for values in joints.values()):
            raise TaskViewError(f'{task_id}: nonfinite or empty joint coordinates')

        def fields(path, **values):
            return _Fields(self.ensure_current, f'{task_id}.{path}', **values)

        def geom(index):
            self.ensure_current()
            i = operator.index(index)
            if not 0 <= i < len(shape_body):
                raise TaskViewError(f'{task_id}.mjModel.geom({i}): index out of bounds')
            return fields(f'mjModel.geom({i})', bodyid=shape_body[i])

        def body(index):
            self.ensure_current()
            i = operator.index(index)
            if i not in names:
                raise TaskViewError(f'{task_id}.mjModel.body({i}): unmapped body')
            return fields(f'mjModel.body({i})', name=names[i])

        def joint(name):
            self.ensure_current()
            if name not in joints:
                raise TaskViewError(f'{task_id}.mjData.joint({name!r}): unmapped joint')
            return fields(f'mjData.joint({name!r})', qpos=joints[name])

        contacts = tuple(fields(f'mjData.contact[{i}]', geom1=p.shape_a, geom2=p.shape_b)
                         for i, p in enumerate(snapshot.pairs))
        object.__setattr__(self, '_fields', MappingProxyType({
            'mjData': fields('mjData', ncon=len(contacts), contact=contacts, joint=joint),
            'mjModel': fields('mjModel', geom=geom, body=body)}))

    def ensure_current(self):
        if self._snapshot.step_id != self._current_step_id():
            raise TaskViewError(f'{self._path}: stale contact snapshot {self._snapshot.step_id}')

    @classmethod
    def from_manager(cls, task_id, manager, index, body_aliases, joint_aliases, snapshot, current_step_id):
        """Aliases explicitly map native labels to source Task semantic names."""
        model = manager.get_model()
        names = {-1: 'world'}
        names.update({index.body_by_name[native]: source for native, source in body_aliases.items()})
        q_start = model.joint_q_start.numpy()
        q = manager.get_state_0().joint_q.numpy()
        joint_qpos = {}
        for source, native in joint_aliases.items():
            ji = index.joint_by_name[native]
            joint_qpos[source] = q[int(q_start[ji]):int(q_start[ji+1])]
        return cls(task_id, snapshot, current_step_id, model.shape_body.numpy(), names, joint_qpos)


class TaskEvaluator:
    def __init__(self):
        self._success = False

    def evaluate(self, task, info, physics):
        physics.ensure_current()
        reward = task.compute_reward(info, mujoco_env=physics)
        physics.ensure_current()
        terminated = task.check_success(info, mujoco_env=physics)
        physics.ensure_current()
        self._success = bool(terminated)
        return reward, terminated, False
