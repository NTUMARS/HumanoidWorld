"""The five approved Newton Gym registrations."""
from humanoid_newton.runtime.fixtures import TASKS


def list_task_definitions():
    """One discovery API; benchmark tasks and collection scenarios stay explicit."""
    import json
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    entries = {name: {'kind': 'simple_benchmark', 'controller': definition.controller,
                      'entry_point': 'humanoid_newton.env:SimpleNewtonEnv'}
               for name, definition in TASKS.items()}
    index = json.loads((REPO_ROOT / 'configs/index.json').read_text())
    for name in index.get('collection_scenarios', index['tasks']):
        if name in entries:
            raise ValueError(f'Conflicting task registration: {name}')
        entries[name] = {'kind': 'project_collection', 'config': index.get('collection_scenarios', index['tasks'])[name],
                         'success_evaluator': None}
    if 'collection_scenarios' in index:
        from humanoid_newton.runtime.project_catalog import load_household_task
        for name, path in index['tasks'].items():
            if name in entries:
                raise ValueError(f'Conflicting task registration: {name}')
            task = load_household_task(name)
            entries[name] = {'kind': 'household_task', 'config': path,
                             'difficulty': task['difficulty'], 'display_name': task['display_name'],
                             'readiness': task['readiness'], 'executable': False,
                             'success_evaluator': task['evaluation'].get('success_evaluator'),
                             'evaluation_requires_scene_binding': True}
    return entries


def register_tasks():
    import gymnasium as gym
    for task_id in TASKS:
        if task_id in gym.envs.registry:
            spec = gym.spec(task_id)
            if spec.entry_point != 'humanoid_newton.env:SimpleNewtonEnv' or spec.kwargs != {'task': task_id}:
                raise ValueError(f'Conflicting Gym registration: {task_id}')
            continue
        gym.register(task_id, entry_point='humanoid_newton.env:SimpleNewtonEnv', kwargs={'task': task_id},
                     disable_env_checker=True, order_enforce=False)
