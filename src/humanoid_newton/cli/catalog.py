"""Inspect registered tasks or validate a project task's scene and assets."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', help='Resolve a project collection task and its scene')
    args = parser.parse_args()
    if args.task:
        from humanoid_newton.runtime.project_catalog import REPO_ROOT, _read, load_household_task, load_project_task
        index = _read(REPO_ROOT / 'configs/index.json')
        if 'collection_scenarios' in index and args.task in index['tasks']:
            result = {'task': load_household_task(args.task), 'validation': 'definition_only'}
        else:
            task, scene = load_project_task(args.task)
            result = {'task': task, 'scene': scene, 'validation': 'configuration_and_entry_files_only'}
    else:
        from humanoid_newton.registry import list_task_definitions
        result = list_task_definitions()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
