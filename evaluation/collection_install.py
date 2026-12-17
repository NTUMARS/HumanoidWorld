"""Install pinned A2/A26 models and runtime inputs; never require another checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(__file__).with_name('collection_releases.json')


def release_digest(task):
    value=json.loads(LOCK.read_text())[task]
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, record):
    if path.suffix == '.pyc' and path.parent.name == '__pycache__':
        return  # Python's own cache: rewritten on import, not served by every HF mirror (see install_scene_assets)
    if not path.is_file() or path.stat().st_size != record['size'] or digest(path) != record['sha256']:
        raise ValueError(f'Missing or changed release input: {path}')


def extract_runtime(archive, files):
    """Only install declared regular files, preserving every existing different file."""
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist()) != len(files) or set(z.namelist()) != set(files):
            raise ValueError('Runtime archive entries differ from the immutable lock')
        for item in z.infolist():
            relative = PurePosixPath(item.filename)
            if relative.is_absolute() or '..' in relative.parts or not relative.parts:
                raise ValueError('Unsafe runtime archive path')
            dest = ROOT.joinpath(*relative.parts)
            record = files[item.filename]
            if item.file_size != record['size']:
                raise ValueError('Runtime member size differs from lock')
            if dest.exists():
                pointer = None
                if not dest.is_symlink() and dest.stat().st_size < 250:
                    pointer = re.fullmatch(
                        rb'version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n?',
                        dest.read_bytes())
                if not (pointer and pointer[1].decode() == record['sha256'] and int(pointer[2]) == record['size']):
                    verify(dest, record)
                    continue
            if not dest.parent.resolve().is_relative_to(ROOT):
                raise ValueError('Runtime path escapes checkout through a symlink')
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_name(dest.name+'.installing')
            try:
                with z.open(item) as source, temporary.open('xb') as target:
                    shutil.copyfileobj(source, target)
                verify(temporary, record)
                temporary.replace(dest)
            finally:
                temporary.unlink(missing_ok=True)


def register_model(task, checkpoint, python, alias):
    folder = 'ACT' if task == 'A2' else 'A26ACT'
    file = ROOT/'cache/collection_install/policies.json'
    file.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads(file.read_text()) if file.is_file() else {}
    def relative(path):  # repository-relative where possible (policy_client resolves them from the checkout)
        path = Path(path).absolute()
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    config[folder+'/'+alias] = dict(path=relative(checkpoint), python=relative(python))
    file.write_text(json.dumps(config, indent=2)+'\n')
    return folder+'/'+alias


def preflight(task, policies):
    if str(ROOT/'evaluation') not in sys.path:  # policy_client is a top-level module of evaluation/
        sys.path.insert(0, str(ROOT/'evaluation'))
    from policy_client import resolve_policy
    releases = json.loads(LOCK.read_text())
    release = releases[task]
    for policy in policies:
        config = resolve_policy(policy)
        for key in ('python', 'checkpoint_path'):
            if not Path(config[key]).exists():
                raise FileNotFoundError(f'Install {task} or register a checkpoint: missing {key}')
        folder = Path(config['checkpoint_path'])
        # Custom models can use the same immutable task suite; pin their own files in the run receipt.
        if policy.split('/')[-1] == release['alias']:
            for name, record in release['model']['files'].items():
                verify(folder/name, record)
        cfg = json.loads((folder/'config.json').read_text())
        expected = 'g1_sonic_cmd' if task == 'A2' else 'a26_g1_hybrid78_v1'
        if cfg['dataset']['fps'] != 50 or cfg['contract']['name'] != expected:
            raise ValueError(f'{task} requires its original 50 Hz action contract {expected}')
    receipt = ROOT/'cache/collection_install'/f'{task}.json'
    installed = json.loads(receipt.read_text())
    if installed['release_lock_sha256'] != release_digest(task):
        raise ValueError('Release changed; run the task installer again')
    for name, record in release.get('runtime', {}).get('files', {}).items():
        verify(ROOT/name, record)
    for name, record in installed['source_links'].items():
        path = ROOT/name
        if not path.is_symlink() or not path.is_dir():
            raise ValueError(f'Missing dataset link: {path}')
        if path.resolve() != (ROOT/record).resolve():  # record: the link's target, relative to the checkout
            raise ValueError(f'Dataset link changed: {path}')
    if task == 'A2':
        source_lock = json.loads((ROOT/'evaluation/a2/assets.lock.json').read_text())
        for name, record in source_lock['files'].items():
            verify(ROOT/name, dict(size=record['size_bytes'], sha256=record['sha256']))
        e_lock = json.loads((ROOT/'evaluation/a2/e_scenes.lock.json').read_text())
        source = ROOT/'assets/bundles/user/a2_e10/source'
        for name, record in e_lock['files'].items():
            verify(source/name, record)
    else:
        source_lock = json.loads((ROOT/'evaluation/a26/kosmo_sources_v3.json').read_text())
        source = ROOT/'assets/bundles/user/a26_kosmo_switchonly_v3/source'
        for record in source_lock['files']:
            path = source/record['path']
            if path.stat().st_size != record['size']:
                raise ValueError(f'Source size changed: {path}')
            expected=record['lfs_sha256'] or record.get('sha256')
            if not expected or digest(path) != expected:
                raise ValueError(f'Source identity changed: {path}')
    from evaluation.task_suites.sonic_runtime import require_standard_sonic
    require_standard_sonic()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['A2','A26'], required=True)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--model-root', type=Path, required=True)
    p.add_argument('--policy-python', type=Path, required=True)
    p.add_argument('--token-file', type=Path)
    p.add_argument('--reuse-from', type=Path, action='append', default=[], help='Optional verified scene-asset cache')
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    if args.token_file:
        os.environ['HF_TOKEN'] = args.token_file.read_text().strip()
    if not args.policy_python.is_file():
        p.error('Missing policy interpreter')
    release = json.loads(LOCK.read_text())[args.task]
    model = release['model']
    checkpoint = args.model_root.absolute()/args.task/model['revision']/model['prefix']
    if not args.check:
        from evaluation.hb_eval.hub import hf_hub_download
        checkpoint.mkdir(parents=True, exist_ok=True)
        for name, record in model['files'].items():
            target = checkpoint/name
            if target.is_symlink():  # an older install linked into the user's HF cache
                target.unlink()
            if not target.exists():  # a real file of the checkout, at checkpoint/<name>
                hf_hub_download(model['repo_id'], model['prefix']+'/'+name, revision=model['revision'],
                                local_dir=args.model_root.absolute()/args.task/model['revision'],
                                token=os.environ.get('HF_TOKEN'))
            verify(target, record)
        if 'runtime' in release:
            runtime = release['runtime']
            archive = Path(hf_hub_download(model['repo_id'], runtime['path'], revision=model['revision'],
                                          token=os.environ.get('HF_TOKEN')))
            verify(archive, runtime)
            extract_runtime(archive, runtime['files'])
        def run(module, *values):
            subprocess.run([sys.executable, '-m', module, *map(str, values)], cwd=ROOT, check=True)
        if args.task == 'A2':
            reuse=[value for folder in args.reuse_from for value in ('--reuse-from',folder)]
            run('evaluation.a2.install_assets', *reuse)
            run('evaluation.a2.install_e', '--dataset-root', args.dataset_root/'a2_e10')
        else:
            run('evaluation.a26.install_source008', '--dataset-root', args.dataset_root/'source008',
                '--cache-dir', Path(os.environ.get('HF_HOME', Path.home()/'.cache/huggingface'))/'hub')
            run('evaluation.a26.install_kosmo', '--dataset-root', args.dataset_root/'a26_kosmo',
                '--cache-dir', Path(os.environ.get('HF_HOME', Path.home()/'.cache/huggingface'))/'hub',
                '--manifest', ROOT/'evaluation/a26/kosmo_sources_v3.json', '--receipt-name', 'receipt_v3_final.json')
            for name in ('a26_kosmo_switchonly_v3', 'a26_kosmo'):
                link = ROOT/'assets/bundles/user'/name/'source'
                link.parent.mkdir(parents=True, exist_ok=True)
                target = (args.dataset_root/'a26_kosmo').absolute()
                if not link.exists():
                    link.symlink_to(target, target_is_directory=True)
                if link.resolve() != target.resolve():
                    raise ValueError('Existing dataset link differs')
        links = {p.relative_to(ROOT).as_posix(): os.path.relpath(p.resolve(), ROOT)
                 for p in (ROOT/'assets/bundles/user').glob(('a2_*' if args.task == 'A2' else 'a26_*')+'/source')
                 if p.is_symlink()}
        receipt = ROOT/'cache/collection_install'/f'{args.task}.json'
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(dict(task=args.task, release_lock_sha256=release_digest(args.task),
                                          model=model, source_links=links), indent=2)+'\n')
        policy = register_model(args.task, checkpoint, args.policy_python, release['alias'])
    else:
        policy = ('ACT/' if args.task == 'A2' else 'A26ACT/')+release['alias']
    preflight(args.task, [policy])
    print(policy, flush=True)


if __name__ == '__main__':
    main()
