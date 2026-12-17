"""Fast-path domain-randomization evaluation for the A10 trolley-push task.

Uses the accelerated evaluation interface. The model is loaded ONCE into
a persistent policy server (evaluation/policy_client.py --serve-dir, i.e. serve_policy.py
--persistent); every rollout connects through HB_POLICY_SERVER_DIR instead of loading its
own copy. Measured on this host: GR00T loads in 26 s, which the slow path paid per rollout.

What a rollout sees is unchanged: its own scene, controller, renderer and sampling seed.
The environment recipe is copied verbatim from the run50.py that produced the published
GR00T/Psi0 numbers, so results stay comparable - dedicated DDS domain in [100,200), the
CUDA compat and SONIC runtime libraries on LD_LIBRARY_PATH, single-threaded BLAS, and an
independent temporary directory for the policy socket.

Categories: a_appearance (20), b_spatial (10), c_geometry (10), d_robot (10), e_scene (10).
b is driven purely by the seed (the runner resets with levels L1+L3); the others take a
generated task config, and a_appearance additionally takes a preset name.
"""
import argparse, json, os, re, shutil, sys, time
from pathlib import Path

if not __package__:  # python evaluation/a10_dr/dr_fast.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.task_dr.dr_fast import (LIB, check_rollout, claim_rollout, launch_rollout,
                                         lease_domain,
                                         log, policy_server, run_workers)


# Paths default to this checkout; every one can be overridden per host.
REPO = Path(os.environ.get('HB_REPO', Path(__file__).resolve().parents[2]))
PYTHON = os.environ.get('HB_PYTHON', sys.executable)
RUNNER = REPO / 'evaluation/runners/trolley_v3_policy_eval.py'
OUT = Path(os.environ.get('HB_DR_OUT', REPO / 'data/eval/a10_dr'))
SERVERS = Path(os.environ.get('HB_DR_SERVERS', OUT / '_srv'))
CONFIG = Path(os.environ.get('HB_DR_BASE_CONFIG', Path(__file__).parent / 'task_configs/height0.json'))
APPEARANCE_CONFIG = REPO / 'configs/rendering/a10_appearance_20.json'
MODELS = {  # a10 YAML policy aliases -> evaluation/policy/<Policy>/<checkpoint>
    'ode': 'ODEMLP/a10v3_b512_s5000',
}


def component(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name):
        raise ValueError(f'invalid A10 path component: {name!r}')
    return name


def policy_and_key(model):
    """Keep legacy aliases and their output directories. ~ cannot occur in either name."""
    policy = MODELS.get(model, model)
    parts = policy.split('/')
    if len(parts) != 2:
        raise ValueError(f'expected an A10 alias or Family/checkpoint, got {model!r}')
    key = '~'.join(component(part) for part in parts)
    return policy, next((alias for alias, value in MODELS.items() if value == policy), key)


def output_path(root, *parts):
    # Do not follow pre-existing links below the configured root for cleanup or logs.
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f'refusing A10 output symlink: {path}')
    return path


def start_server(model, gpu):
    policy, key = policy_and_key(model)
    servers = output_path(SERVERS, job_category)
    task = json.loads(CONFIG.read_text())['instruction']
    return policy_server(key, policy, task, gpu, servers)


def run_one(model, serve_dir, job, worker):
    # job: (name, seed, task_config[, appearance_preset]). The appearance condition is a
    # live-camera condition only - physics, assets and the task configuration are untouched.
    name, seed, config = job[0], job[1], job[2]
    preset = job[3] if len(job) > 3 else None
    conditions = job[4] if len(job) > 4 else None
    policy, key = policy_and_key(model)
    out = output_path(OUT, job_category, key, component(name))
    rollout_log = output_path(OUT, job_category, key, f'{name}.log')
    with claim_rollout(out):
        done = out / ('preview_result.json' if os.environ.get('HB_PREVIEW_FIRST_FRAME') else 'policy_result.json')
        if done.exists():
            try:
                if json.loads(done.read_text()).get('status') == 'completed':
                    return
            except Exception:
                pass
        if out.exists():
            shutil.rmtree(out)
        gpus = tuple(int(g) for g in os.environ.get('HB_DR_GPUS', '0').split(','))
        gpu = gpus[worker % len(gpus)]
        domain, lease = lease_domain(int(os.environ.get('HB_DR_DOMAIN_BASE', '130')) + worker)
        env = os.environ.copy()
        env.update(HB_POLICY_SERVER_DIR=str(serve_dir), CUDA_VISIBLE_DEVICES=str(gpu),
                   SONIC_DDS_DOMAIN=str(domain), SONIC_ZMQ_PORT=str(5556 + 2 * domain),
                   SONIC_ZMQ_OUT_PORT=str(5557 + 2 * domain), OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PXR_WORK_THREAD_LIMIT='1',
                   NO_ALBUMENTATIONS_UPDATE='1', LD_LIBRARY_PATH=LIB)
        command = [PYTHON, '-u', str(RUNNER), '--policy', policy, '--task-config', str(config),
                   '--seed', str(seed), '--output', str(out), '--render-gpu', str(gpu)]
        if preset:
            command += ['--appearance', preset, '--appearance-config', str(APPEARANCE_CONFIG)]
        if conditions:
            command += ['--eval-conditions', str(conditions)]
        # HB_DR_CPUS_PER_WORKER=k pins worker w (runner, SONIC and its renderer child) to cores [w*k, w*k+k).
        # The OVRTX renderer otherwise spins ~12 cores per rollout; measured 2026-11-28 it renders at the same
        # rate on 3 cores, so pinning lets more rollouts share the box.
        per = int(os.environ.get('HB_DR_CPUS_PER_WORKER', '0'))
        if per > 0:
            command = ['taskset', '-c', f'{worker * per}-{worker * per + per - 1}'] + command
        began = time.monotonic()
        code = launch_rollout(command, env, lease, rollout_log, 1800)
        result = json.loads(done.read_text()) if done.is_file() else {}
        log(event='done', model=model, name=name, seed=seed, status=result.get('status'),
            seconds=round(time.monotonic() - began, 1))
        check_rollout(out, result, code)


def main():
    global job_category
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--models', required=True, help='comma-separated Family/checkpoint names or aliases (ode)')
    p.add_argument('--jobs-file', help='JSON list of [name, seed, task_config]; default: b_spatial seeds')
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--seed-base', type=int, default=2026111700)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--server-gpu', type=int, default=0)
    p.add_argument('--limit', type=int, help='run only this many jobs, evenly spaced through the list (smoke)')
    args = p.parse_args()
    try:
        job_category = component(args.category)
        for model in args.models.split(','):
            policy_and_key(model)
    except ValueError as error:
        p.error(str(error))

    if args.jobs_file:
        base = Path(args.jobs_file).resolve().parent
        # Optional 5th column (A10 generalization): an evaluation-condition JSON, relative to the
        # jobs file, passed as --eval-conditions. Rows of 3 or 4 columns run exactly as before.
        jobs = [tuple([row[0], int(row[1]), (base / row[2]).resolve()] + list(row[3:4])
                      + ([(base / row[4]).resolve()] if len(row) > 4 and row[4] else []))
                for row in json.loads(Path(args.jobs_file).read_text())]
    else:
        jobs = [(f's{i + 1:02d}', args.seed_base + i + 1, CONFIG) for i in range(args.seeds)]
    if args.limit and args.limit < len(jobs):
        jobs = [jobs[(2 * i + 1) * len(jobs) // (2 * args.limit)] for i in range(args.limit)]
    if not jobs or args.workers < 1:
        p.error('at least one job and one worker are required')
    log(event='plan', category=args.category, models=args.models, jobs=len(jobs))

    failed = 0
    for model in args.models.split(','):
        with start_server(model, args.server_gpu) as serve_dir:
            def run(job, worker):
                run_one(model, serve_dir, job, worker)
            failed += run_workers(model, jobs, args.workers, run)
        log(event='model_complete', model=model, category=args.category)
    log(event='complete', category=args.category, errors=failed)
    return int(failed > 0)


if __name__ == '__main__':
    raise SystemExit(main())
