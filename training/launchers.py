"""The commands of the three large models: what to prepare once per dataset, and what to start on every node."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from training import paths
from training.common.run import VARIABLE

COSMOS_OFFLINE = dict(HF_HUB_CACHE=str(paths.HUB), GROOT_PATCH_MISTRAL='1')


def environment(model, run=None):
    """Environment variables of every process of `model`."""
    source, env = paths.upstream(model), dict(os.environ)
    search = [source / 'src'] if model in ('psi_zero', 'fastwam') else [source]
    env.update(PYTHONPATH=os.pathsep.join(map(str, [*search, paths.ROOT])), HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               HF_DATASETS_CACHE=str(Path(tempfile.gettempdir()) / 'hb-training-datasets'),
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    if model == 'gr00t':
        env.update(COSMOS_OFFLINE)
    if model == 'fastwam':
        env.update(FASTWAM_SRC=str(source), DIFFSYNTH_MODEL_BASE_PATH=str(paths.weights(model)),
                   DIFFSYNTH_SKIP_DOWNLOAD='true')
    if run is not None:
        env[VARIABLE] = json.dumps(run)
    return env


def call(model, arguments, run=None):
    command = [str(paths.python(model)), *map(str, arguments)]
    print('+', shlex.join(command), flush=True)
    subprocess.run(command, check=True, cwd=paths.upstream(model), env=environment(model, run))


def modality_config(run):
    from training.groot.layout import MODALITY_CONFIG
    return paths.ROOT / 'training/groot' / MODALITY_CONFIG[run['action_dim']]


def fastwam_files(run):
    """Shared by all runs of one layout: the initial action expert and the instruction embeddings."""
    folder = paths.CACHE / 'fastwam'
    return folder / f'action_expert_{run["state_dim"]}_{run["action_dim"]}.pt', folder / 'text'


def prepare(model, source, run, rebuild=False):
    """Everything that is computed once per dataset. Needs no GPU."""
    view = Path(run['view'])
    if model == 'gr00t':
        from training.groot.prepare import build
        build(source, view, lambda folder: call(model, [
            'gr00t/data/stats.py', '--dataset-path', folder, '--embodiment-tag', 'NEW_EMBODIMENT',
            '--modality-config-path', modality_config(run)]), rebuild)
        return
    from training.common.view import build
    build(source, view, rebuild)
    if model != 'fastwam':
        return
    expert, text = fastwam_files(run)
    data = [f'data.train.dataset_dirs={json.dumps([str(view)])}', f'data.train.text_embedding_cache_dir={text}']
    if not expert.is_file():
        expert.parent.mkdir(parents=True, exist_ok=True)
        model_config, partial = expert.with_suffix('.yaml'), expert.with_suffix('.partial.pt')
        call(model, ['-m', 'training.fastwam.launch', '--write-model-config', model_config, *data], run)
        call(model, ['scripts/preprocess_action_dit_backbone.py', '--model-config', model_config, '--output', partial,
                     '--device', 'cpu', '--dtype', 'bfloat16'])
        os.replace(partial, expert)
    marker = view / 'text_embeddings.done'
    if not marker.is_file():
        text.mkdir(parents=True, exist_ok=True)
        call(model, ['scripts/precompute_text_embeds.py', 'task=libero_uncond_2cam224_1e-4',
                     'model.redirect_common_files=false', *data])
        marker.write_text('')


def is_prepared(model, run):
    view = Path(run['view'])
    if not (view / 'view.json').is_file() or not (Path(run['mse_cache']) / 'view.json').is_file():
        return False
    return model != 'fastwam' or (fastwam_files(run)[0].is_file() and (view / 'text_embeddings.done').is_file())


def last_checkpoint(model, run):
    """The newest full checkpoint of a run, or None."""
    output = Path(run['out']) / 'output'
    pattern = {'gr00t': 'checkpoint-*', 'psi_zero': 'finetune/*/checkpoints/ckpt_*',
               'fastwam': 'checkpoints/state/step_*'}[model]
    found = {int(p.name.replace('-', '_').split('_')[-1]): p for p in output.glob(pattern) if p.is_dir()}
    return found[max(found)] if found else None


def training_arguments(model, run, recipe, resume):
    view, output = run['view'], f'{run["out"]}/output'
    if model == 'gr00t':
        options = dict(
            base_model_path=paths.weights(model) / 'GR00T-N1.7-3B', dataset_path=view,
            embodiment_tag='NEW_EMBODIMENT', modality_config_path=modality_config(run), num_gpus=run['world'],
            output_dir=output, max_steps=run['max_steps'], save_steps=run['max_steps'], save_total_limit=100,
            warmup_ratio=recipe['warmup_fraction'], weight_decay=recipe['weight_decay'],
            learning_rate=recipe['learning_rate'], global_batch_size=run['per_gpu_batch'] * run['world'],
            gradient_accumulation_steps=1, dataloader_num_workers=run['num_workers'], shard_size=1024,
            num_shards_per_epoch=100000, episode_sampling_rate=0.1)
        out = ['--tune_llm', '--tune_visual']
        for key, value in options.items():
            out += [f'--{key}', str(value)]
        return out + (['--resume_from_checkpoint'] if resume else [])
    if model == 'psi_zero':
        from training.psi_zero.arguments import build
        weights = paths.weights(model)
        return build(run, recipe, view, weights / 'psi-model/psi0/postpre.sonic1.1.unifolm.2609181726.40k',
                     weights / 'clip-vit-large-patch14', resume)
    expert, text = fastwam_files(run)
    values = {'output_dir': output, 'seed': run['seed'], 'batch_size': run['per_gpu_batch'],
              'max_steps': run['max_steps'], 'log_every': 20, 'save_every': run['max_steps'],
              'eval_every': run['eval_every'], 'num_workers': run['num_workers'], 'wandb.enabled': 'false',
              'gradient_accumulation_steps': 1, 'learning_rate': recipe['learning_rate'],
              'weight_decay': recipe['weight_decay'], 'data.train.dataset_dirs': json.dumps([str(view)]),
              'data.train.text_embedding_cache_dir': text, 'model.action_dit_pretrained_path': expert}
    if resume:
        values['resume'] = resume
    return [f'{k}={v}' for k, v in values.items()]


def launch_command(model, run, recipe, cluster, resume=None):
    """The command of one node."""
    arguments = training_arguments(model, run, recipe, resume)
    python = str(paths.python(model))
    if model == 'fastwam':
        launcher = [python, '-m', 'accelerate.commands.launch', '--config_file',
                    'scripts/accelerate_configs/accelerate_zero1_ds.yaml', '--deepspeed_multinode_launcher',
                    'standard', '--num_machines', cluster['nnodes'], '--machine_rank', cluster['node_rank'],
                    '--main_process_ip', cluster['master_addr'], '--main_process_port', cluster['master_port'],
                    '--num_processes', run['world'], '--module', 'training.fastwam.launch']
    else:
        launcher = [python, '-m', 'torch.distributed.run', '--nnodes', cluster['nnodes'], '--node_rank',
                    cluster['node_rank'], '--nproc_per_node', cluster['gpus_per_node'], '--master_addr',
                    cluster['master_addr'], '--master_port', cluster['master_port'], '--module',
                    'training.groot.launch' if model == 'gr00t' else 'training.psi_zero.launch']
    return [str(x) for x in [*launcher, *arguments]]
