"""The command line of Psi-Zero's scripts/train.py: the checkout's SONIC fine-tuning recipe
(scripts/train/psi0/finetune-real-sonic-psi0-2.8B-sonic1.1-robust.sh) with the benchmark's dimensions, cameras and
step count, without its native augmentation, validation and wandb."""
from __future__ import annotations

from pathlib import Path

HORIZON = 30
IMAGE = ('270', '480')
VLM_LAYERS = '3 5 8 10 12 14 17 19 21 23 26 28'.split()
RUN_NAME = 'hb'


def build(run, recipe, view, weights, clip, resume):
    view = Path(view)
    stats, state, action = view / 'meta/policy_stats.json', run['state_dim'], run['action_dim']
    batch = run['per_gpu_batch']
    out = [
        f'--seed={run["seed"]}', f'--exp={RUN_NAME}', f'--timestamp={RUN_NAME}',
        *([f'--train.resume_from_checkpoint={resume}'] if resume else []),
        '--train.name=finetune', f'--train.output_dir={run["out"]}/output',
        '--train.data_parallel=ddp', '--train.mixed_precision=bf16',
        f'--train.train_batch_size={batch}', f'--train.val_batch_size={batch}',
        '--train.max_checkpoints_to_keep=100', '--train.preserve_checkpoint_every=None',
        '--train.gradient_accumulation_steps=1', f'--train.learning_rate={recipe["learning_rate"]}',
        f'--train.max_training_steps={run["max_steps"]}', '--train.warmup_ratio=None',
        f'--train.warmup_steps={run["warmup_steps"]}', f'--train.checkpointing_steps={run["max_steps"]}',
        '--train.validation_steps=0', '--train.max_grad_norm=1.0', '--train.lr_scheduler_type=cosine',
        f'--train.lr_scheduler_kwargs.weight_decay={recipe["weight_decay"]}',
        '--train.lr_scheduler_kwargs.betas', '0.95', '0.999',
        f'--data.root_dir={view.parent}', '--data.train_repo_ids', view.name, '--data.val_repo_ids', view.name,
        f'--data.num_workers={run["num_workers"]}', '--data.prefetch_factor=4',
    ]
    out += [
        '--data.transform.repack.image-keys', *[f'observation.images.{c}' for c in run['cameras']],
        '--data.transform.repack.state-keys', 'observation.state', '--data.transform.repack.action-keys', 'action',
        '--data.transform.repack.dataset-name=humanoid_benchmark', '--data.transform.repack.instruction-key=task',
        f'--data.transform.repack.pad-action-dim={action}', f'--data.transform.repack.pad-state-dim={state}',
        f'--data.transform.repack.action-chunk-size={HORIZON}', '--data.transform.repack.state-temporal-jitter=0',
        f'--data.transform.repack.hb-body-dims={run["body_dims"]}',
        f'--data.transform.field.stat-path={stats}', '--data.transform.field.state-noise-std=0.0',
        '--data.transform.field.stat-action-keys', 'action',
        '--data.transform.field.stat-state-keys', 'observation.state',
        '--data.transform.field.action_norm_type=bounds', '--data.transform.field.no-use-norm-mask',
        '--data.transform.field.normalize-state',
        f'--data.transform.field.pad-action-dim={action}', f'--data.transform.field.pad-state-dim={state}',
        '--data.transform.model.no-img-aug', '--data.transform.model.no-view-aug',
        '--data.transform.model.resize.size', *IMAGE, '--data.transform.model.center_crop.size', *IMAGE,
    ]
    out += [
        f'--model.model_name_or_path={weights}', f'--model.pretrained-action-header-path={weights}',
        '--model.noise-scheduler=flow', '--model.train-diffusion-steps=1000', '--model.n_conditions=0',
        f'--model.action-chunk-size={HORIZON}', f'--model.action-exec-horizon={HORIZON}',
        f'--model.action-dim={action}', '--model.observation-horizon=1', f'--model.odim={state}',
        '--model.dropout=0.0', '--model.state-feature-dropout=0.0', '--model.state-drop-prob=0.0',
        '--model.view_feature_dim=2048', '--model.tune-vlm',
        f'--model.lang-backbone-lr={recipe["language_learning_rate"]}',
        f'--model.vision-tower-lr={recipe["vision_learning_rate"]}',
        f'--model.mm-projector-lr={recipe["projector_learning_rate"]}',
        '--model.gradient-checkpointing', '--model.no-use_film', '--model.qk-norm=rms_norm', '--model.combined-temb',
        '--model.num-blocks=12', '--model.vlm-layer-indices', *VLM_LAYERS,
        '--model.state-as-action-token', '--model.state-null-token',
        '--model.pooled-text-encoder=clip', f'--model.pooled-text-encoder-path={clip}',
        '--model.pooled-projection-dim=768', '--model.pooled-cache-path=clip_pooled_cache.pt',
        '--model.no-rtc', '--model.max-delay=8',
    ]
    return out
