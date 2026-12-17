"""Fine-tune Psi-Zero with the data augmentation, in-training action MSE and checkpoint rule.

Started by training/train.py through torchrun. Nothing in the Psi-Zero checkout is changed: this script registers the
benchmark config, replaces a few trainer methods at run time and runs the checkout's own scripts/train.py.

* Action head: the published weights have 80 action and 45 state values; the benchmark has 76 / 44 on G1 and 75 (82) /
  78 on H2. Every tensor whose shape still matches is loaded and only the input and output projections start new. The
  checkout would otherwise keep nothing but the transformer blocks. The set of new tensors must be the expected one.
* Loss weights: the trainer asserts that 1/D summed D times is exactly 1.0 in float32, which fails for some D.
* Checkpoints: written at the planned steps only; the optimizer state is kept for the newest one.
"""
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import sys

import numpy as np
import torch

from training.common import best, run as run_settings
from training.common.inloop import from_run, temporary_attributes

PUBLISHED = dict(action=80, state=45, horizon=30)  # psi0/postpre.sonic1.1.unifolm.2609181726.40k


def new_tensors(action_dim, state_dim, horizon):
    """The action-head tensors that cannot come from the published weights."""
    new = set()
    if action_dim != PUBLISHED['action']:
        new |= {'action_proj_in.ac_proj.0.weight', 'action_proj_in.ac_proj.0.bias', 'action_proj_in.ac_proj.2.weight',
                'action_proj_out.linear.weight', 'action_proj_out.linear.bias'}
    if state_dim != PUBLISHED['state']:
        new.add('obs_proj._obs_proc.1.weight')
    if horizon != PUBLISHED['horizon']:
        new.add('action_proj_in.dec_pos')
    return new


def load_action_head(header, weights, reconcile, expected):
    from safetensors.torch import load_file
    published = load_file(os.path.join(weights, 'action_header.safetensors'))
    matching = reconcile(published)  # the checkout's own conversion; it skips tensors of another shape
    header.load_state_dict(matching, strict=False)
    new = set(header.state_dict()) - set(matching)
    if new != set(expected):
        raise RuntimeError(f'newly initialized action-head tensors {sorted(new)}, expected {sorted(expected)}')
    return sorted(new), len(matching)


def install_trainer(run):
    from psi.models.psi0 import Psi0Model
    from psi.trainers import finetune, trainer as base
    Trainer, log = finetune.FinetuneTrainer, finetune.overwatch
    init, save, write_log = Trainer.__init__, Trainer.save_checkpoint, base.Trainer.log
    planned = set(run['save_steps'])

    def initialize(self, cfg, device):
        dim = cfg.model.action_dim
        if torch.full((dim,), 1.0 / dim, dtype=torch.float32, device=device).sum() == 1.0:
            return init(self, cfg, device)
        cfg.model.action_dim = 64  # 64 / 64 is exact; only the loss weights and ac_dim depend on it here
        try:
            init(self, cfg, device)
        finally:
            cfg.model.action_dim = dim
        self.ac_dim = dim
        self.loss_w = torch.full((dim,), 1.0 / dim, dtype=torch.float32, device=self.device)

    def init_models(self):
        cfg = self.model_cfg
        vlm = self.init_qwen3vl_models()
        self.model = Psi0Model(model_cfg=cfg, vlm_model=vlm)
        new, loaded = load_action_head(self.model.action_header, cfg.pretrained_action_header_path,
                                       self._reconcile_action_header_state_dict,
                                       new_tensors(cfg.action_dim, cfg.odim, cfg.action_chunk_size))
        log.info(f'[hb] action head: {loaded} tensors loaded, new: {new}')
        self.apply_vlm_trainability()

    def should_save(completed_step, checkpointing_steps, max_training_steps):
        return completed_step in planned or completed_step == max_training_steps

    def save_checkpoint(self, global_step):
        path = save(self, global_step)
        if self.accelerator.is_main_process:
            for old in (Path(self.project_dir) / 'checkpoints').glob('ckpt_*'):
                if old.name == f'ckpt_{global_step}':
                    continue
                for item in old.iterdir():
                    if re.match(r'(optimizer|scheduler|random_states|scaler)', item.name):
                        shutil.rmtree(item) if item.is_dir() else item.unlink()
        self.accelerator.wait_for_everyone()
        return path

    def log_metrics(self, metrics, start_time=None):
        write_log(self, metrics, start_time)
        step = int(getattr(self, 'global_step', 0))
        if self.accelerator.is_main_process and step % 20 == 0:
            row = {k: v.item() if torch.is_tensor(v) and v.numel() == 1 else v for k, v in metrics.items()}
            row = {k: float(v) for k, v in row.items() if isinstance(v, (int, float)) and math.isfinite(v)}
            with open(Path(run['out']) / 'train_log.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(dict(row, step=step)) + '\n')

    Trainer.__init__, Trainer.init_models, Trainer.save_checkpoint = initialize, init_models, save_checkpoint
    base.Trainer.log = log_metrics
    base.should_save_training_checkpoint = should_save  # scripts/train.py imports it by name afterwards


class Predictor:
    """The deployment path (psi/deploy, without augmentation) around the weights that are being trained."""

    def __init__(self, trainer, cameras):
        self.trainer, self.cameras, self.model = trainer, cameras, None
        self.cfg = trainer.cfg.model
        self.field, self.images = trainer.cfg.data.transform.field, trainer.cfg.data.transform.model

    def prepare(self, queries):
        from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
        from torchvision.transforms import v2
        from transformers import AutoProcessor
        self.resize = v2.Compose([self.images.resize(), self.images.center_crop()])
        self.processor = AutoProcessor.from_pretrained(self.cfg.model_name_or_path)
        self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=self.cfg.train_diffusion_steps)
        missing = {q['prompt'].lower() for q in queries} - set(self.trainer._pooled_cache)
        if missing:
            raise KeyError(f'instructions without a CLIP embedding: {sorted(missing)[:2]}')

    def __call__(self, batch):
        from PIL import Image
        device = next(self.model.parameters()).device
        views = [[self.resize(Image.fromarray(q['images'][c])) for c in self.cameras] for q in batch]
        states = np.stack([np.asarray(self.field.normalize_state_func(np.asarray(q['state'], np.float32)), np.float32)
                           for q in batch])
        prompts = [q['prompt'].lower() for q in batch]
        # what Psi0Model.from_pretrained attaches to a model that is loaded for deployment
        with temporary_attributes(self.model, vlm_processor=self.processor, noise_scheduler=self.scheduler,
                                  action_horizon=int(self.cfg.action_chunk_size), action_dim=int(self.cfg.action_dim),
                                  device=device):
            actions = self.model.predict_action(
                observations=views, states=torch.from_numpy(states[:, None]).to(device), traj2ds=None,
                instructions=prompts, num_inference_steps=10,
                pooled_projections=torch.stack([self.trainer._pooled_cache[p] for p in prompts]).to(device))
        return np.stack([np.asarray(self.field.denormalize(a), np.float64) for a in actions.float().cpu().numpy()])


def save_best(trainer, run, step, nmse):
    accelerator, staging = trainer.accelerator, Path(run['out']) / 'best.partial'
    if accelerator.is_main_process:
        shutil.rmtree(staging, ignore_errors=True)
    accelerator.wait_for_everyone()
    accelerator.save_model(trainer.model, str(staging), max_shard_size='100GB')
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        for name in ('argv.txt', 'run_config.json', 'clip_pooled_cache.pt'):  # needed to load the weights
            if (Path(trainer.project_dir) / name).is_file():
                shutil.copy2(Path(trainer.project_dir) / name, staging / name)
        best.publish(staging, run['out'], step, nmse)
    accelerator.wait_for_everyone()


def install_monitor(run):
    from psi.trainers.finetune import FinetuneTrainer as Trainer
    train_step = Trainer.step

    def step(self, batch_input, global_step, local_step):
        out = train_step(self, batch_input, global_step, local_step)
        if not out[0]:
            return out
        if getattr(self, 'hb_loop', None) is None:
            self.hb_predictor = Predictor(self, run['cameras'])
            self.hb_loop = from_run(run, self.hb_predictor, self.hb_predictor.prepare)
        done = int(global_step) + 1
        if self.hb_loop.due(done):
            self.hb_predictor.model = model = self.unwrap_model()
            decision = self.hb_loop.evaluate(done, model)
            if decision and decision.best:
                save_best(self, run, done, self.hb_loop.monitor.best[0])
            if decision and decision.stop:
                self.cfg.train.max_training_steps = done  # the native loop saves a checkpoint and ends here
                if self.accelerator.is_main_process:
                    best.write_stop(run['out'], self.hb_loop.monitor.stop_record(done))
        return out

    Trainer.step = step


def main():
    run = run_settings.current()
    from training.psi_zero import config
    sys.modules['psi.config.train.hb_config'] = config
    install_trainer(run)
    install_monitor(run)
    entry = Path(run['upstream']) / 'scripts/train.py'
    sys.argv = [str(entry), 'hb_config', *sys.argv[1:]]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
