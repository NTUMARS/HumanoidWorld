"""Fine-tune GR00T N1.7 with the data augmentation, in-training action MSE and checkpoint rule.

Started by training/train.py through torchrun. Nothing in the GR00T checkout is changed: this script replaces a few
methods at run time and then runs the checkout's own gr00t/experiment/launch_finetune.py with the given arguments.

* Images: during training GR00T's random crop, colour jitter and rotation are replaced by its deterministic evaluation
  resize / centre crop followed by the data augmentation, drawn once per sample for all cameras.
* State: the body joints get the augmentation's bias and noise before normalization. Hands, gravity and all action
  labels stay as recorded.
* Normalization is GR00T's own: 1st / 99th percentile to [-1, 1], clipped. Read the section about idle hands in
  training/README.md before using it on a one-handed task.
"""
from contextlib import nullcontext
import os
from pathlib import Path
import runpy
import shutil
import sys

import numpy as np
import torch

from evaluation.augmentation import transforms
from training.common import best, run as run_settings
from training.common.augment import worker_rng
from training.groot.layout import BODY, STATE

NOT_WEIGHTS = ('optimizer', 'scheduler', 'rng_state', 'global_step', 'latest', 'zero_to_fp32', 'scaler')


def install_augmentation(seed):
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor as Processor
    inputs, vision, call = Processor._get_vlm_inputs, Processor._apply_vlm_processing, Processor.__call__

    def get_vlm_inputs(self, image_keys, images, masks, image_transform, language):
        if not getattr(self, 'training', False):
            return inputs(self, image_keys, images, masks, image_transform, language)
        self._hb_views = len(image_keys)
        try:
            return inputs(self, image_keys, images, masks, self.eval_image_transform, language)
        finally:
            self._hb_views = None

    def apply_vlm_processing(self, images, language):
        views = getattr(self, '_hb_views', None)
        if views:
            if not isinstance(images, torch.Tensor):
                raise TypeError(f'expected an image tensor from the GR00T transform, got {type(images).__name__}')
            x = images.reshape(-1, views, *images.shape[1:]).float().div(255.0)
            x, _ = transforms.augment(x, worker_rng(seed))
            images = (x * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).reshape(images.shape)
        return vision(self, images, language)

    def process(self, messages):
        if getattr(self, 'training', False):
            states = messages[0]['content'].states
            for key in BODY:
                if key in states:
                    states[key] = transforms.perturb_joints(states[key], worker_rng(seed))
        return call(self, messages)

    Processor._get_vlm_inputs = get_vlm_inputs
    Processor._apply_vlm_processing = apply_vlm_processing
    Processor.__call__ = process


class Predictor:
    """The policy a checkpoint would be served with, built around the weights that are being trained."""

    def __init__(self, robot, processor_dir):
        self.groups, self.processor_dir = STATE[robot], processor_dir
        self.policy = self.model = None

    def _build(self):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from gr00t.policy.policy import BasePolicy
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(str(self.processor_dir))
        processor.eval()
        processor.validate_strict_action_padding_mask(self.model.config)
        tag = EmbodimentTag.NEW_EMBODIMENT
        policy = Gr00tPolicy.__new__(Gr00tPolicy)  # its constructor would load the weights from disk
        BasePolicy.__init__(policy, strict=True)
        policy.model, policy.processor, policy.embodiment_tag = self.model, processor, tag
        policy.modality_configs = {k: v for k, v in processor.get_modality_configs()[tag.value].items()
                                   if k != 'rl_info'}
        policy.collate_fn = processor.collator
        policy.language_key = policy.modality_configs['language'].modality_keys[0]
        self.policy = policy

    def _observation(self, q):
        from gr00t.data.utils import parse_observation_gr00t
        config = self.policy.modality_configs
        obs = {f'state.{k}': np.asarray(q['state'][slice(*self.groups[k])], np.float32)[None]
               for k in config['state'].modality_keys}
        obs.update({f'video.{k}': q['images'][k][None] for k in config['video'].modality_keys})
        obs[self.policy.language_key] = q['prompt']
        return parse_observation_gr00t(obs, config)

    def __call__(self, batch):
        if self.policy is None:
            self._build()
        single = [self._observation(q) for q in batch]
        merged = {m: {k: np.concatenate([s[m][k] for s in single]) if isinstance(v, np.ndarray)
                      else sum((s[m][k] for s in single), []) for k, v in values.items()}
                  for m, values in single[0].items()}
        autocast = torch.autocast('cuda', dtype=torch.bfloat16) if torch.cuda.is_available() and \
            next(self.model.parameters()).dtype != torch.bfloat16 else nullcontext()
        with autocast:
            action, _ = self.policy.get_action(merged)
        keys = self.policy.modality_configs['action'].modality_keys
        return np.concatenate([np.asarray(action[k], np.float64) for k in keys], axis=-1)


def install_monitor(run):
    from gr00t.experiment.trainer import Gr00tTrainer
    from transformers import TrainerCallback

    class Monitoring(TrainerCallback):
        def __init__(self):
            self.predictor = self.loop = self.best_step = self.save_only_model = None

        def on_step_end(self, args, state, control, model=None, **kwargs):
            step = int(state.global_step)
            if self.loop is None:
                from training.common.inloop import from_run
                self.predictor = Predictor(run['robot'], Path(args.output_dir) / 'processor')
                self.loop = from_run(run, self.predictor)
            decision = None
            if self.loop.due(step):
                self.predictor.model = model
                decision = self.loop.evaluate(step, model)
            planned = self.loop.monitor.is_planned(step)
            control.should_save = bool(planned or (decision and decision.best))  # replaces the interval saves
            if decision and decision.best:
                self.best_step = step
                if not planned:  # only the weights are needed for `best`
                    self.save_only_model, args.save_only_model = args.save_only_model, True
            if decision and decision.stop:
                control.should_training_stop = True
                if state.is_world_process_zero:
                    best.write_stop(run['out'], self.loop.monitor.stop_record(step))
            return control

        def on_save(self, args, state, control, **kwargs):
            step = int(state.global_step)
            if self.save_only_model is not None:
                args.save_only_model, self.save_only_model = self.save_only_model, None
            if self.best_step == step and state.is_world_process_zero:
                checkpoint, staging = Path(args.output_dir) / f'checkpoint-{step}', Path(run['out']) / 'best.partial'
                shutil.rmtree(staging, ignore_errors=True)
                if self.loop.monitor.is_planned(step):  # the planned checkpoint stays; link its weight files
                    shutil.copytree(checkpoint, staging, copy_function=os.link,
                                    ignore=lambda _, names: [n for n in names if n.startswith(NOT_WEIGHTS)])
                else:
                    os.replace(checkpoint, staging)
                    for path in list(staging.iterdir()):
                        if path.name.startswith(NOT_WEIGHTS):
                            shutil.rmtree(path) if path.is_dir() else path.unlink()
                best.publish(staging, run['out'], step, self.loop.monitor.best[0])
            return control

    train = Gr00tTrainer.train

    def train_with_monitoring(self, *args, **kwargs):
        # added here, not in the constructor: it must run after GR00T's own callback, which copies the processor and
        # config files into every new checkpoint
        self.add_callback(Monitoring())
        return train(self, *args, **kwargs)

    Gr00tTrainer.train = train_with_monitoring


def main():
    run = run_settings.current()
    install_augmentation(run['aug_seed'])
    install_monitor(run)
    entry = Path(run['upstream']) / 'gr00t/experiment/launch_finetune.py'
    sys.argv = [str(entry), *sys.argv[1:]]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
