"""Train FastWAM on the benchmark data with its augmentation, in-training action MSE and checkpoint rule.

Started by training/train.py through accelerate with key=value arguments (Hydra overrides). Nothing in the FastWAM
checkout is changed: a few methods are replaced at run time and the checkout's own runtime.run_training does the rest.

* Images: the data augmentation runs on the 5 resized frames of both cameras before they are placed side by side.
  Frame 0 is the observation; the later frames are the video target and get no sensor noise, blur or compression.
* State: the body joints get the augmentation's bias and noise before normalization.
* Normalization: normalization.py (--norm native keeps FastWAM's own statistics).

`--write-model-config FILE` only writes the resolved model section, which the checkout's
scripts/preprocess_action_dit_backbone.py needs.
"""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from training.common import best, run as run_settings
from training.fastwam import config, normalization


def install_augmentation(seed, body_dims):
    from evaluation.augmentation import transforms
    from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
    from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
    from training.common.augment import sample_rng
    preprocess, getitem = FastWAMProcessor.preprocess, BaseLerobotDataset.__getitem__

    def preprocess_augmented(self, data):
        if self.is_train:
            state = data['state']['default'].clone()
            joints = state[..., :body_dims].detach().cpu().numpy()
            state[..., :body_dims] = torch.from_numpy(transforms.perturb_joints(joints, sample_rng(seed))).to(state.dtype)
            data['state']['default'] = state
        return preprocess(self, data)

    def getitem_augmented(self, index):
        sample = getitem(self, index)
        if self.processor is not None and self.processor.is_train and 'pixel_values' in sample:
            pixels = sample['pixel_values']  # (cameras, frames, 3, H, W) or (frames, 3, H, W), 0..1 or 0..255
            x = (pixels if pixels.ndim == 5 else pixels[None]).permute(1, 0, 2, 3, 4).float()
            scale = 255.0 if float(x.max()) > 1.5 else 1.0
            observation = torch.zeros(len(x), dtype=torch.bool)
            observation[0] = True
            y, _ = transforms.augment((x / scale).clamp(0, 1), sample_rng(seed, index), observation)
            y = (y * scale).permute(1, 0, 2, 3, 4)
            sample['pixel_values'] = (y if pixels.ndim == 5 else y[0]).to(pixels.dtype)
        return sample

    FastWAMProcessor.preprocess = preprocess_augmented
    BaseLerobotDataset.__getitem__ = getitem_augmented


def install_normalization(layout, out):
    from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
    native = BaseLerobotDataset.get_dataset_stats

    def get_dataset_stats(self, *args, **kwargs):
        stats = native(self, *args, **kwargs)
        changes = normalization.apply(stats, layout)
        if run_settings.rank() == 0:
            (Path(out) / 'normalization_changes.json').write_text(json.dumps(changes, indent=1) + '\n')
            run_settings.say('normalization:', len(changes), 'hand / gravity values with other bounds than the data, '
                             'see normalization_changes.json')
        return stats

    BaseLerobotDataset.get_dataset_stats = get_dataset_stats


class Predictor:
    """FastWAM's action-only inference (model.infer_action) with the inputs of the training dataset."""

    def __init__(self, cfg):
        self.cfg, self.model, self.texts = cfg, None, {}

    def prepare(self, queries):
        from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from hydra.utils import instantiate
        data = self.cfg.data.train
        self.processor = instantiate(data.processor).eval()
        self.processor.set_normalizer_from_stats(
            load_dataset_stats_from_json(str(Path(self.cfg.output_dir) / 'dataset_stats.json')))
        size = dict(img_w=data.video_size[1], img_h=data.video_size[0])
        self.image_steps = [ResizeSmallestSideAspectPreserving(args=size), CenterCrop(args=size),
                            Normalize(args=dict(mean=0.5, std=0.5))]
        self.cameras = [m['key'] for m in self.processor.shape_meta['images']]
        for prompt in {q['prompt'] for q in queries}:
            self._text(prompt)

    def _text(self, instruction):
        import hashlib
        from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        if instruction not in self.texts:
            data = self.cfg.data.train
            name = hashlib.sha256(DEFAULT_PROMPT.format(task=instruction).encode()).hexdigest()
            stored = torch.load(Path(data.text_embedding_cache_dir) / f'{name}.t5_len{data.context_len}.wan22ti2v5b.pt',
                                map_location='cpu')
            context, mask = stored['context'].clone(), stored['mask'].bool()
            context[~mask] = 0.0
            self.texts[instruction] = context, torch.ones_like(mask)
        return self.texts[instruction]

    def _image(self, images):
        views = []
        for camera in self.cameras:
            x = torch.from_numpy(np.ascontiguousarray(images[camera])).permute(2, 0, 1)[None]
            for transform in self.processor.val_transforms:
                x = transform(x)
            views.append(x)
        x = torch.cat(views, dim=-1)
        for step in self.image_steps:
            x = step(x)
        return x

    def _infer(self, q):
        state = {'state': {'default': torch.as_tensor(np.asarray(q['state'], np.float32))[None]}}
        state = self.processor.normalizer.forward(self.processor.action_state_transform(state))
        context, mask = self._text(q['prompt'])
        out = self.model.infer_action(
            prompt=None, input_image=self._image(q['images']).to(self.model.device, self.model.torch_dtype),
            action_horizon=int(self.cfg.data.train.num_frames) - 1, proprio=state['state']['default'], context=context,
            context_mask=mask, text_cfg_scale=1.0, num_inference_steps=int(self.cfg.eval_num_inference_steps), seed=42,
            rand_device='cpu', tiled=False)
        action = out['action'] if out['action'].ndim == 3 else out['action'][None]
        normalizer = self.processor.normalizer.normalizers['action']['default']
        return normalizer.backward(action.to('cpu', torch.float32)).numpy()[0]

    def __call__(self, batch):
        return np.stack([np.asarray(self._infer(q), np.float64) for q in batch])


class PlannedSteps(int):
    """Takes the place of the trainer's integer `save_every`: `step % save_every == 0` holds at the planned steps."""

    def __new__(cls, steps):
        self = super().__new__(cls, 1)
        self.steps = frozenset(steps)
        return self

    def __rmod__(self, step):
        return 0 if int(step) in self.steps else 1


def save_best(trainer, run, step, nmse):
    accelerator, staging = trainer.accelerator, Path(run['out']) / 'best.partial'
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        shutil.rmtree(staging, ignore_errors=True)
        (staging / 'checkpoints/weights').mkdir(parents=True)  # the layout of output_dir
        accelerator.unwrap_model(trainer.model).save_checkpoint(
            str(staging / f'checkpoints/weights/step_{step:06d}.pt'), optimizer=None, step=step)
        for name in ('config.yaml', 'dataset_stats.json'):
            shutil.copy2(Path(trainer.cfg.output_dir) / name, staging / name)
        best.publish(staging, run['out'], step, nmse)
    accelerator.wait_for_everyone()


def install_monitor(run):
    from fastwam.trainer import Wan22Trainer as Trainer
    from training.common.inloop import from_run
    init = Trainer.__init__

    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs)
        # the last step is always saved by the native loop
        self.save_every = PlannedSteps(s for s in run['save_steps'] if s < run['max_steps'])
        self.eval_every = run['eval_every']
        self.hb_predictor = Predictor(self.cfg)
        self.hb_loop = from_run(run, self.hb_predictor, self.hb_predictor.prepare)

    def evaluate(self):  # replaces the native one, which generates a video for one sample
        step = int(self.global_step)
        if not self.hb_loop.due(step):
            return None
        self.hb_predictor.model = model = self.accelerator.unwrap_model(self.model)
        decision = self.hb_loop.evaluate(step, model)
        if decision and decision.best:
            save_best(self, run, step, self.hb_loop.monitor.best[0])
        if decision and decision.stop:
            self.max_steps = step  # the native loop saves a checkpoint and returns
            if self.accelerator.is_main_process:
                best.write_stop(run['out'], self.hb_loop.monitor.stop_record(step))
        return None

    Trainer.__init__, Trainer.evaluate = initialize, evaluate


def main():
    run, arguments = run_settings.current(), sys.argv[1:]
    model_config = None
    if arguments[:1] == ['--write-model-config']:
        model_config, arguments = arguments[1], arguments[2:]
    cfg = config.compose(run['upstream'], config.layout(run['cameras'], run['state_dim'], run['action_dim']),
                         config.parse(arguments))
    if model_config:
        from omegaconf import OmegaConf
        Path(model_config).write_text(OmegaConf.to_yaml(cfg.model, resolve=True))
        return
    install_augmentation(run['aug_seed'], run['body_dims'])
    if run['norm'] == 'range':
        layout = json.loads((Path(run['view']) / 'meta/policy_layout.json').read_text(encoding='utf-8'))
        install_normalization(layout, run['out'])
    install_monitor(run)
    os.makedirs(cfg.output_dir, exist_ok=True)
    from fastwam.runtime import run_training
    run_training(cfg)


if __name__ == '__main__':
    main()
