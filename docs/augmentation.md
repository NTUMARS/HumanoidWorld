# Data augmentation

The benchmark trains every model with the same data augmentation. It acts on the camera images and on the measured
body joints of the state. It is applied while training, on every sample, and never to the action labels. This page
describes what it does and how to use it in your own training code.

The code is in [`evaluation/augmentation/`](../evaluation/augmentation/). `transforms.py` holds the two functions that do
the work, and `__init__.py` offers the entry points used by the training code of the benchmark.

## Images

One call handles one training sample, which is a tensor `x` of shape `[T, V, 3, H, W]` with values in `[0, 1]`
(`T` frames, `V` cameras). The effects below are drawn independently for every call. Each one has a usual range, and one
effect, chosen uniformly from the 15, has its magnitude range widened to 1.5 times around the identity for this sample. The probabilities stay the same.

| effect | draw | scope |
| --- | --- | --- |
| exposure | `2^e`, e in [-0.22, 0.22] | all cameras and frames |
| contrast | factor in [0.88, 1.12] | all cameras and frames |
| saturation | factor in [0.76, 1.24] | all cameras and frames |
| hue | shift in [-0.015, 0.015] | all cameras and frames |
| gamma | exponent in [0.89, 1.11] | all cameras and frames |
| colour temperature | red gain `1 + d`, blue gain `1 - d`, d in [-0.066, 0.066] | all cameras and frames |
| rotation and zoom | rotation in [-1.5, 1.5] degrees, zoom `1 + 0.015 * abs(angle) + u`, u in [0, 0.02] | per camera, fixed over time |
| light patches | probability 0.3, one or two Gaussian blobs per camera, gain in [0.7, 1.3] | per camera, fixed over time |
| white balance | probability 0.3, gain in [0.9, 1.1] on one colour channel | per camera, fixed over time |
| noise | probability 0.5, Gaussian, standard deviation 4 / 255 | observation frames |
| Gaussian blur | probability 0.15, sigma in [0.25, 0.65] | observation frames |
| JPEG | probability 0.35, quality in [70, 95] | observation frames |
| motion blur | probability 0.15, length in [3, 7] pixels, any direction | observation frames |
| sharpening | probability 0.15, amount in [0.2, 0.6] | observation frames |
| defocus | probability 0.1, disk radius in [1, 2] pixels | observation frames |

The motion blur length and the defocus radius are given for images of height 224 and scale with `H / 224`. The sensor effects (noise, blurs,
sharpening, JPEG, defocus) apply only to observation frames. An `obs_mask` marks the frames of a sample that are future
image targets. These receive the colour, geometry, light and white balance effects of their camera and none of the
sensor effects.

## State

Only the leading body joint angles, in radians, are changed, and before normalization.

* Each joint gets one bias, drawn uniformly in [-2, 2] degrees per sample and shared by all frames of the sample.
* Every value gets Gaussian noise with a standard deviation of 0.25 degrees, clipped at three standard deviations.

The largest change of one joint is 2.75 degrees. The body joints are the first 29 values of the G1 state (44 values
in total) and the first 31 values of the H2 state (78 values in total, including the head). Measured hands, projected
gravity and all action labels are left as recorded. The state has no joint velocities, no delay and no dropped history.

## What stays off

The native image augmentation of each model (random crop, shift, colour jitter, rotation) is switched off, and the
augmentation above takes its place. Evaluation, offline checks and rollouts use none of it. They use the model's own
resize, the same input layout and the same normalization.

## Use it in your own training code

```python
import numpy as np
from evaluation.augmentation import augment_frames_uint8, perturb_body

rng = np.random.default_rng(seed)

# frames: uint8 array (V, H, W, 3), the cameras of one time step
frames, params = augment_frames_uint8(frames, rng=rng)

# state: array (..., D) with the body joints first, body_dims = 29 for G1 and 31 for H2
state = perturb_body(state, body_dims=29, rng=rng)
```

* `augment_images(x, obs_mask=None, rng=None)` takes the float tensor `[T, V, 3, H, W]` and returns the augmented tensor
  and the drawn parameters. `augment_frames_uint8` is the same for one time step of uint8 frames.
* Call each function once per training sample, after the model's own deterministic resize and crop and before its
  normalization.
* Without `rng`, every process uses its own generator, created from its process id and the system entropy, so that
  DataLoader workers draw different values. Pass your own `numpy` generator for a reproducible stream. The
  benchmark trainers derive it from the training seed, the sample index and the worker
  ([training/common/augment.py](../training/common/augment.py)).
* The JPEG effect depends on the Pillow version, so pin it when you compare runs.

## In the benchmark's trainers

| trainer | where the augmentation is applied |
| --- | --- |
| ACT, FLASH, ODE, FM-DiT, DP ([evaluation/baselines/train.py](../evaluation/baselines/train.py)) | in the dataset class, on by default. `--augmentation off` switches it off and is recorded in `run.json` and the checkpoints. |
| GR00T N1.7 ([training/groot/launch.py](../training/groot/launch.py)) | replaces the upstream image transforms, and perturbs the body joints of the state |
| Psi-Zero ([training/psi_zero/config.py](../training/psi_zero/config.py)) | after the native resize and centre crop, and on the body joints of the state |
| FastWAM ([training/fastwam/launch.py](../training/fastwam/launch.py)) | on the resized frames of both cameras before they are placed side by side, and on the body joints of the state |

Before the first step, the baseline trainer reads training samples through the augmented and the plain path and checks
that only the body joints change, by at most 2.75 degrees, that the action rows are identical and that the images
change. The result is stored in `run.json`.
