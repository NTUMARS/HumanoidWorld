# Training on the benchmark data

This folder trains the baselines of the benchmark: three large models (GR00T N1.7, Psi-Zero, FastWAM) through pinned,
unmodified upstream checkouts, and the small ones (ACT, DP, FM-DiT, FLASH, ODE) of `evaluation/baselines/`.

**It is one example of how to use the data, not a requirement.** Train your own model with your own code and your own
choices, then evaluate it with an adapter ([evaluation/README.md](../evaluation/README.md#train-or-register-your-own-policy)).
Whatever you train, read the next section first.

## Data preparation

* **Pause trimming.** The dataset revisions pinned in the task configurations have the frames in which nothing
  changes trimmed (stall trimming), so that the recordings contain the motion of the task. The tool is
  [stall_trim/](stall_trim/README.md). It works on any LeRobot v2.1 dataset and removes the stretches in which the image,
  the command and the measured motion are all unchanged.
* **Training.** The released datasets were used to train the reference policies of the benchmark: ACT, FLASH, ODE, GR00T
  N1.7, Psi-Zero and FastWAM. Their checkpoints are listed in [G1_MODELS.md](../evaluation/G1_MODELS.md).
* **Augmentation.** Training uses the data augmentation ([docs/augmentation.md](../docs/augmentation.md), code in `evaluation/augmentation/`). It applies image effects (colour, geometry, lighting, white balance and sensor effects) and
  a small bias and noise on the body joint angles. The hands, the projected gravity and the action labels are not
  changed.
* **Recorded values.** State and action values are stored as recorded, without rounding, masking, filtering or
  normalization, so that each user can apply the normalization that suits the model. The next section describes one
  property of the recorded values that matters for normalization.

### Idle hands and normalization

**Observation.** In training and evaluating the reference policies we observed that some models, for example FM-DiT
(task B6) and FastWAM (task B7b), produced deviating whole-body actions in closed loop when they were normalized with
the range observed in the data. The robot lost its balance within the first seconds of a rollout, while the training
loss and the open-loop error were normal. The cause is the combination of the idle-hand values and the normalization,
described below.

**Idle-hand values.** In many tasks the expert uses one hand. The other hand is commanded to hold a fixed pose for the
whole dataset, so its commanded value is constant. Its measured joint values vary slightly around the command. The
reported value is the joint angle of the simulated hand, which a PD controller holds at the command, plus the
compression of the drive under the applied torque. While the body and the arm move, the loads on the finger joints
change a little, which changes the joint angle, the torque and therefore the reported value. Over a complete dataset
this variation covers a range of about 0.0001 to 0.001, on a scale where the full motion is 1. Example, the left index finger in task `a30` (150 episodes)
has a measured minimum of 0.99992, a maximum of 1.00000 and a range of 0.00008. Its commanded value is exactly 1.0 in
every frame, so its range is 0.

The projected gravity behaves similarly on tasks where the robot stays upright. Its z component stays close to its
upright value and covers a range of 0.003 to 0.015.

**Normalization.** Min / max normalization, or normalization by the 1 % and 99 % quantiles, maps each value to [-1, 1]
by multiplying it by `2 / range`. For a value with a very small range the factor is large, 24,368 for the finger above.
A deviation of 0.001 at deployment, small in physical units, then becomes an input of about 24, while the inputs seen in
training never exceeded 1. For a value whose range is 0, many normalizers use a scale of 1, and a deviation in the
model's output for that value reaches the robot unscaled. The resulting motion of the idle hand and the out-of-range
input affect the predicted actions of the whole body. This is the cause of the observation above.

For these values we recommend normalizing with a fixed reference range, such as the physical range of the joint, instead
of the range observed in the data. The normalized input then stays within the range seen in training when the idle hand
is at a slightly different position at deployment, and the output for the idle hand stays at its constant command.

### Check a dataset

```bash
python training/check_data.py data/a30                                        # a task's dataset
python training/check_data.py /path/to/dataset --contract g1_sonic_cmd        # any LeRobot v2.1 dataset
```

It reads only `meta/` and lists every state and action value with a range below 0.02, with the factor min / max
normalization would apply to it. The first four columns of the table count the values of each hand with a range below
0.02. The last column is the largest factor `2 / range` among the measured hand values that do change. Body joints
and the SONIC motion token are not affected.

| task | left hand, measured | right hand, measured | left hand, command | right hand, command | largest factor |
| --- | --- | --- | --- | --- | --- |
| `a1` | 0 / 6 | 4 / 6 | 0 / 6 | 5 / 6 | 3,156 |
| `a2` | **6 / 6** | 1 / 6 | **6 / 6** | 1 / 6 | 149,131 |
| `a3` | 5 / 6 | 0 / 6 | **6 / 6** | 1 / 6 | 9,423 |
| `a4` | **6 / 6** | 1 / 6 | **6 / 6** | 1 / 6 | 34,916 |
| `a5` | 1 / 6 | 0 / 6 | 2 / 6 | 2 / 6 | 1,478 |
| `a7` | **6 / 6** | 0 / 6 | **6 / 6** | 0 / 6 | 7,576 |
| `a8` | 5 / 6 | 0 / 6 | **6 / 6** | 1 / 6 | 33,622 |
| `a9` | **6 / 6** | **6 / 6** | **6 / 6** | **6 / 6** | 883,011 |
| `a10` | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | - |
| `a11` | 5 / 6 | 0 / 6 | **6 / 6** | 0 / 6 | 6,647 |
| `a12` | 0 / 6 | 0 / 6 | **6 / 6** | **6 / 6** | - |
| `a20` | 5 / 6 | 0 / 6 | **6 / 6** | 0 / 6 | 9,057 |
| `a29` | 1 / 6 | **6 / 6** | **6 / 6** | **6 / 6** | 17,137 |
| `a30` | **6 / 6** | 0 / 6 | **6 / 6** | 0 / 6 | 31,745 |
| `b1` | 0 / 6 | 0 / 6 | 0 / 6 | **6 / 6** | - |
| `b5` | 0 / 6 | 0 / 6 | 1 / 6 | 1 / 6 | - |
| `b6` | 5 / 6 | 1 / 6 | **6 / 6** | 1 / 6 | 7,576 |
| `b7a` | 0 / 6 | 0 / 6 | 0 / 6 | **6 / 6** | - |
| `b7b` | **6 / 6** | 0 / 6 | **6 / 6** | 0 / 6 | 170,327 |
| `b8` | **6 / 6** | 0 / 6 | **6 / 6** | 0 / 6 | 14,507 |
| `b17` | 0 / 6 | 1 / 6 | 5 / 6 | 5 / 6 | 235 |
| `c6` | 3 / 6 | 0 / 6 | 5 / 6 | 0 / 6 | 2,529 |
| `h2_a17_bottle` | 0 / 22 | 0 / 22 | 2 / 22 | 0 / 22 | - |
| `h2_a18_pour` | 18 / 22 | 1 / 22 | **22 / 22** | 2 / 22 | 31,190 |

The table describes the dataset revisions we used. Run the check on the revision you train on.

### Recommended handling

Apply the handling as a data pre-processing step before training, and apply the same step to the robot's live values at
deployment. The choice of method is yours. The options below can be used alone or together.

| option | how | note |
| --- | --- | --- |
| Use the physical range | normalize hands with [0, 1] (Inspire) or the joint limits (Sharpa) instead of the data's range | the recorded variation stays small after normalization |
| Set a minimum range | `scale = 2 / max(range, 0.02)` | usually one line; choose the floor in raw units |
| Treat nearly constant values as constants | input 0 after normalization; output replaced by the training value | also keeps the idle hand's command constant |
| Omit them | drop or mask the values in the model's input and loss | send the training value as the command for that hand |
| Clip the normalized input | for example to [-5, 5] | bounds the input range |
| Add noise to the measured hands in training | a standard deviation larger than the recorded variation | the model becomes insensitive to these values |
| Override at deployment | replace the affected inputs, and the idle hand's command, with their training values | can be applied to a model that is already trained |

Notes on the handling:

* Handle inputs and outputs.
* Use the same normalization in training and deployment, and save it with the checkpoint.
* Check the threshold of the normalizer. A rule such as "ignore values with a range below 1e-4" does not cover a range
  of 2e-4. Check also how an ignored output is handled, so that the raw model output is not sent to the robot.
* A threshold of 0.02 also covers the gravity z component on several tasks. Check that holding it constant suits the
  model.
* Closed-loop rollouts early in training are the most direct check of the pre-processing.

## Quick start

Requirements: Linux x86-64, `git`, [`uv`](https://docs.astral.sh/uv/), NVIDIA GPUs. Run everything from the repository
root. `bash install.sh` (the simulator and the evaluation) also creates the environment used here; to train only:

```bash
uv venv .venvs/baselines --python 3.12
uv pip install --python .venvs/baselines/bin/python \
    --index-strategy unsafe-best-match -r evaluation/policy/envs/baselines.txt
```

Downloads of private datasets need a Hugging Face token in `HF_TOKEN` or an earlier `hf auth login`.

```bash
PY=.venvs/baselines/bin/python
$PY training/train.py --list                                  # tasks with data, models

# a small model, one GPU
$PY training/train.py --task a30 --model act --name first -- --norm range

# a large model: install once, prepare the data once, train
$PY training/install.py gr00t                                 # or psi_zero, fastwam
$PY training/train.py --task a30 --model gr00t --prepare
$PY training/train.py --task a30 --model gr00t --name first   # one node with 8 GPUs
```

`--norm range` is an optional normalization for the small models: moving hand values use the physical range [0, 1], and hand
and gravity values with a range below 0.02 are held constant ([normalization.py](../evaluation/baselines/normalization.py)). Leave it
out if you have pre-processed the data yourself.

`--dry-run` prints the settings and the command without starting anything. GR00T needs access to the gated repository
`nvidia/Cosmos-Reason2-2B`: accept its terms on Hugging Face first.

### Several nodes

The repository, or at least `runs/`, `upstream/`, `.venvs/` and `cache/training/`, must be on storage that all nodes
share. Prepare once, then start the same command on every node with its own `--node-rank`:

```bash
$PY training/train.py --task a30 --model fastwam --prepare
$PY training/train.py --task a30 --model fastwam --name first --nnodes 4 --node-rank 0 --master-addr 10.0.0.1
$PY training/train.py --task a30 --model fastwam --name first --nnodes 4 --node-rank 1 --master-addr 10.0.0.1   # ...
```

### Your own data

```bash
$PY training/train.py --task my_task --model psi_zero --data-dir /path/to/dataset --contract g1_sonic_cmd --name first
```

The dataset must be LeRobot v2.1 with the columns of the contract
([evaluation/README.md](../evaluation/README.md#training-data)). The large models support the contracts with 76 (G1), 75 and 82 (H2) action
values. A small model takes `--data-dir` only together with a task that is in `--list`.

## Results of a run

| file in `runs/<task>/<Model>/<name>/` | content |
| --- | --- |
| `run.json` | all settings, the dataset revision, the upstream commit and the command |
| `inloop_mse.jsonl` | the action error during training, one line per measurement |
| `output/` | the files of the upstream trainer, with the checkpoints at about 60 %, 80 % and 100 % of the steps |
| `best/` | the weights with the lowest action error after half of the planned steps; `best.json` has its step |
| `early_stop.json` | only after an early stop: the rule and the numbers |

`--resume` continues an interrupted run from its newest full checkpoint. Small models write `train_log.jsonl`,
`logs/inloop-mse.jsonl` and six evenly spaced `checkpoints/step-*` instead; their last checkpoint is registered for
`evaluation/run.py` as `<Family>/<name>`.

To evaluate a large model, see the adapters of [GR00T N1.7](../evaluation/policy/GR00T_N17/README.md),
[Psi-Zero](../evaluation/policy/PSI0/README.md) and [FastWAM](../evaluation/policy/FastWAM/README.md): they load the
published checkpoints, and a checkpoint of your own needs an entry in their `deploy.yml`. For another model, write one with
`scripts/new_policy.sh`; its inputs must be the ones of this training (the state and the cameras of the contract,
without augmentation).

## Settings

[recipes.yaml](recipes.yaml) holds the settings of our benchmark runs:

| | GR00T N1.7 | Psi-Zero | FastWAM |
| --- | --- | --- | --- |
| seed | 42 | 292285 | 42 |
| nodes x GPUs x samples per GPU | 2 x 8 x 32 | 2 x 8 x 32 | 4 x 8 x 16 |
| base steps | 20,000 | 20,000 | 40,000 |
| learning rate | 1e-4 | 1e-4 (language 1e-6, vision 1e-5) | 1e-4 |
| warm-up | 5 % | 2.5 % | 5 % |
| weight decay | 1e-5 | 1e-6 | 1e-2 |

Base steps of the small models: ACT 4,000, FM-DiT 58,000, FLASH 32,000, ODE 5,000, with a batch of 512 on one GPU. If
the task YAML has a recipe for the model (`train.baseline`), that one is used.

* **Length.** Episodes are 210 to 2,070 frames long on average, depending on the task. Steps = base steps x mean frames
  per episode / 544.33, rounded up to 1,000. `--steps` overrides it.
* **Data.** 30 Hz (`a2`: 50 Hz). State: body joints, measured hands and projected gravity, no joint velocities. Two
  cameras: head and chest.
* **Augmentation.** The same for all models ([docs/augmentation.md](../docs/augmentation.md), code in [evaluation/augmentation/](../evaluation/augmentation/transforms.py)):
  15 image effects, and an offset of up to 2 degrees plus small noise on the measured body joints. The augmentation of
  the upstream projects is switched off. Action targets are never changed.
* **Action error during training.** Every 250 steps the model predicts 16 action rows at every 16th frame of up to 10
  episodes: held-out ones if the dataset has episodes that are not trained on, else training episodes. The error is
  divided by the variance of each action value; constant values are left out
  ([common/metrics.py](common/metrics.py)).
* **Early stop (large models).** After the warm-up, six measurements in a row without a new lowest error end the run.
  `--no-early-stop` switches it off.
* **Reproducibility.** Seeds, data order and augmentation are fixed for a given layout. Another number of GPUs or
  samples per GPU splits the data differently: the result is comparable, not identical. There is no gradient
  accumulation; on smaller machines lower `--batch-size`, and expect to retune the learning rate and the steps.

## Layout

| path | content |
| --- | --- |
| `train.py`, `install.py`, `check_data.py` | the three commands |
| `recipes.yaml`, `upstream.lock.json` | settings; pinned upstream commits and weight revisions |
| `common/` | data access, step rule, action error, early stop, augmentation |
| `groot/`, `psi_zero/`, `fastwam/` | what connects each upstream trainer to the data; the checkouts stay unmodified |

Tests (no GPU, no download): `$PY -m pytest tests/framework/test_training.py`. Licences of the upstream projects and
weights: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
