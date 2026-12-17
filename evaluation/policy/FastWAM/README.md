# FastWAM for G1

Use the dedicated FastWAM interpreter for inference. Install the G1 simulator and the task assets first. Run the following commands from the benchmark checkout on Linux x86-64 with an NVIDIA GPU that supports BF16 and has about 17 GB of free memory for the model.

```bash
bash scripts/install_fastwam.sh
.venv_sim/bin/python -B scripts/g1_model.py --model fastwam --list
.venv_sim/bin/python -B scripts/g1_model.py --model fastwam --task b6 --fetch --probe
.venv_sim/bin/python -B scripts/g1_model.py --model fastwam --task b6 --run -- --category plain --n 1 --results results/fastwam-check
```

The probe loads the weights and makes one prediction. The last command runs one ordinary B6 case. Neither establishes a benchmark success rate. For the full B6 suite, omit `--category plain --n 1` and choose a new results directory. A direct call with installed weights is also valid.

```bash
bash scripts/g1.sh --task b6 --policy FastWAM/b6_v6_500_cont2k_s6000 --category plain --n 1 --results results/b6-fastwam
```

## Environment and downloads

* The installer checks out [FastWAM at 7faa711](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4) in `upstream/FastWAM`, the checkout that [training](../../../training/README.md) uses too, and installs the inference packages in `.venvs/fastwam` with the versions of the upstream `pyproject.toml` (Python 3.11, PyTorch 2.7.1, Transformers 4.49.0, CUDA 12.8 wheels).
* To reuse an environment, export `HB_ENV_FASTWAM` as the absolute path to its Python interpreter before setup and evaluation. The installer leaves its packages unchanged.
* `bash scripts/install_fastwam.sh --check` checks the interpreter. `--offline` uses a previously provisioned checkout and cached uv packages. Neither option fetches weights.
* The model fetcher installs five files per task from [the benchmark checkpoint release](https://huggingface.co/humanoid-benchmark/fastwam), about 12.04 GB per task, under `checkpoints/FastWAM/<checkpoint>`. It also installs the VAE of [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), 2.82 GB, under `checkpoints/FastWAM/Wan2.2-TI2V-5B`. The video and action experts are in the task checkpoint, and the encoded instruction replaces the text encoder, so nothing else of the base model is needed. Allow additional space for the download cache.
* For a local mirror, pass `--fetch --from-dir DIR` with the original snapshot layouts at `DIR/humanoid-benchmark/fastwam/` and `DIR/Wan-AI/Wan2.2-TI2V-5B/`. `--check` verifies the restored files.

## Supported checkpoints

The registry selects one checkpoint per task. The pinned file inventory and exact upstream paths are in [g1-models.lock.json](../../assets/g1-models.lock.json). [deploy.yml](deploy.yml) holds the task instructions and steps.

| Training hand labels | Task IDs |
|---|---|
| Commanded Inspire hands | `a12`, `b8` |
| Measured Inspire hands | `a3`, `a7`, `a9`, `a10`, `a20`, `a29`, `b1`, `b5`, `b6`, `b7a`, `b7b`, `c6` |

Several checkpoints were trained on an earlier revision of the dataset than the one pinned in the task YAML, for example A9 and C6 before their stall trim and A29 on the black-marble v1 dataset. B6 was trained on the first 500 episodes. The `training_data` field of a run's `policy_server.json` names the dataset and revision. Report it when comparing results.

The A12 checkpoint `a12_cmd_s15750` uses commanded hands and training data at `9b5c20c9`.
The A12 task YAML lists the dataset revision for its ACT reference. To evaluate the FastWAM checkpoint, run

```bash
.venv_sim/bin/python -B scripts/g1_model.py --model fastwam --task a12 --fetch --probe
.venv_sim/bin/python -B scripts/g1_model.py --model fastwam --task a12 --run -- --category plain --n 1 --results results/a12-fastwam
```

`b7b` sets `state_mask_span: 0.01`. State values that moved by less than 0.01 in the training data, here the idle left hand, are held at the centre of their training range. The option is off for the other tasks. See [Idle hands](../../../training/README.md#idle-hands-and-normalization).

## Inference contract

Each query supplies the current head and chest frames as two RGB uint8 arrays of shape `(480, 640, 3)`,
a measured 44-value state and the request seed. Pass the original frames without cropping. The adapter
applies the checkpoint's validation transforms to each view, places the head view on the left and the
chest view on the right, then resizes the pair while preserving its aspect ratio and center-crops to
`data.train.video_size`. The final image normalization uses a mean and standard deviation of 0.5.

The processor reads the checkpoint's `dataset_stats.json` and clips normalized state inputs to [-5, 5].
The adapter rejects an incompatible instruction or training configuration.

Ten Euler flow steps produce 16 action rows. Each row contains a 64-value SONIC token and six commands per
hand. The adapter clips the 12 hand commands to [0, 1] after denormalization and executes all 16 rows.

## Your own checkpoint

Add an entry to `deploy.yml` with the `path`, `task_id` and `instruction`. The adapter reads the `best/` and `output/` folders of `training/train.py` as they are; in `output/` it takes the newest file of `checkpoints/weights`. The encoded instruction is read from the cache that training wrote; on another machine, copy that file to `text_embeddings/` in the checkpoint folder.

Run `python -B -m unittest evaluation.test_fastwam` for CPU contract tests. These load no weights and do not measure policy performance.
