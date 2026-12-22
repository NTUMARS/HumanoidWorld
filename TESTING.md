# Test G1 on a clean machine

Run the checks below from the code checkout, starting with an empty results directory. Keep the code and the
matching asset snapshot in separate sibling directories. The examples call the snapshot `../hw-assets`.
A passing file check establishes that the inputs are present. Only a rollout exercises the complete simulator,
controller, renderer and policy server together.

## 1. Check the host

- Use Linux x86-64 with glibc 2.35 or newer, an NVIDIA RTX-class GPU with at least 24 GB of memory, a driver supporting CUDA 13 for SONIC and CUDA 12.8 for Torch and
  Vulkan. Allow 48 GB or more of GPU memory for demanding cloth and cross-scene cases.
- Plan for about 200 GB of free disk plus space for results and any local wheelhouse. Allow enough host RAM for
  the queue's default 32 GiB available-memory gate.
- Install Bash 4.3 or newer, Python 3.10 or newer, Git, Git LFS, GCC, `uv`, `ldd`, `sha256sum`, `patch` and `tar`. Provide the Vulkan
  loader and NVIDIA ICD, OpenGL, X11 libraries, libXft and libXss. Install `vulkaninfo` to check Vulkan.
  On Ubuntu 22.04:

  ```bash
  sudo apt-get install git git-lfs gcc patch python3-pip vulkan-tools libvulkan1 libgl1 libopengl0 libegl1 \
    libglib2.0-0 libfontconfig1 libxft2 libxss1 libxext6 libxt6 libsm6 libice6
  pip install -U uv huggingface_hub
  ```

  `scripts/g1.sh --download` checks these tools and libraries first and lists everything that is missing.
- Follow the [checkout instructions](evaluation/G1_PAIR.md#get-the-two-checkouts). `scripts/g1.sh --download`
  fetches the asset library with real files (no Git LFS step, no Hugging Face login). The installer replaces the code checkout's own Git LFS pointers.
- Allow first-time setup to fetch Isaac Lab from GitHub and packages from Python, PyTorch and NVIDIA sources.
  For a disconnected host, use [a wheelhouse and the pinned Isaac Lab source](evaluation/G1_PAIR.md#offline-installation).
- Check that the host allows loopback connections and the checkout's cache supports file locks (`flock`).
  The default G1 setup uses the shared host network. [Private namespaces](evaluation/G1_PAIR.md#controller-network)
  are optional for queued rollouts.

```bash
nvidia-smi
vulkaninfo --summary
git lfs version
uv --version
gcc --version
ldd --version
python3 --version
bash scripts/install_g1_pair.sh --check-tools
git rev-parse HEAD
```

## 2. Download the assets and install

The assets come from the `assets/` folder of
[ntumars/HumanoidWorld](https://huggingface.co/datasets/ntumars/HumanoidWorld), main branch, like other simulation
benchmarks: no revision or checksum is pinned. The repository has two top folders: `data/` holds the collected
expert datasets (for training; the installer does not download them) and `assets/` holds the 25 environments, the
object library, the G1 runtime, the policy checkpoints and the task assets (one folder per task under
`assets/tasks/`). The [layout](evaluation/assets/humanoidworld.layout.json) says where each of the 4,176 files the
tasks need, including 33 runtime archives, goes in this checkout. A task file that is
also part of an environment is extracted from that environment's archive, and setup builds 15 collision layers
from the installed environments and scans (`scripts/g1_derive.py`, CPU, byte-identical to the evaluated files).
The repository is public: no login is needed.

```bash
bash scripts/g1.sh --download            # download to ../hw-assets, then install
python3 -B scripts/g1_bundle.py check --bundle ../hw-assets --root .
bash scripts/g1.sh --list
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json --check
bash scripts/g1.sh --check-network
```

- `--download` resumes an interrupted download; run it again to pick up files updated on the Hub. With a copy
  already on disk (for example `git clone` of the dataset followed by `git lfs pull`), use
  `bash scripts/g1.sh --bundle ../hw-assets` instead.
- Resolve any missing files or unresolved dataset LFS pointers before continuing. The installer copies a file
  when it is missing, still a Git LFS pointer or of another size than the library's copy, builds the
  environments and checks task inputs.
- Run `bash scripts/install_g1_pair.sh --check` to repeat the dependency checks. The controller and simulator
  must load the CycloneDDS library from this checkout. Run `bash whole_body_controller/run.sh check` for
  the controller models and native libraries alone.
- Expect 22 G1 entries and a successful check of the selected models. A check with no policy omits
  independent checkpoint groups. The [base policy map](evaluation/g1-asset-smoke.json) uses the task-specific
  ACT policies on A2, A11 and A12. `ACT/asset_probe` uses A12's weights on the other 19 tasks.
- Expect `G1 shared loopback ready.` followed by a DDS domain number. On failure, check loopback, port
  availability and write access to `cache/g1_local/xdg/hb_controller_leases/`. An explicitly configured
  private wrapper should instead print `Private loopback network ready.`
- The optional [supplemental policy map](evaluation/g1-smoke-policies.json) requires additional weights.
  Use `bash scripts/g1.sh --with-extras --bundle ../hw-assets-extended` only with a matching extended snapshot.

## 3. Check the first camera frames

Start with B6 and one worker on an idle GPU. The first launch may take several minutes while SONIC builds its
TensorRT engines. The preview variable below applies to this command only.

```bash
HB_PREVIEW_FIRST_FRAME=1 bash scripts/g1.sh --task b6 --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --workers 1 --results results/b6-preview
find results/b6-preview -name preview_ego_view.png -o -name preview_chest.png
```

Check the head and chest images for a loaded scene and usable views. A preview stops at the first policy query
and contributes no score. Use a separate directory for scored rollouts.

## 4. Complete one diagnostic episode

```bash
.venv_sim/bin/python -B scripts/g1_model.py --model ode --task b6 --fetch --probe
bash scripts/g1.sh --task b6 --policy ODEMLP/b6v6p_s5000 \
  --category plain --n 1 --workers 1 --results results/b6-check
```

The first command downloads and verifies an ODE-MLP policy trained on B6. Expect
`results/b6-check/diagnostic_summary.json` with coverage `1/1`. An ordinary failure counts as a completed
case. Inspect the case's `policy_result.json` for the reason. A nonzero exit or incomplete coverage warrants investigation.

## 5. Exercise the other tasks

Start with one plain case per task. The second command exercises each available category and takes longer.

```bash
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --results results/plain-check
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json \
  --n 1 --results results/category-check
```

These checks plan 22 and 131 episodes respectively. Use `--n` or `--pick` for every rollout using a
diagnostic alias. A10 plain accepts only `--n` for short selections. To shorten simulated time on a supported
task, use `--budget-s`. Omit it for A10, A11, A12, A20 and B5, which use fixed budgets. See the
[budget rules](evaluation/README.md#run).

## 6. Run a full task

Use the B6 checkpoint from step 4 and a fresh results directory.

```bash
bash scripts/g1.sh --task b6 --policy ODEMLP/b6v6p_s5000 --results results/b6-full
bash scripts/g1.sh --summary --results results/b6-full
```

Expect `selected_complete`, a success percentage and `coverage 350/350`. The report at
`results/b6-full/evaluation_summary.json` records the fraction in `overall.success_rate`. For a full G1 run,
create a separate policy map with a [compatible model](evaluation/G1_MODELS.md) for every task. Remove both
diagnostic aliases, `ACT/asset_probe` and `ACT/interface_check`.

| Task | plain | A | B | C | D | E | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Each task except C6 | 50 | 100 | 50 | 50 | 50 | 50 | 350 |
| C6 | 50 | 100 | 50 | 50 | 50 | — | 300 |

The complete G1 selection plans 7,650 cases. Every planned case runs, whatever the results so far. Infrastructure errors
can still leave a partial report. A11 and A12 use a live SONIC settle, so starts can differ from older archived
controller results.

## Read a report and recover from errors

- Compute success rate as successes divided by completed cases and coverage as completed cases divided by planned
  cases. Record both by category. With zero completed cases, report the success rate as unavailable.
- The automatic report describes this command's selection. `--summary` scans existing results in the chosen root.
  Keep unrelated trials in different roots to avoid mixing them.
- Inspect infrastructure failures, missing cases and running cases separately. After correcting an error, rerun
  the same selection and seeds. Use a dedicated GPU if simultaneous renderers or controller startups time out.
- When reporting an issue, include the command with secrets removed, the Git revision, the asset snapshot revision,
  GPU details, the last 30 log lines, and the relevant report and rollout log. Typical locations include
  `logs/*.log`, `infrastructure_error.json` and `policy_server.log` under the results tree.

## CPU regression checks

After installation, run the regression suite and validate the complete case inventory from the repository
root. The tests use the local simulation interpreter, temporary fixtures and loopback ports. They do not
start a GPU rollout or contact Hugging Face. Expect `OK` followed by 22 tasks, 131 groups and 7,650 episodes.

```bash
bash scripts/test_g1.sh
```

## Training (optional)

```bash
.venvs/baselines/bin/python -m pytest -q tests/framework/test_training.py          # no GPU, no download
.venvs/baselines/bin/python training/train.py --list
# 30 steps of a small model on one GPU, about four episodes of data:
.venvs/baselines/bin/python training/train.py --task a4 --model act --name train_check --episodes 0:4 --steps 30 \
  -- --save-every 30
# a large model: install, prepare, then train (one node with 8 GPUs)
.venvs/baselines/bin/python training/install.py gr00t
.venvs/baselines/bin/python training/train.py --task a4 --model gr00t --name train_check --prepare
.venvs/baselines/bin/python training/train.py --task a4 --model gr00t --name train_check --steps 500
```

- Expect `action nMSE` at every 250th step of the large run and the checkpoints in `runs/a4/`.
- The adapters of the large models were checked on CPU against the pinned upstream code with a small synthetic dataset.
  `training/install.py` and a complete multi-GPU run of this version still have to be tested; the published checkpoints
  come from our internal version of the same code.
- The training data comes from the `data/` folder of the public dataset `ntumars/HumanoidWorld`; no login is needed.
