# G1 from two checkouts

The standard installation uses a Git checkout of this release and a checkout of
[ntumars/HumanoidWorld](https://huggingface.co/datasets/ntumars/HumanoidWorld), whose `assets/` folder is the asset snapshot.
You need read access to both. Choose a short, writable path without spaces on case-sensitive Linux x86-64
with glibc 2.35 or newer for the NVIDIA OVRTX wheel.
The filesystem must support Unix permissions and symlinks. Check [host requirements](../TESTING.md) first.

## Get the two checkouts

Use the code revision supplied with this guide. If you already have the code, start in its parent
directory and skip the code clone. The example defaults to the main branch. Set `CODE_REPO` and
`CODE_REF` to use a mirror or a tagged release. Authenticate with Git and Hugging Face before cloning restricted repositories.
Keep access tokens out of scripts and URLs.

~~~bash
CODE_REPO=${CODE_REPO:-https://github.com/NTUMARS/HumanoidWorld.git}
CODE_REF=${CODE_REF:-main}
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --depth 1 --branch "$CODE_REF" "$CODE_REPO" hb_eval
ASSET_REF=af6a8b9f0f5f297ab3a52b12c43d9bff772e2481
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch main --depth 1 \
  https://huggingface.co/datasets/ntumars/HumanoidWorld hw-data
git -C hw-data lfs install --local
if [ "$(git -C hw-data rev-parse HEAD)" != "$ASSET_REF" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C hw-data fetch --depth 1 origin "$ASSET_REF"
fi
GIT_LFS_SKIP_SMUDGE=1 git -C hw-data checkout --detach "$ASSET_REF"
git -C hw-data lfs pull --include "assets/**"
git -C hw-data rev-parse HEAD
cd hb_eval
git rev-parse HEAD
~~~

Record both commit IDs. Keep the asset directory at `../hw-data/assets` or adjust the path in the examples.
The [base lock](assets/humanoidworld.lock.json) pins 4,505 files, including 33 robot runtime archives,
the shared A3/A7 kitchen scene and the ACT checkpoints for A2, A11 and A12. The installer replaces the
14 matching Git LFS pointers in the code checkout with verified files from the asset checkout.

## Install from the base snapshot

This release uses the cleaned scene snapshot. Use a new code directory when
switching from an earlier asset revision. The installer preserves existing
files and rejects mixed snapshots. Keep results from different revisions
separate because the visual observations and some source colliders changed.

~~~bash
bash scripts/g1.sh --bundle ../hw-data/assets
bash scripts/g1.sh --list
bash scripts/g1.sh --check-network
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json --check
~~~

The installer verifies file sizes and SHA-256 hashes, expands the runtime and builds separate controller,
simulation and policy environments. For a fresh base installation, allow network access to GitHub for
[Isaac Lab at commit 43b1d3d3](https://github.com/isaac-sim/IsaacLab/commit/43b1d3d36ce4f669e2682bf16c5aba2f307dd4d7)
and to the configured Python indexes, PyTorch CUDA 12.8 wheels and NVIDIA OVRTX. Setup fetches Isaac Lab
automatically under `upstream/IsaacLab`. The host must provide the NVIDIA driver with CUDA 13 support,
Vulkan, the NVIDIA Vulkan ICD, OpenGL and X11 libraries including libXft and libXss.

After installation, the wrapper sets local cache paths and runs the evaluation with `--offline`.
A2 creates a relative dataset link during preparation. Long paths can use a short private socket directory
set via `HB_IPC_DIR`. Keep run directories local to the host when possible. Avoid polling results in tight
loops on network storage.

## Controller network

G1 uses shared host loopback by default (`HB_ROLLOUT_WRAPPER=env`), including A11, A12 and B5. The queue
leases a DDS domain and assigns two ports per worker. `--check-network` verifies the lease and tests both
ports on `127.0.0.1`. Expect `G1 shared loopback ready.` Workers reserve a Linux abstract socket
before starting the simulator. This also coordinates simultaneous launches from separate checkouts.
The checkout must support file locks. This mode works without `bwrap` or `unshare` and leaves the
host network visible to the rollout.

During the first launch, one worker builds the TensorRT engines. Other workers wait on a blocking
lock until the controller and planner are ready. Warm starts can load the engines concurrently.
The shared G1 queue uses a local LowState relay for RobotManager tasks, as in B7 and A10. During
rendering and other pauses it republishes the most recent unchanged simulator sample every 50 ms.
The simulation tick, actions, controller timeout and scoring rules remain unchanged. Inspect
`lowstate_relay_metrics.json` under each rollout's controller directory when diagnosing a stall.

For a private network namespace per queued rollout, install `iproute2` and use a host that permits
`unshare`. Keep the [wrapper](netns.sh) active for both the probe and the rollout. This example limits
the setting to a subshell.

~~~bash
(
  export HB_ROLLOUT_WRAPPER="$PWD/evaluation/netns.sh"
  bash scripts/g1.sh --check-network &&
  bash scripts/g1.sh --task b6 --policy-map evaluation/g1-asset-smoke.json \
    --category plain --n 1 --results results/b6-private
)
~~~

Expect `Private loopback network ready.` The probe checks that only loopback is visible in a separate
network namespace. A failed probe stops the launch.

## Try a diagnostic

~~~bash
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json --n 1 --dry-run
bash scripts/g1.sh --task b6 --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --budget-s 1 --results results/b6-probe
~~~

The first command plans one case in each of the 131 task/category combinations. The second runs a short
B6 diagnostic. One second limits simulated policy time. Building engines, loading weights and compiling
kernels can take much longer.

The [base policy map](g1-asset-smoke.json) uses A2, A11 and A12's own policies. `ACT/asset_probe` reuses
A12's weights on the other 19 tasks solely to check the interface. Supply `--n` or `--pick` for diagnostic
aliases. Use `--n` for A10 plain. A10, A11, A12, A20 and B5 have fixed budgets. Omit `--budget-s` when
testing the entire suite.

## Score a policy

Download the ODE-MLP policy trained on B6, then run all 350 B6 cases.

~~~bash
.venv_sim/bin/python -B scripts/g1_model.py --model ode --task b6 --fetch
bash scripts/g1.sh --task b6 --policy ODEMLP/b6v6p_s5000 --results results/b6-full
bash scripts/g1.sh --summary --results results/b6-full
~~~

Look for `selected_complete`, a success percentage and `coverage 350/350`. The run also saves the success
fraction in `overall.success_rate` in `results/b6-full/evaluation_summary.json`.

For a complete G1 score, register [task-compatible models](G1_MODELS.md) and create a JSON map
`my-g1-policies.json` with each full task ID mapped to `Family/checkpoint`. Remove all diagnostic aliases.
Use a fresh results root.

~~~bash
bash scripts/g1.sh --all --policy-map my-g1-policies.json --workers 1 --results results/my-g1-run
~~~

Every scheduled case runs, whatever the results so far. Read [the success rules](G1_CHECKERS.md) and check status and coverage in
`evaluation_summary.json`. Incomplete runs exit with an error and retain their report. `--n`, `--pick`
and budget overrides produce `diagnostic_summary.json`. Previews do not count toward a score.

## Offline installation

For a machine without internet access, transfer the two checkouts, a complete wheelhouse for CPython 3.12
on Linux x86-64 and the pinned Isaac Lab source. The host still needs the system tools, libraries and driver
listed in [TESTING.md](../TESTING.md). Use a clean local Git checkout at `upstream/IsaacLab` at the commit
above or provide the exact Git pack at `cache/g1_sources/isaac.pack` under the code root. The pack's
[expected checksum](assets/g1-pair-extras.lock.json) applies to the supplied pack. Different Git packs of
the same revision can have different checksums.

Include build and runtime dependencies, the compatible CUDA Torch wheels for both environments,
a CycloneDDS 0.10.2 wheel built against the supplied runtime and the binary NVIDIA OVRTX wheel.
The OVRTX source distribution downloads files during installation. Put the wheels
in a separate directory and run the following command from the code checkout.

~~~bash
bash scripts/g1.sh --bundle ../hw-data/assets --wheelhouse ../wheels
~~~

The installer also detects a `wheels/` directory inside a snapshot automatically. It uses local packages only
when a wheelhouse is selected. After setup, `bash scripts/install_g1_pair.sh --check` verifies the Isaac Lab
source and all three environments without installing anything.

## Optional extras

Use this path only if you have a separate, authorized extended snapshot with the 4,505 base files plus
the [50 supplemental files](assets/g1-pair-extras.lock.json). It adds 44 policy files, an Isaac Lab Git
pack, libXft and libXss with their notices and a second copy of the kitchen archive at the legacy path.
The official base checkout suffices for the standard installation above.

For a disconnected installation, also supply [a local wheelhouse](#offline-installation).

~~~bash
bash scripts/g1.sh --with-extras --bundle ../hw-data-extended
bash scripts/g1.sh --all --policy-map evaluation/g1-smoke-policies.json --check
bash scripts/g1.sh --all --policy-map evaluation/g1-smoke-policies.json --n 1 --dry-run
~~~

This [supplemental policy map](g1-smoke-policies.json) uses 14 task models and the B1 checkpoint as
`ACT/interface_check` on eight other tasks. Treat this map as a diagnostic too.

## Maintainers

For a new extended snapshot, use [the Git LFS attributes template](../scripts/g1_hf.gitattributes).
Place the files at the paths in both locks. Obtain permission before redistributing private scenes,
proprietary runtime components or weights. Retain license notices. Verify each snapshot before publishing.

~~~bash
python3 -B scripts/g1_bundle.py check --base-only --bundle ../hw-data/assets
python3 -B scripts/g1_bundle.py check --bundle ../hw-data-extended
~~~

The older private g1-bundle.json format has its own payload directory. For that format use the old matching
code revision. The legacy online asset installer remains available separately. Do not combine different
release revisions in a previously populated checkout.
