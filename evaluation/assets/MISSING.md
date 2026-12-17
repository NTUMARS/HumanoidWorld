# G1 asset coverage and limits

For the [standard installation](../G1_PAIR.md), use the official
`assets/` folder of the `ntumars/HumanoidWorld` checkout at
`af6a8b9f0f5f297ab3a52b12c43d9bff772e2481`. The [base lock](humanoidworld.lock.json) pins
4,505 files, including 33 G1 runtime archives, the shared A3/A7 scene and the ACT models for A2, A11 and A12.
Initial setup can download Isaac Lab and Python dependencies. Check the [host requirements](../../TESTING.md)
for GPU drivers and graphics libraries.

## Check a snapshot and the installed files

Run from the code repository root. The standalone bundle checker needs `--base-only` for the official snapshot.
The G1 wrapper selects the base files by default.

```bash
python3 -B scripts/g1_bundle.py check --base-only --bundle ../hw-data/assets
bash scripts/g1.sh --bundle ../hw-data/assets
bash scripts/g1.sh --all --policy-map evaluation/g1-asset-smoke.json --check
bash scripts/g1.sh --check-network
```

An [extended installation](../G1_PAIR.md#optional-extras) uses `--with-extras` before `--bundle` and a
snapshot containing the base plus [50 supplemental files](g1-pair-extras.lock.json), or 4,557 files total.
The supplement provides 44 files for 11 additional models, an Isaac Lab Git pack, two graphics libraries
with notices and a legacy copy of the kitchen archive. A disconnected installation also needs a complete
`wheels/` directory with the binary NVIDIA OVRTX wheel and all build dependencies.

The snapshot check validates the locked files before installation. A missing path, unresolved Git LFS pointer or
SHA-256 mismatch needs investigation. Obtain the matching file before proceeding. Keep any local work separate.
The installed checks cover the task assets, prebuilt inputs and explicitly selected checkpoint groups. A successful
check does not measure policy performance or test GPU rendering.

The offline runner checks the pinned release even when files came from a local clone. For legacy prebuilt inputs
that follow the original source groups, add `--from-sources` to the wrapper's checks. For online alternatives see
[asset commands](../README.md#alternative-asset-commands). The original [source lock](kosmo_assets.lock.json) and
[checkpoint lock](checkpoints.lock.json) serve different purposes. Downloading the original scene groups alone
does not supply the paired installation.

## Task policies

G1 requires an explicit model for each rollout. Both diagnostic maps disable instruction matching for their
probe aliases. Use `--n` or `--pick` for those probes. They measure interface compatibility only.

- The [base map](../g1-asset-smoke.json) selects the A2, A11 and A12 task policies and uses
  `ACT/asset_probe` with the A12 weights on the other 19 tasks.
- The [supplemental map](../g1-smoke-policies.json) selects 14 task policies and uses
  `ACT/interface_check` with the B1 weights for the eight tasks listed below.
- See [additional model options](../G1_MODELS.md) for task-specific checkpoints available separately.
- The supplemental map selects `ACT/b5_b512_s4000` for B5. The three hashes in [inputs.json](../../configs/examples/b5_policy_evaluation/inputs.json)
  match the checkpoint lock for `model.pt`, `config.json` and `protocol.json`. An error here means the installed
  files need inspection. A custom policy keeps its own identity.
- A10 accepts `ode` as an explicit shorthand for `ODEMLP/a10v3_b512_s5000`. Other tasks use `Family/checkpoint`.

| Task ID with a probe in both maps | What to supply for a scored run |
| --- | --- |
| `a1`, `a4`, `a5`, `a8` | A compatible model for each selected task |
| `a9`, `a29`, `a30`, `b17` | A compatible model for each selected task |

A YAML reference name is metadata. Check local or remote availability before selecting the corresponding model.
Use [the adapter instructions](../README.md#the-model-interface) to add your own models.

## Protocol and host limits

- The public G1 suite has 21 tasks with 350 cases each and 300 cases for C6.
- The G1 wrapper uses shared host loopback for all tasks, including A11, A12 and B5. Run
  `bash scripts/g1.sh --check-network` on the rollout host. A [private namespace](../G1_PAIR.md#controller-network)
  is optional. Shared loopback leaves the host network visible to the rollout.
  A11 and A12 initialize SONIC history from a live settle, so comparisons with older restored starts may differ.
- H2 A17 and A18 remain blocked. Their Ceramic Studio environment falls outside the supported scan set.
  The paired installer targets G1.

## Scene notes for maintainers

The paired bundle carries prepared inputs. The following notes describe how selected scenes were built and help
diagnose discrepancies with older source checkouts.

- A10 E uses four rooms (`002`, `008`, `029` and `051`) that fit the trolley lane. A5's base room uses scan
  `11_002`. B6 and the two B7 tasks share the `rooms:b6b7_e` environment group.
- B5 and A20 E use five scans. [The room map](../../configs/examples/humanworld_kosmo_e_rooms.json) lists the
  cases and seeds. The collision layers come from each scan's collision geometry.
- A3 and A7 read their shared initial scene from the base snapshot. The wrapper clears
  `HB_INITIAL_SCENE_ARCHIVE` to avoid inheriting a machine-specific path. A8 and A30 use prepared room 079 assets.
- The runtime desk material uses `desk_wood_scan_matched.png`. The microwave door can render without the legacy
  pressed-glass normal map. The rice roll's `source_visual_arrays` points to a build input. A reference in source
  metadata alone does not establish a missing runtime dependency.
