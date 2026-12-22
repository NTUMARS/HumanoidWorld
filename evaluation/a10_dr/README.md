# A10 trolley-push — domain-randomization sampling

The five randomization categories for the A10 trolley-push task, as data, plus the runner
that executes them. Delivered so another checkout can reproduce the conditions without
re-deriving them.

## Success checker and the reporting rule

The runner (`evaluation/runners/trolley_v3_policy_eval.py`) records these physical checks every control
period in `policy_result.json` `physical_checks`: `alongside_box` (|alignment error| <=
`success.distance_tolerance_m`, 0.05 m), `reference_clear`, `straight` (lateral displacement <=
`success.lateral_tolerance_m`, 0.08 m), `stopped`, `released_at_box`, `active_hands_pushed`, `hands_only`,
`props_unmoved`, `standing`.

* **Runner success** (`success_rule: all_physical_checks_except_release_v1`): every check except
  `released_at_box` (`OPTIONAL_CHECKS`); the release predicate is still recorded but does not gate success.
  The runner stops the episode at the first period this holds (strict tolerances).
* **Reported number** (rule `a10_relaxed_v1`): the same checks with alignment
  |error| <= **0.10 m** and lateral displacement <= **0.15 m** in place of `alongside_box` / `straight`,
  scored post hoc from each completed rollout's final state by `score.py`; strict (0.05 / 0.08 m) is printed
  beside it. Rollouts that did not complete (infrastructure errors) are not in the denominator.

```bash
python evaluation/a10_dr/score.py --root "$HB_DR_OUT" [--models ode,flash] [--categories base,A] [--json out.json]
```

* **Action history.** Policies that read executed actions (FLASH, ODE) get the last 40 executed rows
  (SONIC token64 sent + measured DFX6, per policy frame) as `past_actions` / `history_valid`.

## The categories

| Key | Conditions | What varies | Source of the conditions |
| --- | --- | --- | --- |
| `base20` | 20 | seed only, across three trolley heights | `task_configs/height{0,1,2}.json` |
| `a_appearance` | 20 | live-camera appearance: lighting, colour, exposure, colour temperature, mixes | [`configs/rendering/a10_appearance_20.json`](../../configs/rendering/a10_appearance_20.json) |
| `d_robot` | 10 | robot initial arm posture | `task_configs/d/d*.json`, from [`configs/tasks/a10_robot_state_10.json`](../../configs/tasks/a10_robot_state_10.json) |
| `e_scene` | 10 | the room: the same task in ten non-home scenes | [`configs/evaluation/a10_cross_scene.json`](../../configs/evaluation/a10_cross_scene.json) |
| `b_spatial` | 10 | spatial layout, driven purely by the seed (L1+L3 reset) | no job file: `--seeds` |

`a_appearance` is a camera-only condition: physics, assets and the task configuration are
untouched. `e_scene` additionally needs its source scene payload downloaded —
`evaluation/runners/a10_cross_scene_setup.py --download` — and is pinned to one dataset revision.

## Job files

`jobs/<category>.json` is a list of `[name, seed, task_config]`, with a fourth element
(the appearance preset) for `a`. Task-config paths are **relative to the job file**, so
the set moves with the checkout.

Seeds are fixed per category so runs are comparable: `a`/`d` use `2026111701`, `e` uses
`2026111501`, `base20` uses a per-condition seed.

## Running it

```bash
python evaluation/a10_dr/dr_fast.py \
  --category a_appearance --models groot \
  --jobs-file evaluation/a10_dr/jobs/a.json \
  --workers 4 --server-gpu 3
```

The model is loaded **once** into a persistent policy server and every rollout connects to
it over a Unix socket, instead of paying the load per rollout (GR00T loads in 26 s).
`--models` takes a comma-separated list and is keyed by the `MODELS` table at the top of
`dr_fast.py`; point those entries at your own registrations under `evaluation/policy/`.

Paths default to this checkout and are all overridable:
`HB_REPO`, `HB_PYTHON`, `HB_DR_OUT`, `HB_DR_SERVERS` (default `$HB_DR_OUT/_srv`, one folder per category), `HB_DR_BASE_CONFIG`,
plus `HF_HOME` for the backbone cache.

Sharing a box: `HB_DR_GPUS` (rollout cards, default `2,3,4,5`; worker w uses the w-th modulo the list),
`HB_DR_DOMAIN_BASE` (DDS domain of worker 0, default 130; keep every domain in `[100, 200)` and disjoint
from any other run), `HB_DR_CPUS_PER_WORKER=k` (pin worker w to cores `[w*k, w*k+k)` with `taskset`; the
renderer runs at the same rate on 3 cores), `HB_DR_SERVER_WAIT_S` (policy-server start budget, default
1200 s: FastWAM reads ~20 GB on a cold start), `SONIC_CUDA_COMPAT_DIR` (replaces
`/usr/local/cuda-13.0/compat` for SONIC on a GeForce / CUDA 12 driver, where forward compatibility is
unavailable).

Registered models (`MODELS`): `groot` A10V3_GR00T_20261115/step4000, `psi0` Psi0_A10/a10v3_s4000,
`fastwam` FastWAM_A10/a10v3_b512_s4000, `fmdit` FMDiT_A10/a10v3_b512_s4000, `act` ACT_A10/a10v3_seeded_s4000,
`flash` FLASH/a10v3_b512_s012000, `ode` ODEMLP/a10v3_b512_s005000. Their checkpoint paths are the Aliyun
DSW NAS copies; edit the `deploy.yml` entries on another machine.

## What bites on a new host

* **Four concurrent rollouts at most.** Six timed the OVRTX renderers out even with CPU
  headroom — the limit is the renderer, not the core count.
* **The policy server's environment is sanitized** (`evaluation/policy_client.py`): it
  keeps only `HOME`, `USER`, `LANG` and `CUDA_VISIBLE_DEVICES`, then forces
  `HF_HUB_OFFLINE=1`. A backbone reachable only through `HF_HOME` or a mirror endpoint
  will **not** be found — it has to be in the default cache (`~/.cache/huggingface/hub`).
* **DDS domains must be unique per concurrent rollout** and inside `[100, 200)`.
* **SONIC needs the CUDA forward-compat libraries** on `LD_LIBRARY_PATH`; it links
  `libcudart.so.13`, so on a CUDA 12 driver it only initialises through
  `/usr/local/cuda-13.0/compat`.
* **Kill orphaned renderers between runs**, but *not* by matching `ppid == 1` alone: the
  driver starts live rollouts in their own session, so they look identical. Only treat a
  `multiprocessing.spawn` child as orphaned once no rollout process is alive.
* Output paths must stay short — the rollout's Unix socket has a 108-byte limit.

## Scope

One rollout per condition is an outcome, not a success rate: with an unperturbed
baseline a single result cannot separate a condition's effect from run-to-run variance.
Report the category total and state n=1 per condition, or run several seeds per condition.

## The 350-rollout generalization protocol

Per model: `base` (50 seeds, `--seeds 50`, i.e. seeds 2026111701..2026111750 on `height0.json`) plus
300 trials in five categories, each changing **one** factor against base on a base seed (B excepted).
Everything is generated by `gen_a10_350.py` (deterministic); B and E seeds are screened on CPU first by
`screen_a10_350.py` (`screen_b.json`, `screen_e.json` keep the per-seed evidence).

| Queue category | Jobs file | Trials | What changes |
| --- | --- | --- | --- |
| `A` | `jobs/A_350.json` | 100 | appearance: A1 lighting 15, A2 distractors 15, A3 floor texture 14, A4 colour cast 14, A5 +1 EV 14, A6 blur+noise 14, A7 camera pitch 14 |
| `B` | `jobs/B_350.json` | 50 | spatial layout: trolley and robot each up to +-0.5 m (`task_configs/b_wide50.json`) |
| `C` | `jobs/C_350.json` | 50 | trolley uniformly scaled x1.15 (25) / x0.85 (25) (`task_configs/c_scale{115,085}.json`) |
| `D` | `jobs/D_350.json` | 50 | initial arm posture: `task_configs/d/d00..d09` x 5 seeds |
| `E` | `jobs/E_350.json` | 50 | room: the ten `hws_*` scenes x 5 seeds (`task_configs/e/`) |

`jobs/E_no042.json` (45) and `jobs/E_042.json` (5) are `E_350.json` split by room, so `hws_042` can run on its own.

A job row may carry a fifth column, an evaluation-condition JSON (relative to the jobs file) that
`dr_fast.py` passes to the runner as `--eval-conditions` (`src/humanoid_newton/rendering/eval_conditions.py`):

* `appearance` — a `scene_appearance_v1` preset (A1 uses it for the scan's display gain only);
* `display` — render-stage-only edits (`rendering/display_conditions.py`): light gain / colour / main-light
  move / dome gain, registered distractor objects (no collision), a textured floor overlay, camera mount pitch;
* `image` — transforms of the policy frames before `policy.predict` and the video
  (`rendering/image_conditions.py`): RGB gain, exposure (linear light, clipped), Gaussian blur, seeded noise.

C uses the new optional instance field `scale` (`layout.add_instances[*].scale`): the loader bakes a
uniformly scaled copy of the USD (`assets/scaled_usd.py`, cached in `cache/scaled_assets/`) that serves
physics and display alike; mass is unchanged, inertia follows. Success geometry is unaffected: it is
measured from the Frame body origin (deck centre, the scale centre) to the box.

B uses three new optional randomization keys (`runtime/task_randomization.py`): `randomization.limits`
(widen `LIMITS` for that task), L3 `face_object` (robot yaw points at the sampled trolley, plus the yaw noise)
and L3 `min_object_distance_m` (an L1 draw leaving the robot closer than 1.0 m to the trolley is rejected and
redrawn). Every one of these, the fifth job column, `--eval-conditions` and `scale` default to the old behaviour.

E runs in four Kosmo rooms, installed with the asset library (`configs/evaluation/a10_cross_scene_kosmo.json`;
asset group `rooms:a10_e`):
kosmo_a10_002 (industrial equipment room), kosmo_a10_008 (office break area), kosmo_a10_029 (reception), kosmo_a10_051
(screening room front aisle), 13/13/12/12 seeds. They replace the ten HumanWorld rooms of the original protocol
(`configs/evaluation/a10_cross_scene.json`, kept for the record), which are not distributed. The rooms were chosen with
`kosmo_lane_screen.py` (a clear straight 5 m x 2.4 m floor lane, as the HumanWorld rooms were screened): of the 25
environments only these four have one indoors (14_047 and 25_024 have one only on the street / yard outside the shop; the
others stay under 1.2 m clearance even for 4.6 x 2.0 m). `build_kosmo_e.py` wrote the registered scenes (visual = the
capture's gaussian.usdz levelled onto z = 0 under the lane, colour tag dropped as for A3/A7; collision = boxes from the
splats, gs_scan_collision.py --splats, checked clear of the lane), then `screen_a10_350.py E` and `gen_a10_350.py E`
made screen_e.json, task_configs/e and jobs/E_350.json. The scene configs are the base task with only the room changed:
trolley 1.5 m ahead as in base, the box 3.05 m ahead and 0.75 m right of the start, base randomization and 45 s budget.

The A3 textures are generated (`textures/make_textures.py`); the registered polyhaven / ambientCG floor maps
and most IKEA-set USDs in this checkout are git-LFS pointers, so A2 draws from the objects that do load.

D: `tasks/trolley_push.start_upper_body` holds `layout.robot_initial_joints_deg` as the reset's commanded posture
(`apply_task_scene_layout` forwards the field); otherwise SONIC's reset re-commands the default arms. Measured with
d06: the right wrist starts 7 cm further forward, the left arm is unchanged.
