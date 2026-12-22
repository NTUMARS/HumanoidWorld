# b1: rice ball into the microwave

Follow the [G1 installation guide](../../../G1_PAIR.md) and run this diagnostic from the code root.

```bash
bash scripts/g1.sh --task b1 --policy-map evaluation/g1-asset-smoke.json \
  --category plain --n 1 --results results/b1-check
```

This checks the interface with the A12 probe. To score B1, choose a compatible
[trained policy](../../../G1_MODELS.md#task-coverage) and use a separate results directory.
The release snapshot supplies all five E rooms. The original data collection notes below
describe the source workflow.

[Reproduce the fixed 350-case B1 evaluation](../../../task_suites/README.md#reproduce-b1)
or [replay training actions without a policy](tools/policy_eval/README.md#expert-replay-at-30-hz-without-a-model).

B1 used the identifier `b13` in earlier experiments.

| | |
| --- | --- |
| Goal | Pick the rice ball up from the desk with the left hand, put it into the pre-opened IKEA TILLREDA microwave, let go and close the door; desk unmoved, robot standing |
| Configuration | `configs/tasks/b1.yaml`, `src/humanoid_newton/tasks/b1.py`, physics `configs/eai_fridge_pico_collection_b1.json` (eai_fridge_pico_collection + the rice ball's condim 6). Scene `eai_room_fridge_001`; rice ball `object:project:rice_roll_scan_big_1101_002` (1101 large scan, 296 g); microwave with the visible-roof collision adapter `b1_roof_collision_v771.usda` |
| Dataset | Simulated expert dataset v2, 30 Hz: `data/b1-riceball-microwave` of the public dataset `ntumars/HumanoidWorld` (`evaluation/train.py --task b1 --fetch-only`, no login) |
| Environment check | The layout of every v2 episode is reproduced exactly: `env/seed.resolve_episode(b1, seed, [L1, L3])` equals each episode's recorded robot start and rice pose (200/200 seeds). Open-loop replay of the recorded actions on the standard SONIC (`b1_policy_eval.py --replay-episode`): 3/10 episodes complete, 9/10 place the rice ball; the door push is where the open-loop drift (7-23 cm by 28 s) makes the replay miss. The collection used a patched SONIC build (neutral planner reference before tick zero, history snapshot) whose source did not survive; the standard SONIC starts differently |
| Expert | None in this repository (the v2 episodes came from a separate collection pipeline) |
| Evaluation | `evaluation/runners/b1_policy_eval.py`, tools in [tools/policy_eval](tools/policy_eval/README.md); standard plain seeds 200000-200049 and the [generalization suite](generalization.md) seeds 210000-210299 (A 100, B-E 50, `evaluation/runners/b1_gen_eval.py`), 60 policy seconds |

Historical [expert playback](tools/policy_eval/README.md) needs the paired untrimmed v2 exports of the original
collection, which are not in the public dataset. The [current training configuration](../../../tasks/g1/b1.yaml)
takes the public release, with pauses trimmed. The reference ACT policy was trained on the untrimmed export.
The E suite uses five Kosmo rooms of the asset library, ten seeds per room.

Known limits:

- The microwave's glass turntable references `pressed_glass_pebble_normal.png`, which is missing: the live views
  render the platter without its normal map.
