# A3/A7 E-category scenes

The E category (cross-scene) of A3 (open the fridge) and A7 (close the cabinet door) uses 5 real Kosmo environments,
10 cases each, 50 cases in total. The scenes come from the private HF dataset `humanoid-benchmark/kosmo_assets`,
pinned at `dc5c9a37`. The 50 cases keep the random seeds and robot start offsets of the original evaluation list;
the original slots 1-10 are merged in pairs, slots 2k-1 and 2k share environment k.

| Environment | Slots | Kosmo environment |
|---|---|---|
| Residence | E01, E02 | 04_085_residential_interior |
| Furnished residence | E03, E04 | 06_081_furnished_residential_interior |
| Office break area | E05, E06 | 13_008_office_break_area |
| Sofa showroom | E07, E08 | 16_040_sofa_showroom |
| Hair salon | E09, E10 | 24_044_hair_salon |

Only the task's target object stays in the scene: the fridge for A3, `lower_cabinets_left_3` for A7. Target and robot
keep their training-time world coordinates. The scan's Gaussians are rotated, translated and brought to floor z = 0
per the placement table, so the target's back is 3.5 cm from a wall and the target's footprint and the robot's work
area are empty scanned floor; a wall is detected from scan points 1.5-2.2 m above the floor, so low furniture does
not count. The Gaussians are a visual background only; physically there is the floor and one wall panel behind the
target. The two tasks' targets sit at different positions, so each has its own placement in the same environment.

## Build

The placement table `configs/scenes/eval_e_rooms_kosmo.json` records the dataset revision, the SHA-256 of both source
files of each environment, and per task the orientation, translation, floor height and crop result (splat count and
hash). The build script downloads the pinned revision, verifies it against the record, writes
`assets/scenes/project/eval_ek_<task>_<environment>/` (visual.usdc, collision.usda, asset.json) and registers it in
`assets/index.json`. It fails when the crop result does not match the record.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/evaluation"
# Needs a token that can read the humanoid-benchmark organization's private datasets (hf auth login or HF_TOKEN);
# HF_ENDPOINT can point at a mirror.
.venv_sim/bin/python -B -m infra.assets.build_eval_kosmo_rooms
# Or use a local copy (same layout as the dataset: environments/<env>/gaussian.usdz, scene.usdc)
.venv_sim/bin/python -B -m infra.assets.build_eval_kosmo_rooms --source /data/kosmo_assets
```

On an RTX 4090 server the 10 scenes build in about 30 s, 74-83 MB each, cropped to at most 1.5 million splats.

## Run

```bash
.venv_sim/bin/python -B -m evaluation.task_suites.a3.compile_case --suite generalization --category E --output-dir "$INPUTS/a3"
for task in A3 A7; do
  .venv_sim/bin/python -B -m evaluation.task_suites.run_suite \
    --task "$task" --suite generalization --category E --policy "$POLICY" --out "$OUT/$task"
done
```

After changing a placement, rewrite the crop record with `--record`, then commit the placement table.
