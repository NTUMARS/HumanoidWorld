# Stall trimming

Stall trimming removes the stretches of an expert episode in which nothing changes, so that the dataset keeps only
frames that carry information. It works on LeRobot v2.1 datasets of any task and robot. A profile in `profiles.py` tells
the tool which columns of a dataset hold the command and the measured motion.

A policy that sees the same observation with the label "stay" for longer than it can tell apart learns to stop there.
A stall is such a fixed point. It exists only when all three factors below are still. If one of them moves, the
frames carry information and stay.

## The rule

A **stall** is a stretch of at least 4 consecutive frames in which, as maximum minus minimum over the whole stretch,
all three factors stay inside their limits.

* **Image.** Every training camera. Each view is aligned to the first frame of the stretch within the range of the
  training augmentation (rotation up to 1.5 degrees, scale up to 2 %, shift up to 4 pixels at 112 x 84), using the
  identity, a phase-correlation shift or an ECC affine transform, whichever leaves the smallest residual. Then every
  8 x 8 block of the blurred 112 x 84 luminance image stays within 6 grey levels. An 8 x 8 block at this size is about
  one 16 x 16 patch at 224 pixels.
* **Command.** What the controller is told. For the G1 SONIC motion token, each dimension stays within one
  quantization step (1/16) and at most 3 dimensions change. The hand command stays within 0.01 and the planner command
  within 1e-3.
* **Measured motion.** What the robot actually does, separately from the command. Body joints stay within 0.02 rad,
  fingers within 0.01, the gravity direction within 0.01, each wrist within 3 mm and the pelvis within 3 mm.

**Trim.** A stall keeps its first two frames and its last frame, and the rest is removed. This is repeated on the kept
timeline until no stall is left. Every frame of a stall is within the limits of every other frame of it, so each seam
joins two frames that differ by less than the limits on all three factors. There is no visible jump and no faster action
label.

**Opening.** An episode starts moving at once. The start is the first frame where the command leaves its limits
relative to frame 0, or where the measured motion or an image changes by more than 3 times its limit. Standing sway is
not a start. Everything before the start is removed except the last ready frame, the pose from which the next frame
already moves. A stall at the new start keeps only its last frame. The opening rule is applied once, because applying
it again on the trimmed timeline would remove the slow onset of the motion.

**Kept by the rule.** Slow deliberate motions, stepping in place and every moment in which one factor changes are never
trimmed, because a factor moves there.

**Protected frame.** The frame at which the task success flag flips.

**Checked on what the policy reads.** The export re-encodes the videos, and re-encoding can smooth an image difference
that sat just above its limit to just below it. The stall check is therefore repeated on the decoded videos of the
export, for every episode. Any stall it finds is closed with the same rule, and the affected episodes are exported
again until none is left.

## Run it

The scripts need Python 3.10 or newer and run on the CPU.

```bash
pip install numpy pyarrow av opencv-python-headless
cd training/stall_trim
python plan.py <dataset> <work>/plans/r1.json
bash release.sh <dataset> <work> <label> [profile] [workers]
```

* `plan.py` chooses the profile from the columns of the dataset and writes which source rows every episode keeps. It
  prints the totals, including the removed share, the frames before the start and the stalls left after the trim,
  which must be 0. It changes nothing in the dataset.
* `release.sh` exports the trimmed dataset, checks every episode on the decoded videos, closes what the re-encoding
  left, exports again and repeats until no stall is left. Then it runs a final check of every episode and compares the
  format with the source. The result is `<work>/release`, with the logs in `<work>/logs`. Nothing is uploaded.
* Encoding is the slow part. It takes about one hour per 300,000 frames of three views on 14 CPU cores with the
  `veryfast` preset, and about three times as long with `medium`.

The scripts can also be run one by one. Each docstring gives its usage. `plan.py` makes the plan, `export.py` writes the
dataset, `verify.py` checks the decoded videos, `fix_decoded.py` closes the stalls it finds and `compare_format.py`
compares the export with the source.

**The result is complete when**

* `logs/verify_final.json` shows `n_problems` = 0 and `n_holds` = 0 over all episodes, and
* `logs/compare.log` shows the same set of files, meta files identical except those the trim updates, every kept
  parquet row equal to its source row and every MP4 with the codec, size, pixel format, frame rate and x264 settings
  of its source.

## What the export changes

Everything stays as in the source except the removed frames.

* `data/` has the kept rows unchanged. `frame_index`, `index` and `timestamp` are renumbered.
* `sim/` has the kept rows. `frame_index` is renumbered. `sim.time_s` and `sim.physics_step` restart at 0 at the first
  kept frame and jump at every cut. `sim.frame_index` keeps the frame number of the original recording.
* Videos, both the training views and `extras/`, are re-encoded from the decoded frames of the kept positions with
  the settings of their source file, read from its x264 SEI (preset, crf, threads and slices). The SEI of the result
  and every frame are compared with the source.
* Updated meta files are `episodes.jsonl`, `episodes_stats.jsonl`, `stats.json`, `info.json`, `sim_episodes.jsonl`,
  `cutpoints.jsonl`, `validation.json` and `payload_sha256.json`. All other meta files are copied byte for byte.
* `meta/stall_trim_3factor.json` is added. It is the audit with the limits, the kept source rows of every episode and
  the distances at every seam.

## A new robot, action contract or recording rate

1. Add a profile to `profiles.py` that maps the command and the measured groups to the columns of the dataset. Never
   use joint targets alone as the command, because they are piecewise constant while the robot moves.
2. Calibrate it on at least 25 episodes with simulator truth from the `sim/` sidecar.

   ```bash
   python calibrate.py <untrimmed dataset> <out.json> --profile <name> --episodes 0:25
   ```

   `--grid` and `--tie` set the limits to try. For every setting the script reports the share of truly still frames
   that are detected, how often the robot or an object moves inside a detected stall, and how often a stall removes a
   slow motion of at least 1 mm per frame. Take the strictest setting that keeps the slow motions.
3. The window of 4 frames is a default argument of `trim` and `holds` in `core.py`. At 50 Hz it covers less time than
   at 30 Hz.
