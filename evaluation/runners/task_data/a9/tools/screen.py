"""Screen recorded a9 episodes against the approved reference episode (smoke 20261120_091327_smoke4) and
list the passes: the dataset candidates. Reads the recordings only (a9_metrics.py); nothing is rendered or written.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/screen.py <run dir or smoke dir> [...] [--all] [--json]

A run dir is a collection (episodes/<seed>/, only the episodes its QA accepted unless --all); a smoke dir holds
episode/. One line per episode: PASS or the failed criteria; the last line counts the passes and, per criterion, the
episodes it alone or with others rejected. --json prints the passes' seeds as a JSON list on the last line instead.

The criteria (the approved episode's value in brackets). The playbook's rule: no worse than the approved episode, with
a margin; b6's rulings (evaluation/runners/task_data/b6/tools/screen_standard.py) where a9 has none of its own.
- the recording starts from stable standing: the reset measured the robot standing stable for 5.0 s at its randomized
  pose before the first frame (for reproducing an episode from its first frame; the approved
  episode and every recording before stood 1-2 s and carry no such record: they fail this);
- the walk goes to the bin: its heading at most 10 deg further from the stance heading than at the start, and at
  most 10 deg past it to the other side [0.0, 5.9] (turning away and coming back
  teaches a detour; SONIC's walk swings the pelvis 3-6 deg about its heading);
- the task succeeded with one press [1] and no corrective motion: no stance correction step, in-place turn, alignment
  step or second press (the expert's notices) [0], no stop-and-go on the walk [0];
- standing between the walk's last step and the press at most 2.0 s [0.33] (b6: BIN_AFTER_STOP_MAX_S);
- the support foot's slide through the press and the hold at most 3.0 cm [0.6] (b6 hopstats.py's hop; b6 accepted
  up to 5 cm without a stumble or an extra step, a9's hops are a step of 5-9 cm);
- the foot on the pedal: at least 3 of the sole's 11 outline spheres on the plate [6], the toe within 5.0 cm of the
  pedal's middle [1.9] and on the plate's strip before the bin's front wall;
- the lid at least 80 deg at the end [85] and not closed again once open;
- the bin moved at most 5.0 mm [1.0 against the wall] and turned at most 1.0 deg: the task's own limit
  (success.prop_tol_m, the collection's QA), for a bin that stands free of the
  wall and is nudged 1-4 mm by the toe (3.0 mm until then);
- the soles at most 2.5 mm into the floor [0.4] (b6: SOLE_MAX_MM);
- the pelvis's yaw rate in the press at most 60 deg/s [27] (b6's reviews: 88-90 deg/s reads as a twist);
- the hands at least 3.0 cm from the lid [10.0];
- the pressing foot lifted at least 7.0 cm [11.8] (under that the toe drags to the plate's 4.5 cm edge);
- the episode at most 15 s [9.2].
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a9_metrics as M  # noqa: E402

STAND_MAX_S, SLIDE_MAX_CM, SOLES_MIN, TOE_SIDE_MAX_CM = 2.0, 3.0, 3, 5.0
LID_MIN_DEG, BIN_MAX_MM, BIN_TURN_MAX_DEG, FLOOR_MAX_MM = 80., 5.0, 1.0, 2.5
YAW_RATE_MAX_DEG_S, HAND_LID_MIN_CM, SWING_MIN_CM, TOTAL_MAX_S = 60., 3.0, 7.0, 15.
START_STABLE_MIN_S, HEADING_AWAY_MAX_DEG = 5.0, 10.


def criteria(m: dict) -> dict:
    """Criterion -> True when the episode fails it."""
    return {
        'not successful': not m.get('success'),
        'failed before the press': bool(m.get('failed_before_press')),
        f'not standing stable {START_STABLE_MIN_S:.0f} s before the recording':
            (m.get('start_stable_s') or 0.) < START_STABLE_MIN_S - 1e-6,
        f'heading turned > {HEADING_AWAY_MAX_DEG:.0f} deg away on the walk':
            max(m.get('walk_heading_away_deg') or 0., m.get('walk_heading_past_deg') or 0.) > HEADING_AWAY_MAX_DEG,
        'more than one press': (m.get('presses') or 9) != 1,
        'corrective motion (notice)': (m.get('notices') or 0) > 0,
        'stop-and-go on the walk': (m.get('stop_and_go') or 0) > 0,
        f'standing before the press > {STAND_MAX_S} s': (m.get('stand_before_press_s') or 0.) > STAND_MAX_S,
        f'support foot slide > {SLIDE_MAX_CM} cm': (m.get('support_slide_cm') or 0.) > SLIDE_MAX_CM,
        f'fewer than {SOLES_MIN} sole spheres on the plate': (m.get('soles_on_plate') or 0) < SOLES_MIN,
        f'toe > {TOE_SIDE_MAX_CM} cm beside the pedal middle': abs(m.get('toe_side_cm', 99.)) > TOE_SIDE_MAX_CM,
        'toe not on the strip': not m.get('toe_on_strip', False),
        f'lid < {LID_MIN_DEG:.0f} deg at the end': (m.get('lid_end_deg') or 0.) < LID_MIN_DEG,
        'lid closed again': bool(m.get('lid_reclosed')),
        f'bin moved > {BIN_MAX_MM} mm': (m.get('bin_mm') or 0.) > BIN_MAX_MM,
        f'bin turned > {BIN_TURN_MAX_DEG} deg': (m.get('bin_turn_deg') or 0.) > BIN_TURN_MAX_DEG,
        f'sole > {FLOOR_MAX_MM} mm into the floor': (m.get('floor_mm') or 0.) > FLOOR_MAX_MM,
        f'pelvis yaw rate > {YAW_RATE_MAX_DEG_S:.0f} deg/s in the press': (m.get('press_yaw_rate_deg_s') or 0.) > YAW_RATE_MAX_DEG_S,
        f'hand < {HAND_LID_MIN_CM} cm from the lid': (m.get('hand_lid_cm') or 0.) < HAND_LID_MIN_CM,
        f'foot lifted < {SWING_MIN_CM} cm': (m.get('swing_peak_cm') or 0.) < SWING_MIN_CM,
        f'episode > {TOTAL_MAX_S:.0f} s': (m.get('total_s') or 0.) > TOTAL_MAX_S,
    }


def accepted(episode: Path) -> bool:
    """A collection's episode its QA accepted (an unfinished one has no qa.json), or a smoke's episode."""
    qa = episode/'qa.json'
    if not qa.exists():
        return episode.name == 'episode'
    return bool(json.loads(qa.read_text()).get('accepted'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--all', action='store_true', help='also the episodes the collection QA rejected')
    parser.add_argument('--json', action='store_true', help="the passes' seeds as a JSON list on the last line")
    args = parser.parse_args()
    config = M._config()
    spheres, radius = M.sole_spheres(REPO/'assets/robots/g1/collision/g1_29dof_with_inspire_official_hand_sole_outline.xml')
    passes, total, reasons = [], 0, {}
    for run in args.runs:
        for episode in M.episodes_of(run):
            if not args.all and not accepted(episode):
                continue
            total += 1
            name = f'{run.name}/{episode.name}' if episode.name != 'episode' else run.name
            try:
                m = M.metrics(episode, config, spheres, radius)
            except Exception as exc:
                print(f'{name}: ERROR {type(exc).__name__}: {exc}')
                continue
            failed = [key for key, bad in criteria(m).items() if bad]
            for key in failed:
                reasons[key] = reasons.get(key, 0) + 1
            values = (f"stable {m.get('start_stable_s')} s, heading away {m.get('walk_heading_away_deg')} / past "
                      f"{m.get('walk_heading_past_deg')} deg, longest pause in the action "
                      f"{m.get('action_pause_max_s')} s, slide {m.get('support_slide_cm')} cm, toe side "
                      f"{m.get('toe_side_cm')} cm, soles "
                      f"{m.get('soles_on_plate')}, bin {m.get('bin_mm')} mm, stand {m.get('stand_before_press_s')} s, "
                      f"total {m.get('total_s')} s, bin dy {m.get('bin_dy_cm')} cm, start beside "
                      f"{m.get('start_beside_cm')} cm / {m.get('start_yaw_off_deg')} deg")
            if failed:
                print(f"{name}: {'; '.join(failed)}  [{values}]")
            else:
                passes.append(dict(run=str(run), episode=episode.name, seed=m.get('seed')))
                print(f'{name}: PASS  [{values}]')
    print(f'{len(passes)} passes of {total} screened; rejected by: '
          + (', '.join(f'{key} {count}' for key, count in sorted(reasons.items(), key=lambda kv: -kv[1])) or 'nothing'))
    if args.json:
        print(json.dumps(passes))


if __name__ == '__main__':
    main()
