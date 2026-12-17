"""Re-score finished a18 / a17 policy runs under relaxed success criteria.

Offline and CPU only: reads a run folder of h2_sharpa_policy_eval.py or h2_sharpa_cropped_eval.py (results.jsonl
rows, episode_NNN/policy_queries.jsonl, episode_NNN/session/combined_states.npz) and writes
<run>/relaxed_rescore.json. The evaluators and their stored outcomes are not changed.

a18 pour (a 35 mL spill still counts if more than 150 mL is in the cup): cup >= 150 mL and spill <= 35 mL
(the evaluator: <= 10 mL), with the evaluator's other no-2cm checks kept (pitcher upright >= 0.95, released, standing,
props unmoved; the 2 cm put-back is not required). Success when this holds for SUSTAIN_S at the query
snapshots (the evaluator's early end) or in the end state.

a17 bottle cap (the cap screwed off counts, whatever its height; the evaluator also needs the cap >= 20 mm
above the mouth in >= 2 pads with the bottle held and lifted, for 3 s). Two readings of "screwed off", both on the
50 Hz thread record, with the robot standing and the props unmoved:
  removed    the thread model's `removed`: screwed out past the thread start and lifted off the mouth once
             (3 x capture_above_m = 18 mm, src/humanoid_newton/engine/screw_coupling.py); no height or hold after it.
  unscrewed  engaged with turns <= 0: screwed out past the thread start, the cap resting loose on the mouth.

    .venv_sim/bin/python evaluation/runners/h2_sharpa_relaxed_rescore.py --task pour <run> [<run> ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SUSTAIN_S = 3.0  # h2_sharpa_policy_eval.SUSTAIN_S
POUR = dict(min_cup_ml=150., max_spill_ml=35., evaluator_max_spill_ml=10.)
POUR_OTHER = ('pitcher_up', 'released', 'standing', 'props_unmoved')


def queries(ep: Path) -> list[dict]:
    return [json.loads(line) for line in (ep / 'policy_queries.jsonl').read_text().splitlines()]


def held_since(rows: list[dict], ok) -> float | None:
    since = None
    for q in rows:
        if ok(q):
            since = q['time_s'] if since is None else since
            if q['time_s'] - since >= SUSTAIN_S:
                return since
        else:
            since = None
    return None


def pour_episode(ep: Path, row: dict) -> dict:
    o = row['outcome']
    rows = queries(ep)

    def ok(q):
        return (q['cup_ml'] >= POUR['min_cup_ml'] and q['spill_ml'] <= POUR['max_spill_ml']
                and not set(POUR_OTHER) & set(q['failed_now']))

    end_ok = (o['cup_ml'] >= POUR['min_cup_ml'] and o['spill_ml'] <= POUR['max_spill_ml']
              and all(o['checks'][k] for k in POUR_OTHER))
    since = held_since(rows, ok)
    return dict(episode=row['episode'], success=bool(since is not None or end_ok),
                success_from_s=since if since is not None else (row['sim_time_s'] if end_ok else None),
                evaluator_success=o['success'], cup_ml=o['cup_ml'], spill_ml=o['spill_ml'],
                pitcher_up=o['pitcher_up'], released=o['checks']['released'])


def bottle_episode(ep: Path, row: dict) -> dict:
    o = row['outcome']
    z = np.load(ep / 'session/combined_states.npz', allow_pickle=True)
    t = z['time']
    thread = [json.loads(x)['cap_thread'] for x in z['screw_state_json']]
    removed = np.array([bool(s.get('removed')) and not bool(s.get('engaged')) for s in thread])
    engaged = np.array([bool(s.get('engaged')) for s in thread])
    turns = np.array([s.get('turns') or 0. for s in thread], float)
    unscrewed = engaged & (turns <= 0.)
    base = bool(not o['fallen'] and not o['props_moved'])
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.
    out = dict(episode=row['episode'], evaluator_success=o['success'], standing_props_unmoved=base,
               min_turns=round(float(turns[engaged].min()), 4) if engaged.any() else None)
    for name, mask in (('removed', removed), ('unscrewed', unscrewed)):
        out[name] = dict(success=bool(base and mask.any()),
                         first_s=round(float(t[np.argmax(mask)]), 2) if mask.any() else None,
                         total_s=round(float(mask.sum()) * dt, 1))
    return out


def rescore(run: Path, task: str) -> dict:
    rows = [json.loads(line) for line in (run / 'results.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r.get('status') == 'done']
    episodes = [(pour_episode if task == 'pour' else bottle_episode)(run / f"episode_{r['episode']:03d}", r)
                for r in sorted(rows, key=lambda r: r['episode'])]
    n = len(episodes)
    if task == 'pour':
        ok = [e['episode'] for e in episodes if e['success']]
        summary = dict(criteria=dict(POUR, other_checks=POUR_OTHER, sustain_s=SUSTAIN_S), episodes=n,
                       successes=len(ok), success_rate=round(len(ok) / n, 4) if n else None, successful_episodes=ok)
    else:
        summary = dict(episodes=n, criteria=dict(removed='thread `removed` (out past the thread start, lifted 18 mm '
                                                         'off the mouth once), standing, props unmoved',
                                                 unscrewed='thread engaged with turns <= 0 (loose on the mouth), '
                                                           'standing, props unmoved'))
        for name in ('removed', 'unscrewed'):
            ok = [e['episode'] for e in episodes if e[name]['success']]
            summary[name] = dict(successes=len(ok), success_rate=round(len(ok) / n, 4) if n else None,
                                 successful_episodes=ok)
    summary['evaluator_successes'] = sum(e['evaluator_success'] for e in episodes)
    result = dict(run=str(run), task=task, rescorer='evaluation/runners/h2_sharpa_relaxed_rescore.py',
                  owner_rule='2026-11-16 relaxed criteria for GR00T', summary=summary, per_episode=episodes)
    (run / 'relaxed_rescore.json').write_text(json.dumps(result, indent=1) + '\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=('pour', 'bottle'), required=True)
    p.add_argument('runs', type=Path, nargs='+')
    args = p.parse_args()
    for run in args.runs:
        print(run, json.dumps(rescore(run, args.task), indent=1), flush=True)


if __name__ == '__main__':
    main()
