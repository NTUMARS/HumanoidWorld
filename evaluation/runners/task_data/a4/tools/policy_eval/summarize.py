"""Summary of a4 closed-loop rollouts (evaluation/runners/a4_policy_eval.py, run by evaluation/eval_queue.py through
tools/policy_eval/eval_plain.sh): b1's summary (evaluation/runners/task_data/b1/tools/policy_eval/summarize.py: per policy the success
count with a Wilson 95 % interval, the stage reach, the success times, the stop reasons, a per-seed table across
policies; invalid rollouts listed and never counted) with a4's stage events, each at its first frame: garment_woke (a
hand within 10 cm), hand_at_garment, garment_enclosed (a closed hand with the cloth in it), garment_pinned (the grip
pin holds it; pin on only), garment_off_rack, garment_held_off, success (the task's run_reward). Dataset replays (mode
replay) are not counted here: tools/policy_eval/replay_dataset.py summarizes those. Writes summary.json and summary.md
into --dir.

    python3 evaluation/runners/task_data/a4/tools/policy_eval/summarize.py --dir <evaluation folder>
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('b1_summarize', HERE.parents[3]/'b1/tools/policy_eval/summarize.py')
b1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b1)
b1.STAGES = ['garment_woke', 'hand_at_garment', 'garment_enclosed', 'garment_pinned', 'garment_off_rack',
             'garment_held_off', 'success']
b1.LABELS = dict(garment_woke='hand within 10 cm', hand_at_garment='hand at garment', garment_enclosed='hand closed on it',
                 garment_pinned='grip pin holds', garment_off_rack='off the rack', garment_held_off='held off the rack',
                 success='success')
b1.__doc__ = __doc__

if __name__ == '__main__':
    b1.main()
    folder = Path(sys.argv[sys.argv.index('--dir') + 1])
    lines = (folder/'summary.md').read_text().replace('# b1 closed-loop evaluation', '# a4 closed-loop evaluation', 1)
    rows = ['', '## Per rollout', '',
            '| seed | success | time s | stop | grip pin | last stage | nearest hand to garment m | rack moved m | rack tilt deg | failed checks |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in sorted(b1.load(folder), key=lambda r: (r['policy'], r['seed'])):
        task = r['task'] if isinstance(r.get('task'), dict) else {}  # after an error it is still the task id
        failed = [k for k, v in (r.get('checks_at_end') or {}).items() if not v and k not in ('pinned_right', 'enclosed_right')]
        stages = [e['name'] for e in r.get('stages', [])]
        rows.append(f"| {r['seed']} | {r.get('success')} | {r.get('success_time_s') or ''} | "
                    f"{r.get('invalid') or r.get('error') or r.get('stop_reason')} | {r.get('grip_pin')} | "
                    f"{stages[-1] if stages else ''} | {task.get('min_hand_to_garment_m')} | "
                    f"{task.get('max_rack_moved_m')} | {task.get('max_rack_tilt_deg')} | {', '.join(failed)} |")
    (folder/'summary.md').write_text(lines + '\n'.join(rows) + '\n')
    print('\n'.join(rows))
