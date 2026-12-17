"""Summary of a9 closed-loop rollouts (evaluation/runners/a9_policy_eval.py, run by evaluation/eval_queue.py through
tools/policy_eval/eval_plain.sh): b1's summary (evaluation/runners/task_data/b1/tools/policy_eval/summarize.py: per policy the success
count with a Wilson 95 % interval, the stage reach, the success times, the stop reasons, a per-seed table across
policies; invalid rollouts listed and never counted) with a9's stage events, each at its first frame: at_bin (the
pelvis within 0.75 m of the bin), foot_on_pedal, pedal_pressed (10 deg down under the left foot), lid_open (45 deg),
lid_held (open for 1 s on the pressed pedal), success (the task's run_reward: also standing and still, with the bin
within the evaluation's 5 cm, the runner's BIN_TOL_M). Dataset replays (mode replay) are not counted here: tools/policy_eval/replay_dataset.py summarizes those.
Writes summary.json and summary.md into --dir.

    python3 evaluation/runners/task_data/a9/tools/policy_eval/summarize.py --dir <evaluation folder>
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('b1_summarize', HERE.parents[3]/'b1/tools/policy_eval/summarize.py')
b1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b1)
b1.STAGES = ['at_bin', 'foot_on_pedal', 'pedal_pressed', 'lid_open', 'lid_held', 'success']
b1.LABELS = dict(at_bin='at the bin', foot_on_pedal='foot on the pedal', pedal_pressed='pedal pressed',
                 lid_open='lid open (45 deg)', lid_held='lid held 1 s', success='success')
b1.__doc__ = __doc__

if __name__ == '__main__':
    b1.main()
    folder = Path(sys.argv[sys.argv.index('--dir') + 1])
    lines = (folder/'summary.md').read_text().replace('# b1 closed-loop evaluation', '# a9 closed-loop evaluation', 1)
    rows = ['', '## Per rollout', '',
            '| seed | success | time s | stop | lid peak deg | pedal peak deg | bin moved mm | nearest to the bin m | failed checks |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in sorted(b1.load(folder), key=lambda r: (r['policy'], r['seed'])):
        task = r['task'] if isinstance(r.get('task'), dict) else {}  # after an error it is still the task id
        failed = [k for k, v in (r.get('checks_at_end') or {}).items() if not v]
        rows.append(f"| {r['seed']} | {r.get('success')} | {r.get('success_time_s') or ''} | "
                    f"{r.get('invalid') or r.get('error') or r.get('stop_reason')} | {task.get('lid_peak_deg')} | "
                    f"{task.get('pedal_peak_deg')} | {task.get('bin_moved_max_mm')} | {task.get('min_pelvis_to_bin_m')} | "
                    f"{', '.join(failed)} |")
    (folder/'summary.md').write_text(lines + '\n'.join(rows) + '\n')
    print('\n'.join(rows))
