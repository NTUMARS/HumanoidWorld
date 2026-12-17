"""Validate the entire G1 case inventory without starting a simulation."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

from evaluation import run
from evaluation.hb_eval.reporting import selected_outputs
from evaluation.task_suites.prepare_runs import prepare


def inventory():
    tasks = {k: t for k, t in run.load_tasks().items() if t["robot"] == "g1"}
    models = json.loads((ROOT / "evaluation/g1-asset-smoke.json").read_bytes())
    if set(tasks) != set(models) or len(tasks) != 22 or "a26" in tasks:
        raise ValueError("Task registry and G1 smoke map are inconsistent")
    options = SimpleNamespace(dry_run=True, workers=1, gpus="0", server_gpu=0, n=None, pick=None,
                              budget_s=None, task_text=None, wait_empty_mb=0, include_blocked=False)
    counts = Counter()
    items = []
    for name, spec in sorted(tasks.items()):
        expected = dict(plain=50, A=100, B=50, C=50, D=50)
        if name != "c6":
            expected["E"] = 50
        if spec["categories"] != expected or spec.get("blocked") or spec.get("blocked_cases"):
            raise ValueError(f"Unexpected or blocked categories in {name}")
        runner = spec["runner"]
        policy = models[name]
        for category, count in spec["categories"].items():
            out = ROOT / "results" / name / category
            cmd, = run.commands(spec, category, policy, out, options)
            if runner["kind"] == "task_suites":
                suite = "ordinary" if category == "plain" else "generalization"
                rows = prepare(runner["task"], suite, [policy], None if category == "plain" else category)
                names = [line.split()[2].split("/")[-1] for line in rows]
            else:
                paths = selected_outputs(spec, policy, cmd, {"HB_DR_OUT": str(out)})
                names = [p.name for p in paths]
            if len(names) != count or len(set(names)) != count or count <= 0:
                raise ValueError(f"{name}/{category} declares {count} cases, found {len(set(names))} distinct cases")
            items.append(dict(task=name, category=category, count=count, cases=names))
            counts[category] += count
    if len(items) != 131 or sum(counts.values()) != 7650:
        raise ValueError(f"Unexpected G1 totals: {counts}")
    return dict(tasks=len(tasks), groups=len(items), episodes=sum(counts.values()),
                by_category=dict(counts), inventory=items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Save task-local case IDs to a new file")
    args = parser.parse_args()
    os.environ.update(HB_PYTHON=sys.executable, HF_HUB_OFFLINE="1", HB_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1")
    data = inventory()
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    print(json.dumps({k: v for k, v in data.items() if k != "inventory"}))


if __name__ == "__main__":
    main()
