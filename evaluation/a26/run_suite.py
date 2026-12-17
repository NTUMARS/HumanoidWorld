"""Compatibility entry forwarding to main's shared task suite."""
import sys


def main():
    from evaluation.task_suites.run_suite import main as shared
    sys.argv[1:1] = ["--task", "A26"]
    return shared()


if __name__ == "__main__":
    raise SystemExit(main())
