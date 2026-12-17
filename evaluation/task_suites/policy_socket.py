"""Keep model-service Unix socket names short while retaining outputs in the run directory."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def short_policy_directory(output, *, prefix="hb_policy_"):
    output = Path(output).resolve(strict=True)
    if not output.is_dir():
        raise NotADirectoryError(output)
    with TemporaryDirectory(prefix=prefix) as temp:
        link = Path(temp) / "run"
        link.symlink_to(output, target_is_directory=True)
        yield link