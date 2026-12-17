"""Local runtime configuration, without altering installed packages."""
from pathlib import Path
import os
import tempfile
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'output'
OUTPUT.mkdir(exist_ok=True)
RUNTIME = Path(tempfile.gettempdir()) / 'tong_newton_pour'
RUNTIME.mkdir(exist_ok=True)
tempfile.tempdir = str(RUNTIME)
os.environ['TMP'] = str(RUNTIME)
os.environ['TEMP'] = str(RUNTIME)
os.environ.setdefault('WARP_CACHE_PATH', str(RUNTIME / 'warp'))
os.environ.setdefault('OVRTX_SKIP_USD_CHECK', '1')

