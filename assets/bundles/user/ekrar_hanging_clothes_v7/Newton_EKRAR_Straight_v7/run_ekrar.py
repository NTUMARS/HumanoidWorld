"""Launch the actual EKRAR hanging-clothes Newton scene."""
from pathlib import Path
import runpy,sys
if '--ekrar' not in sys.argv:sys.argv.append('--ekrar')
runpy.run_path(str(Path(__file__).with_name('run_newton.py')),run_name='__main__')
