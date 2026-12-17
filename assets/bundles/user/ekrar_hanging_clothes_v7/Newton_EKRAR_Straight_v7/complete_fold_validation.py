"""Sequential final checks; fail immediately rather than packaging partial results."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parent
for script in ['prepare_fold.py','validate_fold.py','check_long_fold.py','verify_fold_data.py','render_fold_scene.py']:
    print('RUNNING_CHECK',script,flush=True)
    subprocess.run([sys.executable,'-u',str(ROOT/script)],cwd=ROOT,check=True)
print('ALL_FINAL_FOLD_CHECKS_PASSED',flush=True)
