"""Keep Warp compiler paths ASCII on Windows; caller may override the cache folder."""
from pathlib import Path
import os, tempfile

def configure():
    # OpenUSD's parallel native physics parser is unstable in this Windows build.
    os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
    fallback=Path.home()/'AppData/Local/Temp/newton-beige-hamper'
    runtime=Path(os.environ.get('HAMPER_RUNTIME_DIR',fallback))
    runtime.mkdir(parents=True,exist_ok=True)
    os.environ['TMP']=str(runtime);os.environ['TEMP']=str(runtime)
    os.environ['WARP_CACHE_PATH']=str(runtime/'warp_cache')
    tempfile.tempdir=str(runtime)
    return runtime
