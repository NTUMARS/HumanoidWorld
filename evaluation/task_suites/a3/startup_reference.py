"""A3 SONIC startup reference, independent of the filesystem's directory order.

SONIC loads every motion folder of its reference directory and starts from the first one the directory listing
returns. With the delivery's reference/example/ that order depends on the filesystem holding the checkout: the
published A3 results (ODE-MLP 31/50) started from macarena_001__A545_M on the evaluation host's system
disk, while the same checkout on tmpfs started from walking_quip_360_R_002__A428_M, which changed SONIC's first
motor targets, the stable-start step and the A3 outcomes. A directory holding only the published
startup motion pins it.
"""
import shutil
from pathlib import Path

from humanoid_newton.runtime.project_catalog import REPO_ROOT

STARTUP_MOTION = 'macarena_001__A545_M'
EXAMPLES = REPO_ROOT / 'whole_body_controller' / 'gear_sonic_deploy' / 'reference' / 'example'


def write_startup_reference(directory, motion=STARTUP_MOTION):
    """Copy the A3 startup motion into ``directory`` (alone) and return the directory for SONIC."""
    directory = Path(directory)
    source = EXAMPLES / motion
    if not (source / 'metadata.txt').is_file():
        raise FileNotFoundError(f'SONIC startup motion missing: {source}')
    target = directory / motion
    if not target.is_dir():
        shutil.copytree(source, target)
    extra = sorted(p.name for p in directory.iterdir() if p.name != motion)
    if extra:
        raise ValueError(f'{directory} must hold only the startup motion, found {extra}')
    return directory
