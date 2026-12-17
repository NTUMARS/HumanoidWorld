"""Opt-in OVRTX scene exports for render debugging.

Isaac Lab's OVRTX renderer writes `pre_ovrtx_renderer_stage.usda` and
`ovrtx_renderer_stage.usda` (100-230 MB each) whenever `temp_usd_dir` is set;
nothing reads them back. Set HUMANOID_RENDER_STAGE_DUMP=1 to keep them.
"""
import os

ENV = 'HUMANOID_RENDER_STAGE_DUMP'


def render_stage_dump_dir(output):
    """Directory for the renderer's USD debug exports, or None (the default: no exports)."""
    value = os.environ.get(ENV, '0')
    if value not in ('0', '1'):
        raise ValueError(f'{ENV} must be 0 or 1')
    return str(output) if value == '1' else None
