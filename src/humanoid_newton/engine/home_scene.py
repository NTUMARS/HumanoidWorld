"""Named flat material colours (RGB, roughness) of the former home_v1 compiler.

Task randomization (runtime/task_randomization.py) validates L0 `materials` choices against these names. The
home_v1 scene compiler itself is not part of this repository.
"""

MATERIALS = {
    'glass': ((0.75, 0.86, 0.9), 0.12),
    'oak': ((0.49, 0.34, 0.20), 0.65),
    'cream': ((0.78, 0.76, 0.68), 0.65),
    'white': ((0.83, 0.82, 0.77), 0.75),
    'stone': ((0.66, 0.65, 0.59), 0.6),
    'black': ((0.025, 0.027, 0.027), 0.45),
    'linen': ((0.78, 0.75, 0.66), 0.95),
    'tile': ((0.65, 0.66, 0.64), 0.6),
    'walnut': ((0.25, 0.13, 0.075), 0.62),
    'rust': ((0.48, 0.20, 0.12), 0.78),
    'sage': ((0.31, 0.38, 0.29), 0.78),
    'terracotta': ((0.56, 0.27, 0.16), 0.72),
    'retro_tile': ((0.25, 0.20, 0.16), 0.68),
}
