"""Project OVRTX profile for offline renders of Gaussian-splat scenes: stills and videos without shimmer.

Use this for every offline OVRTX still or video of a splat scene (evidence, previews, episode replays):

- RealTimePathTracing at 16 samples per renderer step (`omni:rtx:rtpt:spp`). The PathTracing setting
  `omni:rtx:pt:samplesPerPixel` does not apply to RTPT; without the RTPT one, each frame's noise differs.
- DLSS frame generation and PT DLSS off: particle fields artifact with generated frames.
- Gaussian self-shadow distance 40 (`GAUSSIAN_SELF_SHADOW_DISTANCE`): only for splats that cast shadows.
- One renderer step per recorded frame, CPU transform reads.
- Videos: the temporal denoiser is warmed up on 16 leading frames that repeat frame 0 as authored time samples
  (`frame_sequence`); they are rendered and dropped. Re-rendering one time code, or times before the first sample,
  gives the renderer no scene update and leaves the start shimmering (0.31 vs 0.15 frame-to-frame MAE).
- Stills: a static stage accumulated over `steps` renderer steps.
- Nested refractive volumes (opt-in, `apply_transmission_budget`): RTPT stops a path after 3 specular/transmission
  bounces. A camera ray through a solid glass tumbler holding refractive water crosses about six interfaces (two
  walls, the water), so the water and the far wall render black at the default. Stages with glass holding liquid
  raise both RTPT bounce limits to 8; every other setting of the profile stays as above.

Evidence, static-region frame-to-frame MAE on 0-255: unconverged PathTracing 2.03 -> this profile 0.09 on
a lab walk; RTPT at its default samples with 8 steps per frame 0.39 -> 0.15 with this profile and warm-up.

    sequence = frame_sequence(frame_count)             # author time code c with recorded frame sequence[c]
    products = [add_product(...)]                      # any RenderProduct prims on the stage
    apply_splat_render_profile(stage, products)        # stage: timeCodesPerSecond 1
    stage.GetRootLayer().Save()
    for images in render_frames(stage_path, products, frame_count, log_path):
        ...                                            # recorded frames 0..frame_count-1, in order
"""
MODE = 'RealTimePathTracing'
# Gaussian self-shadow distance (carb /rtx/raytracing/gaussian/selfShadowDistance; the renderer's default acts like
# about 10): how far from a splat its shadow rays ignore other splats. It only matters where splats cast shadows
# (primvars:doNotCastShadows false; none by default, e.g. a soft cushion, rendering/soft_volume_splats.py); renders
# without such splats are unchanged by it (1.8-2.5 mean absolute difference with and without the setting, the same
# as two renders of one setting).
# A small distance mottles the casting object's own surface, a large one loses its contact shadow. Measured on the
# cushion (bed just under its near edge against no shadow; its face while carried):
#   default 0.60, grey smudges lying and carried | 30: 0.64, clean lying, mottled carried | 50: 0.67, some mottling
#   70: 0.70, clean lying, faint shading carried | 100: 0.76, clean, the bed shadow hard to see
# Those were with every chunk casting. At 70 a finger pressing the cushion still left dark specks that came and went:
# the top surface shadowed its own tilted neighbour chunks. The cushion now casts from its lower half only
# (display.cast_shadows.below_frac; facing_up_max first, soft_volume_splats), which removes them, and 40 restores
# most of the contact shadow (bed band under the near edge against no shadow, specks per frame:
# all casting 70: 0.887, 89.5 | sides 70: 0.935, 13.7 | sides 40: 0.916, 13.3 | no casting: 1.0, 16.4).
GAUSSIAN_SELF_SHADOW_DISTANCE = 40.
SAMPLES_PER_STEP = int(__import__('os').environ.get('HB_RTPT_SPP', 16))  # HB_RTPT_SPP overrides the default 16
WARMUP_FRAMES = 16


def apply_splat_render_profile(stage, product_paths, samples_per_step=SAMPLES_PER_STEP):
    """Author the profile on existing RenderProduct prims (before the stage is opened by OVRTX)."""
    from pxr import Sdf
    for path in product_paths:
        prim = stage.GetPrimAtPath(str(path))
        if not prim or prim.GetTypeName() != 'RenderProduct':
            raise ValueError(f'Not a RenderProduct: {path}')
        prim.CreateAttribute('omni:rtx:rendermode', Sdf.ValueTypeNames.Token).Set(MODE)
        prim.CreateAttribute('omni:rtx:rtpt:spp', Sdf.ValueTypeNames.Int).Set(int(samples_per_step))
        prim.CreateAttribute('omni:rtx:dlss:frameGeneration', Sdf.ValueTypeNames.Bool).Set(False)
        prim.CreateAttribute('omni:rtx:pt:dlss:enabled', Sdf.ValueTypeNames.Bool).Set(False)
        prim.CreateAttribute('omni:rtx:raytracing:gaussian:selfShadowDistance', Sdf.ValueTypeNames.Float).Set(
            GAUSSIAN_SELF_SHADOW_DISTANCE)


TRANSMISSION_BOUNCES = 8


def apply_transmission_budget(stage, product_paths, bounces=TRANSMISSION_BOUNCES):
    """Opt-in RTPT bounce budget for nested refractive volumes (glass holding liquid) on existing RenderProducts.

    OVRTX 0.4.1 caps specular / transmission paths with ``maxSpecularAndTransmissionBounces`` (default 3). OVRTX 0.5.1
    removed that attribute (0.5 ignores it): ``maxBounces`` is the budget of every path and
    ``extraSpecularAndTransmissiveBounces`` (default 0) adds to it, so ``maxBounces`` alone gives the same budget.
    Checked on an H2 pour episode: the glass of water renders as with 0.4.1.
    """
    from pxr import Sdf
    for path in product_paths:
        prim = stage.GetPrimAtPath(str(path))
        if not prim or prim.GetTypeName() != 'RenderProduct':
            raise ValueError(f'Not a RenderProduct: {path}')
        for name in ('omni:rtx:rtpt:maxBounces', 'omni:rtx:rtpt:maxSpecularAndTransmissionBounces'):
            prim.CreateAttribute(name, Sdf.ValueTypeNames.UInt).Set(int(bounces))


def frame_sequence(frame_count, warmup_frames=WARMUP_FRAMES):
    """Recorded frame index for each time code of a video stage: frame 0 repeated warmup_frames times, then all."""
    return [0]*warmup_frames+list(range(frame_count))


def _steps(stage_path, products, times, log_path, var_name):
    """Yield the images of one renderer step per USD time (seconds) in `times`."""
    from humanoid_newton.rendering.render_vars import render_var
    import numpy as np
    import ovrtx
    import ovstage
    import os
    # HB_OVRTX_CUDA_GPUS (unset: OVRTX's own choice, as before): the CUDA device indices the renderer may use, e.g. "0"
    # with CUDA_VISIBLE_DEVICES=<card> to keep each renderer on its own card of a multi-GPU machine. Device choice
    # only; the render settings stay this module's.
    renderer = ovrtx.Renderer(ovrtx.RendererConfig(log_file_path=str(log_path), read_gpu_transforms=False,
                                                   active_cuda_gpus=os.environ.get('HB_OVRTX_CUDA_GPUS') or None))
    native = ovstage.Stage('humanoid.splat_render')
    products = [str(path) for path in products]
    try:
        renderer.attach_ovstage(native)
        ovstage.population.open_usd(native, str(stage_path), ordinal=1, time_code=0.)
        native.advance_write_floor(1, ovstage.Scope.ALL).wait()
        for step, time in enumerate(times):
            ordinal = step+2
            ovstage.population.update_from_usd_time(native, ordinal, float(time))
            native.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
            results = renderer.step(set(products), .1, ordinal=ordinal)
            images = {}
            for name, result in results.items():
                for frame in result.frames:
                    mapped = render_var(frame, var_name).map(device=ovrtx.Device.CPU)
                    view = np.from_dlpack(mapped)
                    images[str(name)] = view.copy()[..., :3].astype(np.float32)
                    del view
                    mapped.unmap()
                    del mapped
            del results
            yield [images[name] for name in products]
    finally:
        renderer.detach_ovstage()
        native.destroy()
        renderer.destroy()


def render_frames(stage_path, product_paths, frame_count, log_path, *, warmup_frames=WARMUP_FRAMES, var_name='LdrColor'):
    """Yield, per recorded frame, a list of HxWx3 float32 images in product order. The stage holds
    warmup_frames+frame_count time codes laid out by frame_sequence (timeCodesPerSecond 1); the warm-up is dropped."""
    for code, images in enumerate(_steps(stage_path, product_paths, range(warmup_frames+frame_count), log_path, var_name)):
        if code >= warmup_frames:
            yield images


def render_still(stage_path, product_paths, log_path, *, steps=32, var_name='LdrColor'):
    """One image per product of a static stage, accumulated over `steps` renderer steps at time 0."""
    images = None
    for images in _steps(stage_path, product_paths, [0.]*steps, log_path, var_name):
        pass
    return images
