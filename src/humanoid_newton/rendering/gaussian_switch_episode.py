"""Render recorded A26 poses against static original room008 Gaussians.

The scan has baked illumination. A recorded mechanical flag drives an explicitly
approximate whole-image linear-RGB exposure and USD lighting of mesh objects.
No simulation, Gaussian field edits, interpolation or frame resampling occurs.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
from pxr import Sdf, Usd

from .episode_render import (VideoWriter, build_stage, cameras_record, check_video,
                            raw_gray_fraction, raw_flat_fraction, read_episode, to_uint8)
from .splat_render import frame_sequence, render_frames
from .switch_lighting import author_switch_lighting, apply_display_light_gain, gaussian_switch_gains


def render_switch_episode(episode, *, original_background, switch_center, outward_normal,
                          size=(640, 400), fps=30):
    episode = Path(episode)
    frames = [json.loads(line) for line in (episode/'frames.jsonl').read_text().splitlines()]
    metadata, rows, poses = read_episode(episode)
    if len(frames) != len(rows) or fps != int(metadata.get('frame_fps') or 30):
        raise ValueError('The native action/state/video clock must remain unchanged')
    if any(f['physics_step'] != s['physics_step'] or abs(f['sim_time_s']-s['sim_time']) > 1e-9
           for f, s in zip(frames, rows)):
        raise ValueError('Action/state source clocks disagree')
    work = episode/'gaussian_render_work'
    work.mkdir(exist_ok=False)
    views = ('ego_view', 'chest', 'world')
    if any((episode/(v+'.mp4')).exists() for v in views):
        raise FileExistsError('Preserve existing videos')
    center, normal = np.asarray(switch_center), np.asarray(outward_normal)
    tangent = np.cross([0, 0, 1.], normal)
    world = {'world': (center+2.4*normal+1.2*tangent+[0, 0, .6], center+[0, 0, -.35])}
    sequence = frame_sequence(len(frames))
    stage_path = work/'render.usdc'
    info = build_stage(stage_path, metadata, poses, sequence, views[:2], size, world)
    stage = Usd.Stage.Open(str(stage_path))
    background = stage.GetPrimAtPath('/World/envs/env_0/gaussian_background')
    background.GetReferences().SetReferences([Sdf.Reference(str(Path(original_background).resolve()))])
    lights = author_switch_lighting(stage, frames, sequence)
    fields = [p for p in stage.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat']
    if not fields or any(a.GetTimeSamples() for p in fields for a in p.GetAttributes()):
        raise ValueError('Original Gaussian fields must exist and stay static')
    stage.GetRootLayer().Save()
    gains = gaussian_switch_gains(frames, fps=fps)
    writers = {v: VideoWriter(episode/('.'+v+'.rendering.mp4'), size, fps) for v in views}
    for writer in writers.values():
        writer.stream.options = {'crf': '18', 'preset': 'veryfast'}
    metrics = {v: [] for v in views}
    count = 0
    try:
        for i, images in enumerate(render_frames(stage_path, info['products'], len(frames), work/'render.log')):
            if len(images) != 3:
                raise ValueError('Missing a camera product')
            for v, image in zip(views, images):
                rgb = to_uint8(image)
                metrics[v].append(dict(gray_fraction=raw_gray_fraction(image),
                    flat_fraction=raw_flat_fraction(image), rgb_std=float(rgb.std())))
                writers[v].write(apply_display_light_gain(rgb, gains[i]))
            count += 1
            if i % 60 == 0:
                print('Gaussian source frame', i+1, '/', len(frames), flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    if count != len(frames):
        raise ValueError('Incomplete render')
    # Full splat loss is close to a flat, gray image. Preserve the measurements
    # for every frame; manual visual review additionally checks scan appearance.
    bad = {v: [i for i, r in enumerate(values) if r['gray_fraction'] > .98 or r['rgb_std'] < 2.]
           for v, values in metrics.items()}
    receipt = dict(source_frames=len(frames), fps=fps, size=list(size),
        gaussian_chunks=len(fields), gaussian_fields_static=True, lights=lights,
        source_gains=gains, effect='Approximate whole-image linear-RGB exposure',
        camera_frame_metrics=metrics, blank_frames=bad,
        source_frames_sha256=hashlib.sha256((episode/'frames.jsonl').read_bytes()).hexdigest(),
        source_states_sha256=hashlib.sha256((episode/'states.jsonl').read_bytes()).hexdigest())
    (work/'effects.json').write_text(json.dumps(receipt, indent=2)+'\n')
    if any(bad.values()):
        raise ValueError('Blank or splatless frames detected; retain failed render for diagnosis')
    for v in views:
        path = episode/('.'+v+'.rendering.mp4')
        check_video(path, count, size, fps)
        path.rename(episode/(v+'.mp4'))
    cameras = cameras_record(views[:2], size, parent_label=info['torso_label'], world_cameras=world,
                            render=dict(frames=count, fps=fps, original_gaussians=True,
                                        approximate_mechanical_light_effect=True))
    (episode/'cameras.json').write_text(json.dumps(cameras, indent=2)+'\n')
    return receipt
