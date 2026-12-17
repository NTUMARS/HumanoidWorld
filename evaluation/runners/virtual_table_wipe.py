"""CPU preview of a persistent surface stain erased by a contacting tool footprint.

The mask update takes a surface-local tool pose, bottom height and elapsed time.
The demo supplies scripted poses; later experiments can supply measured poses.
No robot, liquid solver or benchmark success criterion is implemented here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from humanoid_newton.rendering.episode_render import VideoWriter, check_video


def smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


class SurfaceStain:
    """Surface-local opacity and contact-only removal, independent of rendering."""

    def __init__(self, config):
        self.config = config
        width, height = config['mask_size_px']
        sx, sy = config['table_size_m']
        self.x, self.y = np.meshgrid(
            (np.arange(width) + .5) / width * sx - sx / 2,
            sy / 2 - (np.arange(height) + .5) / height * sy)
        opacity = np.zeros((height, width))
        yaws = config.get('stain_blob_yaw_deg', [0.] * len(config['stain_blobs']))
        phases = config.get('stain_edge_phase_rad', [0.] * len(config['stain_blobs']))
        if len(yaws) != len(config['stain_blobs']) or len(phases) != len(yaws):
            raise ValueError('Stain orientation/edge arrays must match the blob count')
        for (cx, cy, rx, ry), yaw, phase in zip(config['stain_blobs'], yaws, phases):
            c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            x, y = self.x - cx, self.y - cy
            dx, dy = (c*x+s*y)/rx, (-s*x+c*y)/ry
            angle = np.arctan2(dy, dx)
            radius = np.hypot(dx, dy) / (1 + .07 * np.sin(5 * angle+phase) + .04 * np.cos(9 * angle-phase))
            opacity = np.maximum(opacity, .82 * smooth((1.02 - radius) / .22))
        self.initial = opacity.astype(np.float32)
        self.opacity = self.initial.copy()
        self.swept = np.zeros_like(self.opacity, dtype=bool)

    def update(self, xy, yaw, bottom_z, dt):
        if bottom_z > self.config['contact_tolerance_m']:
            return
        dx, dy = self.x - xy[0], self.y - xy[1]
        c, s = np.cos(yaw), np.sin(yaw)
        u, v = c * dx + s * dy, -s * dx + c * dy
        hx, hy = np.array(self.config['tool_size_m'][:2]) / 2
        edge = np.minimum(hx - np.abs(u), hy - np.abs(v))
        footprint = smooth(edge / self.config['edge_feather_m'])
        self.swept |= footprint > 0
        self.opacity *= np.exp(-self.config['removal_rate_per_s'] * dt * footprint)
        # Cutoff is local: untouched faint droplets must never vanish globally.
        cleared = (footprint > 0) & (self.opacity < self.config['opacity_cutoff'])
        self.opacity[cleared] = 0


def tool_pose(config, time):
    start, end = np.array(config['start_xy_m']), np.array(config['end_xy_m'])
    hover = config['hover_height_m']
    for phase, duration in config['phases']:
        if time <= duration + 1e-9:
            t = smooth(time / duration)
            if phase == 'before': return phase, start, hover
            if phase == 'lower': return phase, start, hover * (1 - t)
            if phase == 'wipe': return phase, start + t * (end - start), 0.0
            if phase == 'lift': return phase, end, hover * t
            if phase == 'hover_return': return phase, end + t * (start - end), hover
            return phase, start, hover
        time -= duration
    return 'after', start, hover


def wood_texture(stain):
    x, y = stain.x, stain.y
    grain = (2 * np.sin(y * 1800 + 2 * np.sin(x * 24))
             + 1.3 * np.sin(y * 5100 + np.sin(x * 45)))
    base = np.array([220, 199, 167]) + grain[..., None] * np.array([1, .9, .7])
    return np.clip(base, 0, 255).astype(np.uint8)


def render(config, stain, texture, xy, bottom, phase, time, remaining):
    size = tuple(config['video_size_px'])
    image = Image.new('RGB', size, (243, 246, 249))
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    title = ImageFont.truetype(font_path, 27)
    font = ImageFont.truetype(font_path, 19)
    small = ImageFont.truetype(font_path, 16)
    d = ImageDraw.Draw(image)
    d.text((32, 24), 'Wiping preview | virtual spill removal', font=title, fill=(26, 42, 59))
    d.text((32, 68), 'Contacting tool clears color locally. The clean surface stays clean.', font=font, fill=(73, 87, 102))
    alpha = stain.opacity[..., None]
    surface = Image.fromarray(np.uint8(texture * (1 - alpha) + np.array(config['stain_color_rgb']) * alpha)).convert('RGBA')
    sx, sy = config['table_size_m']
    width, height = config['mask_size_px']
    projection = np.array([[.9396926, .3420201, 0], [.1710101, -.4698463, -.8660254]]) * 1750
    origin = np.array([455, 365])

    def project(points):
        return np.asarray(points) @ projection.T + origin

    corners = np.array([[-sx/2, -sy/2, 0], [sx/2, -sy/2, 0], [sx/2, sy/2, 0], [-sx/2, sy/2, 0]])
    top = project(corners)
    lower = project(corners - [0, 0, .018])
    d.polygon([tuple(p) for p in top[[0, 1]]] + [tuple(p) for p in lower[[1, 0]]], fill=(173, 144, 107))
    d.polygon([tuple(p) for p in top[[1, 2]]] + [tuple(p) for p in lower[[2, 1]]], fill=(186, 156, 118))
    # Inverse orthographic mapping preserves the same opacity field in both views.
    inverse = np.linalg.inv(projection[:, :2])
    pixels = np.diag([width/sx, -height/sy]) @ inverse
    offset = np.array([width/2, height/2]) - pixels @ origin
    affine = (*pixels[0], offset[0], *pixels[1], offset[1])
    projected = surface.transform(size, Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR)
    image.paste(projected, (0, 0), projected)
    d = ImageDraw.Draw(image)
    d.line([tuple(p) for p in np.vstack([top, top[0]])], fill=(167, 139, 103), width=2)
    yaw = np.deg2rad(config['tool_yaw_deg'])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    hx, hy, tool_height = np.array(config['tool_size_m']) * [.5, .5, 1]
    local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    footprint = local @ rotation.T + xy
    base = np.c_[footprint, np.full(4, bottom)]
    cap = base + [0, 0, tool_height]
    if bottom > .001:
        shadow = project(np.c_[footprint, np.zeros(4)])
        d.polygon([tuple(p) for p in shadow], fill=(189, 176, 153))
    # Screen Y points down, so negate the cross product for far-to-near sorting.
    depth = -np.cross(projection[0], projection[1])
    faces = [(cap, (231, 225, 201))]
    for i in range(4):
        j = (i + 1) % 4
        faces.append((np.array([base[i], base[j], cap[j], cap[i]]), (179 + i*7, 171 + i*7, 143 + i*7)))
    for face, color in sorted(faces, key=lambda f: float(f[0].mean(axis=0) @ depth)):
        d.polygon([tuple(p) for p in project(face)], fill=color, outline=(120, 114, 91), width=2)
    # Fine lines on the top suggest a cloth-covered pad without deformable geometry.
    for v in np.linspace(-hy + .002, hy - .002, 17):
        line = np.array([[-hx+.002, v], [hx-.002, v]]) @ rotation.T + xy
        d.line([tuple(p) for p in project(np.c_[line, np.full(2, bottom+tool_height+.0001)])], fill=(213, 208, 184), width=1)
    d.text((32, 565), 'Oblique view', font=font, fill=(44, 61, 78))
    d.text((32, 598), f'{time:4.2f} s    {phase.replace("_", " ")}    Tool yaw: {config["tool_yaw_deg"]:g} degrees', font=font, fill=(73, 87, 102))

    inset_origin = np.array([990, 188])
    inset_size = np.array([420, 280])
    image.paste(surface.resize(tuple(inset_size)).convert('RGB'), tuple(inset_origin))
    d = ImageDraw.Draw(image)
    def top_view(points):
        return (np.asarray(points) * [1, -1] / [sx, sy] + .5) * inset_size + inset_origin
    d.text((990, 136), 'Top view', font=font, fill=(44, 61, 78))
    if bottom > .001:
        d.line([tuple(p) for p in top_view(np.vstack([footprint, footprint[0]]))], fill=(111, 105, 86), width=2)
    else:
        d.polygon([tuple(p) for p in top_view(footprint)], fill=(231, 225, 201), outline=(111, 105, 86), width=2)
    d.text((990, 493), f'Staining removed: {100*(1-remaining):5.1f}%', font=font, fill=(31, 108, 85))
    d.rounded_rectangle((990, 533, 1410, 547), radius=6, fill=(212, 221, 226))
    if remaining < 1:
        d.rounded_rectangle((990, 533, 990 + 420*(1-remaining), 547), radius=6, fill=(56, 157, 126))
    d.text((990, 574), 'Solid pad = surface contact', font=small, fill=(73, 87, 102))
    d.text((990, 601), 'Outline = lifted, no removal', font=small, fill=(73, 87, 102))
    d.rectangle((0, 654, size[0], size[1]), fill=(232, 238, 243))
    d.text((32, 676), 'Visual mask prototype | scripted motion | no physical fluid or SONIC run', font=font, fill=(73, 87, 102))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/examples/virtual_table_wipe.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    shutil.copyfile(__file__, run/'virtual_table_wipe.py')
    stain = SurfaceStain(config)
    texture = wood_texture(stain)
    initial_total = float(stain.initial.sum())
    duration = sum(t for _, t in config['phases'])
    steps_per_frame = config['integration_hz'] // config['fps']
    assert steps_per_frame * config['fps'] == config['integration_hz']
    frames = round(duration * config['fps']) + 1
    history, poses, metrics, tiles = [], [], [], []
    video = run/'virtual_wipe.mp4'
    writer = VideoWriter(video, tuple(config['video_size_px']), config['fps'])
    maximum_increase = 0.0
    hover_change = 0.0
    chosen = {0, round(frames*.3), round(frames*.5), round(frames*.7), frames-1}
    try:
        for frame in range(frames):
            for substep in range(steps_per_frame if frame else 0):
                t = ((frame-1)*steps_per_frame + substep + 1) / config['integration_hz']
                phase, xy, bottom = tool_pose(config, t)
                previous = stain.opacity.copy()
                stain.update(xy, np.deg2rad(config['tool_yaw_deg']), bottom, 1/config['integration_hz'])
                maximum_increase = max(maximum_increase, float(np.max(stain.opacity-previous)))
                if bottom > config['contact_tolerance_m']:
                    hover_change = max(hover_change, float(np.max(np.abs(stain.opacity-previous))))
            time = frame/config['fps']
            phase, xy, bottom = tool_pose(config, time)
            remaining = float(stain.opacity.sum()) / initial_total
            metrics.append(dict(time_s=time, phase=phase, remaining_opacity_fraction=remaining,
                                contact=bool(bottom <= config['contact_tolerance_m'])))
            poses.append([*xy, bottom, np.deg2rad(config['tool_yaw_deg'])])
            history.append(np.uint8(np.round(stain.opacity*255)))
            image = render(config, stain, texture, xy, bottom, phase, time, remaining)
            writer.write(np.asarray(image))
            if frame in chosen: tiles.append(image.resize((1008, 504)))
    finally:
        writer.close()
    outside_change = float(np.max(np.abs(stain.opacity-stain.initial)[~stain.swept]))
    assert maximum_increase == 0 and hover_change == 0 and outside_change == 0
    np.savez_compressed(run/'surface_history.npz', opacity_u8=np.array(history),
                        tool_xy_bottom_z_yaw=np.array(poses), initial_opacity=stain.initial,
                        swept_footprint=stain.swept, table_size_m=config['table_size_m'])
    checks = check_video(video, frames, tuple(config['video_size_px']), config['fps'])
    with av.open(str(video)) as container:
        checks['decoded_frames'] = sum(1 for _ in container.decode(video=0))
    raw = video.read_bytes()
    checks['faststart'] = raw.index(b'moov') < raw.index(b'mdat')
    assert checks['decoded_frames'] == frames and checks['faststart']
    (run/'video_checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    summary = dict(final_removed_opacity_fraction=1-metrics[-1]['remaining_opacity_fraction'],
                   maximum_opacity_increase=maximum_increase, maximum_hover_opacity_change=hover_change,
                   maximum_change_outside_swept_footprint=outside_change, frames=frames,
                   actual_fluid=False, actual_robot=False, task_success=False,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (run/'result.json').write_text(json.dumps(dict(summary=summary, frames=metrics), indent=2)+'\n')
    sheet = Image.new('RGB', (1008, 504*len(tiles)))
    for i, tile in enumerate(tiles): sheet.paste(tile, (0, i*504))
    sheet.save(run/'contact_sheet.png')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
