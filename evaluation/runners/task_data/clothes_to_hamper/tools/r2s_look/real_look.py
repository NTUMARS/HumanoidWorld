"""real_look.py IN.mp4 OUT.mp4 [--lut lut.npz] [--exposure F] [--crop X]: the real D455's look on a rendered
head/chest video: per-channel quantile colour map (sim -> real, fitted on matched start frames), motion blur from
the frame-to-frame global shift (phase correlation; a line kernel of F x shift pixels, F = exposure / frame
interval), highlight clipping as the real auto-exposure. Keeps 640x480 30 fps H.264 yuv420p."""
import argparse, subprocess, numpy as np
import cv2
p = argparse.ArgumentParser(); p.add_argument('inp'); p.add_argument('out'); p.add_argument('--lut'); p.add_argument('--exposure', type=float, default=.6)
p.add_argument('--crop', type=int, default=-1, help='x offset of the 640x480 view in a wider video (-1: scale)'); p.add_argument('--max-blur', type=float, default=40.)
p.add_argument('--static-blur', type=float, default=0., help='Gaussian sigma (px) on every frame: the D455 lens/ISP softness the splat render lacks (fitted on whole-episode sharpness, 2026-11-05)')
a = p.parse_args(); w, h = 640, 480
vf = f'crop={w}:{h}:{a.crop}:0' if a.crop >= 0 else f'scale={w}:{h}'
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', a.inp, '-vf', vf, '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)
lut = np.load(a.lut) if a.lut else None
win = np.outer(np.hanning(h), np.hanning(w))
def shift(g0, g1):
    fa, fb = np.fft.rfft2((g1-g1.mean())*win), np.fft.rfft2((g0-g0.mean())*win)
    r = np.fft.irfft2(fa*np.conj(fb)/(np.abs(fa*np.conj(fb))+1e-6), s=(h, w)); k = np.unravel_index(np.argmax(r), r.shape)
    return (k[1] if k[1] < w/2 else k[1]-w), (k[0] if k[0] < h/2 else k[0]-h)
def line_blur(img, dx, dy, n):
    out = np.zeros_like(img)
    for i in range(n):
        s = (i/(n-1)-.5) if n > 1 else 0.
        ox, oy = int(round(s*dx)), int(round(s*dy))
        out += np.roll(np.roll(img, oy, 0), ox, 1)
    return out/n
Y = F@np.array([.299, .587, .114], np.float32)
out = np.empty_like(F, dtype=np.uint8)
for i in range(len(F)):
    img = F[i]
    if a.static_blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), a.static_blur)
    if i > 0:
        dx, dy = shift(Y[i-1], Y[i]); L = min(a.max_blur, a.exposure*np.hypot(dx, dy))
        if L >= 1.: img = line_blur(img, a.exposure*dx, a.exposure*dy, int(np.ceil(L))+1)
    if lut is not None:
        img = np.stack([np.interp(img[..., c], lut[f'{n}_sim'], lut[f'{n}_real']) for c, n in enumerate('RGB')], -1)
    out[i] = np.clip(img, 0, 255).astype(np.uint8)
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
enc.stdin.write(out.tobytes()); enc.stdin.close(); enc.wait(); print('wrote', a.out, len(out), 'frames')
