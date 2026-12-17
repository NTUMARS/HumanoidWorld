"""The b7 dataset videos' real D455 look (real_look.py) applied frame by frame to live renders, for a policy that was
trained on those videos (evaluation/runners/b7_policy_eval.py).

real_look.py works on a whole rendered video; the b7 black v1 expert dataset's ego_view and chest streams are its output
on each run's live robot-camera render (expert_black_v1/render_queue.sh):

    real_look.py live_robot_cameras.mp4 head_r2s.mp4  --lut lut_head_v2.npz  --crop 0   --exposure 1.5 --static-blur 0.6
    real_look.py live_robot_cameras.mp4 chest_r2s.mp4 --lut lut_chest_v2.npz --crop 640 --exposure 0.6 --static-blur 0.3

Per frame i (float RGB): Gaussian static blur; for i > 0 a line motion blur of exposure x the global shift between the
luminance of the unblurred frames i-1 and i (phase correlation, at most max_blur pixels); the per-channel quantile LUT;
clip to uint8. RealLook keeps the previous frame's luminance, so frames must arrive in order, every frame (a skipped
frame makes the next shift span two frames). The arithmetic below is real_look.py's, line for line.

    .venv_sim/bin/python -I evaluation/runners/task_data/clothes_to_hamper/tools/r2s_look/real_look_live.py --check RUN/review_r2s
      # compares this class on live_robot_cameras.mp4 with real_look.py's head_r2s.mp4 / chest_r2s.mp4 beside it
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 640, 480
# render_queue.sh's settings per view (the b7 black v1 dataset; green v2 used the same files)
VIEW_LOOKS = dict(head=dict(lut=HERE/'lut_head_v2.npz', crop=0, exposure=1.5, static_blur=.6),
                  chest=dict(lut=HERE/'lut_chest_v2.npz', crop=640, exposure=.6, static_blur=.3))
MAX_BLUR = 40.


class RealLook:
    """One view's look, frame by frame (in order)."""

    def __init__(self, lut, exposure, static_blur, max_blur=MAX_BLUR, crop=None):
        self.lut = dict(np.load(lut)) if lut is not None else None
        self.exposure, self.static_blur, self.max_blur = float(exposure), float(static_blur), float(max_blur)
        self.win = np.outer(np.hanning(H), np.hanning(W))
        self.previous = None  # luminance of the last unblurred frame

    def _shift(self, g0, g1):
        win = self.win
        fa, fb = np.fft.rfft2((g1-g1.mean())*win), np.fft.rfft2((g0-g0.mean())*win)
        r = np.fft.irfft2(fa*np.conj(fb)/(np.abs(fa*np.conj(fb))+1e-6), s=(H, W))
        k = np.unravel_index(np.argmax(r), r.shape)
        return (k[1] if k[1] < W/2 else k[1]-W), (k[0] if k[0] < H/2 else k[0]-H)

    @staticmethod
    def _line_blur(img, dx, dy, n):
        out = np.zeros_like(img)
        for i in range(n):
            s = (i/(n-1)-.5) if n > 1 else 0.
            ox, oy = int(round(s*dx)), int(round(s*dy))
            out += np.roll(np.roll(img, oy, 0), ox, 1)
        return out/n

    def __call__(self, frame):
        """HxWx3 uint8 RGB (the renderer's output) -> HxWx3 uint8 with the look; returns (image, blur length px)."""
        import cv2
        img = np.asarray(frame).astype(np.float32)
        y = img@np.array([.299, .587, .114], np.float32)
        if self.static_blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.static_blur)
        length = 0.
        if self.previous is not None:
            dx, dy = self._shift(self.previous, y)
            length = min(self.max_blur, self.exposure*np.hypot(dx, dy))
            if length >= 1.:
                img = self._line_blur(img, self.exposure*dx, self.exposure*dy, int(np.ceil(length))+1)
        self.previous = y
        if self.lut is not None:
            lut = self.lut
            img = np.stack([np.interp(img[..., c], lut[f'{n}_sim'], lut[f'{n}_real']) for c, n in enumerate('RGB')], -1)
        return np.clip(img, 0, 255).astype(np.uint8), float(length)


def view_looks():
    """{'head': RealLook, 'chest': RealLook} with the dataset's settings, and a record of them (file sha256)."""
    import hashlib
    looks, record = {}, {}
    for view, s in VIEW_LOOKS.items():
        looks[view] = RealLook(s['lut'], s['exposure'], s['static_blur'])
        record[view] = dict(lut=str(s['lut'].relative_to(HERE.parents[4])), exposure=s['exposure'],
                            static_blur=s['static_blur'], max_blur=MAX_BLUR,
                            lut_sha256=hashlib.sha256(s['lut'].read_bytes()).hexdigest())
    return looks, record


def _decode(path, vf):
    import subprocess
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vf', vf, '-vsync', '0', '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def check(review_dir, frames=120):
    """This class on a review render's live_robot_cameras.mp4 against real_look.py's head_r2s.mp4 / chest_r2s.mp4
    (H.264 crf 20, so not bit-equal): mean and 99th-percentile absolute difference per view."""
    import json
    review_dir = Path(review_dir)
    out = {}
    for view, s in VIEW_LOOKS.items():
        live = _decode(review_dir/'live_robot_cameras.mp4', f'crop={W}:{H}:{s["crop"]}:0')[:frames]
        ref = _decode(review_dir/f'{view}_r2s.mp4', 'null')[:frames]
        look = RealLook(s['lut'], s['exposure'], s['static_blur'])
        diff = np.stack([np.abs(look(f)[0].astype(np.int16)-r.astype(np.int16)) for f, r in zip(live, ref)])
        out[view] = dict(frames=len(diff), mean_abs=round(float(diff.mean()), 3),
                         p99_abs=float(np.percentile(diff, 99)), max_frame_mean=round(float(diff.mean((1, 2, 3)).max()), 3))
    print(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', type=Path, required=True, help='a review_r2s directory (live_robot_cameras.mp4 and the '
                   'real_look.py outputs head_r2s.mp4, chest_r2s.mp4)')
    p.add_argument('--frames', type=int, default=120)
    a = p.parse_args()
    check(a.check, a.frames)
