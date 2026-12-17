"""Stall detection and trim on three factors (image, command, measured motion), for every task and robot.

A frame range is a *stall* when, over the whole range (max - min), all three factors stay inside their limits:
  1. image   - every training camera: the image is aligned to the stall's first frame (identity, phase-correlation
               shift or ECC affine, whichever leaves the smallest residual inside the augmentation range: rotation
               <= 1.5 deg, scale <= 2 %, shift <= 4 px at 112x84; the policy is trained with that augmentation, so such a
               whole-image motion is invisible to it); then every 8x8 block (16x16 at 224, about one ViT patch) of the
               blurred 112x84 luminance stays within `vis` grey levels;
  2. command - what the controller is told: a quantised token (G1 SONIC motion token, steps of 1/16: every dimension
               within `tok_q` steps and at most `tok_n` dimensions changed) and the other command groups of the
               profile (hand command, planner, joint targets ...), each within its limit;
  3. motion  - what the robot actually does, measured: joints, fingers, gravity, wrists, pelvis ..., each group within
               its limit.
Trim: a stall of >= min_len (4) frames keeps its first two frames and its last frame; the rest is removed. Every
frame of a stall is within the limits of every other one, so each new seam joins two frames that differ by less than
the limits on all three factors (no visible jump, no faster action label). Repeated on the kept timeline until no
stall of >= 4 frames is left.
Opening: the episode starts moving at once. Everything before the task starts (the first command
change beyond its limits, or a measured / image change beyond 3x its limit; standing sway is no start) is removed
except the last ready frame, and a stall at the (new) start keeps only its last frame.
Slow deliberate motions (e.g. a slow reach before a grasp) and stepping in place are NOT stalls: the measured motion
or the image changes, so they are kept. The frame at which the task-success flag flips is protected.
"""
from __future__ import annotations

import cv2
import numpy as np

BLUR = 1.5
BLOCK = 8
EDGE = 4
ALIGN = dict(rot_deg=1.5, scale=0.02, shift=4.0)


def prep(img):
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), BLUR)


def block_max(diff):
    d = diff[EDGE:-EDGE, EDGE:-EDGE]
    h, w = d.shape
    return d[:h // BLOCK * BLOCK, :w // BLOCK * BLOCK].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))


def _warp(a, b, w):
    bw = cv2.warpAffine(b, w, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE)
    m = w[:, :2].astype(np.float64)
    sx, sy = np.linalg.norm(m[:, 0]), np.linalg.norm(m[:, 1])
    rot = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    return bw, abs(rot), max(abs(sx - 1), abs(sy - 1)), float(np.hypot(w[0, 2], w[1, 2]))


def align(a, b):
    """Warp of b onto a: (warped b, rotation deg, scale change, shift px). Candidates: identity, the phase-correlation
    translation and the ECC affine; the one with the smallest block residual among those inside the augmentation range
    is used (ECC can diverge on low-texture views)."""
    cands = [np.eye(2, 3, dtype=np.float32)]
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    cands.append(np.float32([[1, 0, dx], [0, 1, dy]]))
    try:
        _, w = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4), None, 1)
        cands.append(w)
    except cv2.error:
        pass
    best = None
    ref = block_max(a)
    for w in cands:
        bw, rot, sc, sh = _warp(a, b, w)
        inside = rot <= ALIGN['rot_deg'] and sc <= ALIGN['scale'] and sh <= ALIGN['shift']
        res = float(np.abs(block_max(bw) - ref).max())
        key = (not inside, res)
        if best is None or key < best[0]:
            best = (key, (bw, rot, sc, sh))
    return best[1]


class Episode:
    """Signals of one episode. `z` comes from features.extract(): 'motion:<group>' and 'command:<group>' arrays (T, d),
    optional 'token' (T, d) and 'img:<view>' (T, 84, 112) uint8 luminance. `thr` holds the limits: one per group name,
    plus vis, rot_deg, scale, shift, tok_q, tok_n, tok_quant."""

    def __init__(self, z, thr):
        self.thr = thr
        groups = [k for k in z if k.startswith('motion:')] + [k for k in z if k.startswith('command:')]
        self.n = len(z[groups[0]])
        cols, owner = [], []
        for k in groups:
            v = np.nan_to_num(np.asarray(z[k], float))
            if v.ndim == 1:
                v = v[:, None]
            cols.append(v / thr[k.split(':', 1)[1]])
            owner += [k] * v.shape[1]
        self.num = np.hstack(cols)
        self.owner = np.array(owner)
        if 'token' in z:
            self.tok = np.round(np.asarray(z['token'], float) / thr['tok_quant']).astype(np.int64)
        else:
            self.tok = np.zeros((self.n, 1), np.int64)
        self.views = {k.split(':', 1)[1]: [prep(x) for x in z[k]] for k in z if k.startswith('img:')}
        self._cache = {}

    def vis_pair(self, a, j, view):
        key = (a, j, view)
        if key not in self._cache:
            bw, rot, sc, sh = align(self.views[view][a], self.views[view][j])
            ok = rot <= self.thr['rot_deg'] and sc <= self.thr['scale'] and sh <= self.thr['shift']
            self._cache[key] = (block_max(bw), ok)
        return self._cache[key]

    def pair(self, a, b):
        """Distances between two frames in units of their limits (visual, command, motion), for seams."""
        d = np.abs(self.num[b] - self.num[a])
        out = {}
        for g in ('command', 'motion'):
            m = np.char.startswith(self.owner, g)
            out[g] = float(d[m].max()) if m.any() else 0.
        td = np.abs(self.tok[b] - self.tok[a])
        out['token_steps'] = int(td.max())
        out['token_dims'] = int((td > 0).sum())
        vis = 0.
        for v in self.views:
            ba, _ = self.vis_pair(a, a, v)
            bb, ok = self.vis_pair(a, b, v)
            vis = max(vis, float(np.abs(bb - ba).max()) / self.thr['vis'], 0. if ok else 9.)
        out['visual'] = vis
        return out

    def extent(self, idx, s):
        """End position (exclusive) of the maximal stall that starts at position s of the timeline idx, and the factor
        that ended it ('end' if the timeline ended)."""
        n = len(idx)
        tq, tn = self.thr['tok_q'], self.thr['tok_n']
        a = idx[s]
        lo = hi = self.num[a]
        tlo = thi = self.tok[a]
        bmin, bmax = {}, {}
        for v in self.views:
            b0, _ = self.vis_pair(a, a, v)
            bmin[v], bmax[v] = b0, b0
        e, breaker = s + 1, 'end'
        while e < n:
            j = idx[e]
            lo2, hi2 = np.minimum(lo, self.num[j]), np.maximum(hi, self.num[j])
            width = hi2 - lo2
            if width.max() > 1:
                breaker = self.owner[int(np.argmax(width))]
                break
            tlo2, thi2 = np.minimum(tlo, self.tok[j]), np.maximum(thi, self.tok[j])
            tw = thi2 - tlo2
            if tw.max() > tq or (tw > 0).sum() > tn:
                breaker = 'command:token'
                break
            broke, new = None, {}
            for v in self.views:
                bl, ok = self.vis_pair(a, j, v)
                if not ok:
                    broke = f'visual:align:{v}'
                    break
                mn, mx = np.minimum(bmin[v], bl), np.maximum(bmax[v], bl)
                if (mx - mn).max() > self.thr['vis']:
                    broke = f'visual:blocks:{v}'
                    break
                new[v] = (mn, mx)
            if broke:
                breaker = broke
                break
            lo, hi, tlo, thi = lo2, hi2, tlo2, thi2
            for v, (mn, mx) in new.items():
                bmin[v], bmax[v] = mn, mx
            e += 1
        return e, breaker

    def holds(self, idx, min_len=4):
        """Greedy left-to-right maximal stalls on the timeline idx; [(start_pos, end_pos, breaker)], end exclusive."""
        n = len(idx)
        out = []
        s = 0
        while s <= n - min_len:
            e, breaker = self.extent(idx, s)
            if e - s >= min_len:
                out.append((s, e, breaker))
                s = e
            else:
                s += 1
        return out


def opening_onset(ep, idx, loose=3.0):
    """Position on the timeline idx of the first frame at which the robot starts the task: the command (token or another
    command group) leaves its limits relative to the first frame, or the measured motion or an image changes by more
    than `loose` times its limit (standing sway before the first command is not a start)."""
    n = len(idx)
    cmd = np.char.startswith(ep.owner, 'command')
    a = idx[0]
    tlo = thi = ep.tok[a]
    lo = hi = ep.num[a]
    tq, tn = ep.thr['tok_q'], ep.thr['tok_n']
    base = {v: ep.vis_pair(a, a, v)[0] for v in ep.views}
    for p in range(1, n):
        j = idx[p]
        tlo, thi = np.minimum(tlo, ep.tok[j]), np.maximum(thi, ep.tok[j])
        tw = thi - tlo
        lo, hi = np.minimum(lo, ep.num[j]), np.maximum(hi, ep.num[j])
        w = hi - lo
        if tw.max() > tq or (tw > 0).sum() > tn or (cmd.any() and w[cmd].max() > 1) or w[~cmd].max() > loose:
            return p
        for v in ep.views:
            bl, _ = ep.vis_pair(a, j, v)
            if np.abs(bl - base[v]).max() > loose * ep.thr['vis']:
                return p
    return n


def success_protect(success):
    """The frame at which the success flag flips (not the one before it: when success comes on the last frame,
    protecting the frame before too would leave a 4-frame stall at the end)."""
    if success is None:
        return set()
    s = np.asarray(success).astype(int)
    return {int(p) + 1 for p in np.flatnonzero(np.diff(s) != 0)}


def trim(ep, protect=(), min_len=4, keep_head=2, max_iter=8, opening=1):
    """Iterated three-factor trim with the opening rule. Returns (kept source indices, cuts)."""
    idx = np.arange(ep.n)
    protect = set(int(p) for p in protect)
    cuts = []
    if opening is not None:
        o = opening_onset(ep, idx)
        if o > opening:
            drop = [p for p in range(0, o - opening) if idx[p] not in protect]
            keep = np.ones(len(idx), bool)
            keep[drop] = False
            cuts.append(dict(iter=-1, hold=[0, int(o)], length=int(o), removed=len(drop), breaker='opening', opening=True))
            idx = idx[keep]
    for it in range(max_iter):
        keep = np.ones(len(idx), bool)
        for s, e, br in ep.holds(idx, min_len):
            drop = [p for p in range(s + keep_head, e - 1) if idx[p] not in protect]
            if opening is not None and s == 0:
                drop = [p for p in range(0, e - 1) if idx[p] not in protect]   # a stall at the (new) start: last frame only
            if drop:
                keep[drop] = False
                cuts.append(dict(iter=it, hold=[int(idx[s]), int(idx[e - 1]) + 1], length=e - s,
                                 removed=len(drop), breaker=br))
        if keep.all():
            break
        idx = idx[keep]
    return idx, cuts


def seams(ep, idx):
    out = []
    for p in np.flatnonzero(np.diff(idx) > 1):
        a, b = int(idx[p]), int(idx[p + 1])
        out.append(dict(a=a, b=b, gap=b - a - 1, **ep.pair(a, b)))
    return out


def close_decoded(kept, holds, protect):
    """Stalls found on the decoded videos of an export (positions on the exported timeline): apply the same rule there
    (keep the first two and the last frame; at the start only the last) and return the new kept source rows."""
    drop = set()
    for s, e in holds:
        if s == 0:
            cand = list(range(0, e - 1))
        else:
            cand = list(range(s + 2, e - 1))
            if e - s - len([p for p in cand if kept[p] not in protect]) > 3:
                cand.append(s + 1)
        drop |= {p for p in cand if kept[p] not in protect}
    return [x for p, x in enumerate(kept) if p not in drop]
