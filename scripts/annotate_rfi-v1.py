#!/usr/bin/env python3
"""Draw red boxes around RFI in spectrogram frames (final version, v1).

Run: python scripts/annotate_rfi-v1.py --input-dir data/unlabelled-200-v3/frames --output-dir data/automated_labels

Frames are PNGs, time across (x) and frequency down (y). Two kinds of RFI are boxed:
  * vertical    - broadband bursts: thin streaks, dash trains, faint full-height lines and
                  compact bright blocks
  * horizontal  - narrowband interference: persistent lines, bands, blocks of lines

Writes each frame with 2px red (255, 0, 0) box outlines to OUTPUT_DIR, and every box as
{"type": "vertical" | "horizontal", "box": [x0, y0, x1, y1]} (inclusive pixel coordinates)
per frame to JSON_PATH. Only numpy and Pillow are required.
"""
import argparse
import glob
import json
import os
import time
from collections import deque
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

# ============================================================================= settings
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INPUT_DIR = os.path.join(DATA, "unlabelled-200-v3", "frames")     # frames from make_frames.py
OUTPUT_DIR = os.path.join(DATA, "unlabelled-200-v3", "python-annotated")  # annotated frames + boxes.json
JSON_PATH = os.path.join(OUTPUT_DIR, "boxes.json")                # box coordinates (None = skip)
OVERWRITE = True                                                 # True: replace files in a non-empty OUTPUT_DIR
WORKERS = os.cpu_count()                                          # parallel processes

# ============================================================================= detector parameters
RED = (255, 0, 0)

# vertical streaks: min height, max width, min height/width, min peak S/N of a candidate
MIN_H, MAX_W, MIN_ASPECT, MIN_PEAK = 20, 64, 1.0, 9.0
PADX, PADY, GAP = 8, 5, 8   # box padding (x, y); vertical gaps <= GAP rows always join
# window (time samples) of the running median that removes slow time trends. Much wider than a
# streak, so a streak covering most of the band is not subtracted away by its own column median.
TREND_WIN = 101
# bridging: pieces of one faint streak stacked in the same columns are joined when the gaps,
# taken together, are >= BRIDGE_SN sigma above the flanking columns AND >= BRIDGE_CONTRAST as
# bright as the pieces (dash trains, with dim gaps between bright dashes, stay separate).
BRIDGE_SN = 4.0
BRIDGE_CONTRAST = 0.4
BRIDGE_FLANK = (10, 30)   # (inner, outer) column offsets of the background on either side
# horizontal lines: box padding
HPAD = 4


# ============================================================================= helpers

def label(mask, conn8=True):
    """Connected components of a boolean mask. Returns a list of (N, 2) arrays of (y, x)."""
    H, W = mask.shape
    lab = np.zeros((H, W), bool)
    nb = ([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] if conn8
          else [(-1, 0), (1, 0), (0, -1), (0, 1)])
    comps = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        q = deque([(y0, x0)]); lab[y0, x0] = True; pts = []
        while q:
            y, x = q.popleft(); pts.append((y, x))
            for dy, dx in nb:
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = True; q.append((yy, xx))
        comps.append(np.array(pts))
    return comps


def box_filter_v(a, k):
    """Running mean along axis 0 (window k), normalised so edges are not amplified."""
    pad = ((k // 2 + 1, k - k // 2 - 1), (0, 0))
    c = np.cumsum(np.pad(a, pad), axis=0)
    n = np.cumsum(np.pad(np.ones_like(a), pad), axis=0)
    cnt = n[k:] - n[:-k]
    return (c[k:] - c[:-k]) / cnt * np.sqrt(cnt / k)


def box_filter_h(a, k):
    return box_filter_v(a.T, k).T


def robust_sn(s):
    med = np.median(s)
    return (s - med) / (np.median(np.abs(s - med)) * 1.4826)


def running_median(x, k):
    """Centred running median of a 1-D array (reflect-padded); k=1 returns x unchanged."""
    if k <= 1:
        return x
    p = np.pad(x, (k // 2, k - k // 2 - 1), mode='reflect')
    return np.median(np.lib.stride_tricks.sliding_window_view(p, k), axis=1)


# ============================================================================= vertical streaks

def vnorm(g):
    """Normalised, detrended image used by the vertical-streak detector."""
    # robust per-row normalisation (removes horizontal bands / bandpass shape)
    med = np.median(g, axis=1, keepdims=True)
    mad = np.median(np.abs(g - med), axis=1, keepdims=True) * 1.4826 + 1e-6
    z = (g - med) / mad
    # remove slow time trends: running median of the per-column medians
    trend = running_median(np.median(z, axis=0), TREND_WIN)
    return np.clip(z - trend[None, :], -5, 10)


def vcandidates(z, vk=15, thr=6.0):
    """Components of a vertical matched-filter score map: [x0, y0, x1, y1, h, w, peak, npix]."""
    v = box_filter_v(z, vk)                                          # vertical matched filter
    v3 = np.maximum(np.maximum(v, np.roll(v, 1, 1)), np.roll(v, -1, 1))
    sn = robust_sn(v3 - box_filter_h(v, 41))                         # minus local background
    out = []
    for p in label(sn > thr):
        y0, x0 = p.min(0); y1, x1 = p.max(0)
        out.append([int(x0), int(y0), int(x1), int(y1), int(y1 - y0 + 1), int(x1 - x0 + 1),
                    float(sn[p[:, 0], p[:, 1]].max()), len(p)])
    return out


def vmerge(c):
    """Merge pieces of the same streak broken by small vertical gaps."""
    c.sort(key=lambda r: r[1])
    merged = True
    while merged:
        merged = False
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                a, b = c[i], c[j]
                if (min(a[2], b[2]) - max(a[0], b[0]) >= -2
                        and max(a[1], b[1]) - min(a[3], b[3]) <= GAP):
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    x1, y1 = max(a[2], b[2]), max(a[3], b[3])
                    c[i] = [x0, y0, x1, y1, y1 - y0 + 1, x1 - x0 + 1, max(a[6], b[6]), a[7] + b[7]]
                    del c[j]; merged = True; break
            if merged:
                break
    return c


def flank_stats(z, x0, x1, y0, y1):
    """(mean excess, n pixels, flank sd) of columns x0..x1, rows y0..y1 (inclusive), vs the
    flanking background columns BRIDGE_FLANK away on either side."""
    W = z.shape[1]
    lo, hi = BRIDGE_FLANK
    line = z[y0:y1 + 1, x0:x1 + 1]
    flank = np.hstack([z[y0:y1 + 1, max(0, x0 - hi):max(0, x0 - lo)],
                       z[y0:y1 + 1, min(W, x1 + lo):min(W, x1 + hi)]])
    if line.size == 0 or flank.size < 2:
        return 0.0, 0, 1.0
    return line.mean() - flank.mean(), line.size, flank.std() + 1e-6


def joint_test(z, gaps, pieces):
    """Do the gap regions, taken together, look like a continuation of the pieces?
    gaps / pieces: lists of (x0, x1, y0, y1). Returns (passes, per-gap brightness ratio)."""
    g = [flank_stats(z, *s) for s in gaps]
    p = [flank_stats(z, *s) for s in pieces]
    n = sum(k for _, k, _ in g)
    ref = sum(e * k for e, k, _ in p) / max(1, sum(k for _, k, _ in p))
    ratios = [e / ref if ref > 0 else 0.0 for e, _, _ in g]
    if n == 0 or ref <= 0:
        return False, ratios
    total = sum(e * k for e, k, _ in g)
    sn = total / np.sqrt(sum(k * sd ** 2 for _, k, sd in g))
    return sn >= BRIDGE_SN and total / n >= BRIDGE_CONTRAST * ref, ratios


def shares_cols(p, q):
    """Boxes [x0, y0, x1, y1] overlap in columns (same tolerance as vmerge)."""
    return min(p[2], q[2]) - max(p[0], q[0]) >= -2


def vchains(b):
    """Group boxes into vertical chains: each linked to the nearest box below sharing its columns."""
    order = sorted(range(len(b)), key=lambda i: b[i][1])
    succ, pred = {}, {}
    for i in order:
        below = [j for j in order if b[j][1] > b[i][3] and shares_cols(b[i], b[j])]
        if not below:
            continue
        j = min(below, key=lambda j: b[j][1])
        k = pred.get(j)
        if k is None or b[i][3] > b[k][3]:   # one predecessor per box: keep the nearer one
            if k is not None:
                del succ[k]
            succ[i], pred[j] = j, i
    chains = []
    for i in order:
        if i in pred:
            continue
        c = [i]
        while c[-1] in succ:
            c.append(succ[c[-1]])
        chains.append([b[k] for k in c])
    return chains


def vsegment(z, chain):
    """One box per chain if its gaps jointly pass joint_test; else split at the dimmest gap, recurse."""
    gaps = []
    for p, q in zip(chain, chain[1:]):
        a, c = sorted((max(p[0], q[0]), min(p[2], q[2])))   # common core columns
        gaps.append((a, c, p[3] + 1, q[1] - 1))
    big = [i for i, g in enumerate(gaps) if g[3] - g[2] + 1 > GAP]   # short gaps always join
    if big:
        ok, ratios = joint_test(z, [gaps[i] for i in big], [(r[0], r[2], r[1], r[3]) for r in chain])
        if not ok:
            k = big[int(np.argmin(ratios))]
            return vsegment(z, chain[:k + 1]) + vsegment(z, chain[k + 1:])
    return [[min(r[0] for r in chain), chain[0][1], max(r[2] for r in chain), chain[-1][3]]]


def vbridge(boxes, z):
    """Join pieces of one streak across gaps it demonstrably continues through; extend to edges."""
    H = z.shape[0]
    out = [box for c in vchains([list(r) for r in boxes]) for box in vsegment(z, c)]
    for r in out:  # continue to the top / bottom edge when nothing else lies in the way
        others = [s for s in out if s is not r and shares_cols(r, s)]
        piece = [(r[0], r[2], r[1], r[3])]
        if r[1] > 0 and not any(s[3] < r[1] for s in others) and (
                r[1] <= GAP or joint_test(z, [(r[0], r[2], 0, r[1] - 1)], piece)[0]):
            r[1] = 0
        if r[3] < H - 1 and not any(s[1] > r[3] for s in others) and (
                H - 1 - r[3] <= GAP or joint_test(z, [(r[0], r[2], r[3] + 1, H - 1)], piece)[0]):
            r[3] = H - 1
    return out


def vertical_streaks(g):
    z = vnorm(g)
    # pass 1: bright streaks (15-px filter)
    strong = vmerge([r for r in vcandidates(z, vk=15) if r[4] >= 10 and r[5] <= MAX_W])
    strong = [r for r in strong if r[4] >= MIN_H and r[5] <= MAX_W
              and r[4] / r[5] >= MIN_ASPECT and r[6] >= MIN_PEAK]
    # pass 2: faint / short streaks (9-px filter, 4-sigma mask, 7.5-sigma peak)
    weak = vmerge([r for r in vcandidates(z, vk=9, thr=4.0) if r[5] <= MAX_W and r[6] >= 7.5])
    weak = [r for r in weak if r[4] / r[5] >= 2.5]

    def covered(r, out):
        return any(min(r[2], s[2]) - max(r[0], s[0]) >= -PADX
                   and min(r[3], s[3]) - max(r[1], s[1]) >= -PADY for s in out)

    out = list(strong)
    for r in weak:  # faint but clearly elongated
        if r[4] >= 12 and r[4] / r[5] >= MIN_ASPECT and not covered(r, out):
            out.append(r)
    if len(out) >= 3:  # short ones in the same frequency band as an existing burst train
        lo = np.percentile([r[1] for r in out], 10) - 10
        hi = np.percentile([r[3] for r in out], 90) + 10
        for r in weak:
            if r[4] >= 7 and lo <= (r[1] + r[3]) / 2 <= hi and not covered(r, out):
                out.append(r)
    return vbridge([r[:4] for r in out], z)


# ============================================================================= horizontal lines

def hscore(g, hk):
    # per-column (time sample) robust normalisation: removes broadband / time variation
    med = np.median(g, axis=0, keepdims=True)
    mad = np.median(np.abs(g - med), axis=0, keepdims=True) * 1.4826 + 1e-6
    s = box_filter_h(np.clip((g - med) / mad, -5, 10), hk)           # horizontal matched filter
    # remove smooth bandpass shape: running median over rows (31-row window)
    H = s.shape[0]
    pad = np.pad(s[:, ::16], ((15, 15), (0, 0)), mode='reflect')
    base = np.stack([np.median(pad[i:i + 31], axis=0) for i in range(H)])
    return robust_sn(s - np.repeat(base, 16, axis=1)[:, :s.shape[1]])


def hlines(g, thr=6.0, lo=5.0, min_w=150, min_aspect=6, hk=32):
    sn = hscore(g, hk)
    W = sn.shape[1]
    seeds = sn > thr
    out = []
    for p in label(sn > lo, conn8=(hk >= 64)):  # hysteresis: seeds grown into > lo
        if not seeds[p[:, 0], p[:, 1]].any():
            continue
        y0, x0 = p.min(0); y1, x1 = p.max(0)
        if x0 > 0:
            x0 += hk // 4  # trim filter smear, except at the frame edges
        if x1 < W - 1:
            x1 -= hk // 4
        w, h = x1 - x0 + 1, y1 - y0 + 1
        if w >= min_w and w / h >= min_aspect:
            out.append([int(x0), int(y0), int(x1), int(y1)])
    # merge lines stacked over the same time span, or collinear with a small gap
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                ov = min(a[2], b[2]) - max(a[0], b[0])
                vgap = max(a[1], b[1]) - min(a[3], b[3])
                stacked = ov > 0.6 * max(a[2] - a[0], b[2] - b[0]) and vgap <= 6
                collinear = vgap <= 0 and -ov <= 100
                if stacked or collinear:
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del out[j]; merged = True; break
            if merged:
                break
    return out


def horizontal_lines(g):
    W = g.shape[1]
    precise = hlines(g)                     # tight segmentation (blocky RFI)
    sensitive = hlines(g, lo=3.5, hk=64)    # faint / long lines

    def overlaps(a, b):
        return min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) >= -2

    # persistent lines spanning most of the frame replace the pieces they contain
    for s in sensitive:
        if s[2] - s[0] >= 0.8 * W:
            precise = [p for p in precise
                       if not (overlaps(s, p) and p[1] >= s[1] - 3 and p[3] <= s[3] + 3)]
    return precise + [s for s in sensitive if not any(overlaps(s, p) for p in precise)]


# ============================================================================= driver

def annotate(job):
    src, dst = job
    im = Image.open(src).convert('RGB')
    W, H = im.size
    g = np.asarray(im, dtype=float).mean(2)
    boxes = []
    for x0, y0, x1, y1 in vertical_streaks(g):
        boxes.append({'type': 'vertical', 'box': [max(0, x0 - PADX), max(0, y0 - PADY),
                                                  min(W - 1, x1 + PADX), min(H - 1, y1 + PADY)]})
    for x0, y0, x1, y1 in horizontal_lines(g):
        boxes.append({'type': 'horizontal', 'box': [max(0, x0 - HPAD), max(0, y0 - HPAD),
                                                    min(W - 1, x1 + HPAD), min(H - 1, y1 + HPAD)]})
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle(b['box'], outline=RED, width=2)
    im.save(dst)
    return os.path.basename(src), boxes


def main():
    global INPUT_DIR, OUTPUT_DIR, JSON_PATH, OVERWRITE, WORKERS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', default=INPUT_DIR)
    parser.add_argument('--output-dir', default=os.path.join(DATA, 'automated_labels'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    INPUT_DIR, OUTPUT_DIR = os.path.abspath(args.input_dir), os.path.abspath(args.output_dir)
    if INPUT_DIR == OUTPUT_DIR:
        parser.error('Input and output directories must differ')
    JSON_PATH = os.path.join(OUTPUT_DIR, 'boxes.json')
    WORKERS, OVERWRITE = args.workers, args.overwrite
    files = sorted(glob.glob(os.path.join(INPUT_DIR, '*.png')))
    if not files:
        raise SystemExit(f'no .png files in {INPUT_DIR}')
    if os.path.isdir(OUTPUT_DIR) and os.listdir(OUTPUT_DIR) and not OVERWRITE:
        raise SystemExit(f'{OUTPUT_DIR} is not empty; set OVERWRITE = True to replace its files')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    jobs = [(f, os.path.join(OUTPUT_DIR, os.path.basename(f))) for f in files]

    results = {}
    n, t0 = len(jobs), time.time()
    with Pool(WORKERS) as pool:
        for i, (name, boxes) in enumerate(pool.imap(annotate, jobs, chunksize=4), 1):
            nv = sum(b['type'] == 'vertical' for b in boxes)
            el = time.time() - t0
            print(f'[{i:>{len(str(n))}}/{n} {100 * i / n:5.1f}% | {el:5.0f}s, ETA {el / i * (n - i):4.0f}s] '
                  f'{name}: {nv} vertical, {len(boxes) - nv} horizontal', flush=True)
            results[name] = boxes
    if JSON_PATH:
        with open(JSON_PATH, 'w') as fh:
            json.dump(results, fh, indent=1)
    print(f'{len(results)} frames -> {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
