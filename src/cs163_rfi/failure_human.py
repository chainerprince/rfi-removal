"""Where a model loses AP on boxed real frames: the human-labelled v1 frames (132 frames, 459 boxes) or the
AI-labelled frames (132 frames boxed by annotate_rfi-v1.py); select the set with use(test) or --test. The
injected-set experiments of failure_injected_inr, adapted to boxes and real data.

There is no injected power here, so RFI strength is MEASURED from the frame:
  * level of a channel = mean power of its pixels outside every box (channels with < 400 such pixels are
    interpolated from their neighbours);
  * excess of a pixel = power / its channel's level - 1 (the same units as injected power / noise);
  * a box's excess = mean excess over the box; a box pixel's estimated excess = the mean over its row inside the
    box (horizontal boxes, lines) or its column (vertical boxes, bursts). Pixels in several boxes belong to the
    smallest box.
Clean pixels are split three ways: within +-2 px of a box ("near"); else in a channel or time sample that
stands out >= 5 robust sigma although nothing there is boxed ("unboxed": a line or burst the annotator did not
box); else "noise".

Run from the repository root (python -m cs163_rfi.failure_human <command> --model gcnn_inj96 [--test ai_labelled]):

  predict    GPU or CPU, ~5 GB. Scores the 132 frames (second input from their raw blocks, common.Scorer)
             -> results/failure_analysis/<human|ai_labelled>/preds/<test>__<model>.npy (132, 384, 4096) float16
  prepare    CPU. -> results/failure_analysis/<human|ai_labelled>/<test>__<model>.npz
  recall     plot: recall of each box against its measured excess
  cut        plot: AP when only box pixels with estimated excess >= cut count (the rest ignored)
  decompose  plot: Shapley split of the missing AP over the error categories (shapley(model): the numbers)
  gallery    CPU, ~3 GB. Saves the frames of select() (with their antenna mean) for show(model, k)
  render     PNGs of the gallery, for a quick look outside the notebook
"""
import argparse
import itertools
from math import factorial

import numpy as np

from . import failure_common as common

TEST = "v1_human"
OUT = common.HUMAN
BOXES_BY = "Human"


def use(test):
    """Analyse another boxed test set of common.BOXED ("v1_human" or "ai_labelled")."""
    global TEST, OUT, BOXES_BY
    TEST, OUT, BOXES_BY = test, common.BOXED[test]["out"], common.BOXED[test]["by"]
NEAR = 5                                 # +-2 px, as in failure_injected_inr
SIGMA = 5.0                              # unboxed channel / time sample: >= this many robust sigma
FAINT = 0.2                              # as failure_injected_inr.FAINT
TYPES = ["horizontal", "vertical"]
NEG_CATS = ["noise", "near", "unboxed"]
CUTS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TYPE_COLOUR = {"horizontal": "#257de0", "vertical": "#00b894"}     # as carriers / bursts in failure_event_recall
STEPS = [  # (key, label, colour)
    ("noise", "False alarms on noise", "#f2a600"),
    ("near", "False alarms within 2 px of a box", "#ee7fac"),
    ("unboxed", "False alarms on unboxed lines / bursts", "#008a17"),
    ("faint", f"Missed box pixels with little excess (< {FAINT})", "#6a4ce2"),
    ("horizontal", f"Missed lines (horizontal boxes, >= {FAINT})", "#257de0"),
    ("vertical", f"Missed bursts (vertical boxes, >= {FAINT})", "#00b894"),
]


def _robust_z(x):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / max(mad, 1e-9)


def frame_quantities(power_tc, boxes):
    """power_tc (4096, 384) -> dict of (384, 4096) maps for one frame."""
    from scipy.ndimage import maximum_filter, median_filter
    p = power_tc.T.astype(np.float32)                                    # (channel, time)
    box = np.zeros(p.shape, bool)
    owner = np.full(p.shape, -1, np.int32)
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
    for i in order:                                                      # smallest box painted last
        x0, y0, x1, y1, _ = boxes[i]
        box[y0:y1, x0:x1] = True
        owner[y0:y1, x0:x1] = i
    n_out = (~box).sum(1)
    level = np.where(n_out >= 400, np.where(~box, p, 0).sum(1) / np.maximum(n_out, 1), np.nan)
    ok = np.isfinite(level) & (level > 0)
    ch = np.arange(common.H)
    level = np.interp(ch, ch[ok], level[ok]) if ok.any() else np.ones(common.H)
    rel = p / np.maximum(level, 1e-6)[:, None]
    est = np.zeros(p.shape, np.float32)
    box_excess, box_pixels = [], []
    for i, (x0, y0, x1, y1, t) in enumerate(boxes):
        sub = rel[y0:y1, x0:x1]
        box_excess.append(float(sub.mean() - 1))
        prof = sub.mean(1, keepdims=True) - 1 if t == "horizontal" else sub.mean(0, keepdims=True) - 1
        mine = owner[y0:y1, x0:x1] == i
        est[y0:y1, x0:x1][mine] = np.broadcast_to(prof, sub.shape)[mine]
        box_pixels.append(int(mine.sum()))
    # unboxed lines: channel level against a 31-channel running median; unboxed bursts: time profile of the
    # clean pixels against a 65-sample running median
    line = _robust_z(level / median_filter(level, 31, mode="nearest") - 1) >= SIGMA
    clean_n = (~box).sum(0)
    tprof = np.where(clean_n > 0, np.where(~box, rel, 0).sum(0) / np.maximum(clean_n, 1), 1.0)
    burst = _robust_z(tprof - median_filter(tprof, 65, mode="nearest")) >= SIGMA
    near = ~box & maximum_filter(box, size=NEAR)
    unboxed = ~box & ~near & (line[:, None] | burst[None, :])
    return dict(box=box, owner=owner, est=est, near=near, unboxed=unboxed, rel=rel, line=line, burst=burst,
                box_excess=box_excess, box_pixels=box_pixels)


def predict(model, device=None):
    """Logits of the 132 frames, one raw-block read per block."""
    import time
    device = common.default_device(device)
    scorer = common.Scorer(model, device)
    frames = common.frames(TEST)
    out = np.zeros((len(frames), common.H, common.W), np.float16)
    block, t0 = None, time.time()
    for k in sorted(range(len(frames)), key=lambda k: frames[k]["block"]):
        f, power = frames[k], common.frame_power(TEST, frames[k])
        if f["block"] != block:
            block = f["block"]
            scorer.set_block(common.block_power_all(block))
        assert np.array_equal(scorer.power[:, f["antenna"], :, f["pol"]], power), "raw block does not match frame"
        out[k] = np.clip(scorer.frame(f["antenna"], f["pol"], f["id"]), -60000, 60000)
    d = OUT / "preds"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{TEST}__{model}.tmp.npy", out)
    (d / f"{TEST}__{model}.tmp.npy").rename(d / f"{TEST}__{model}.npy")
    np.save(d / f"{TEST}__ids.npy", np.array([f["id"] for f in frames]))
    print(f"{len(frames)} frames scored in {time.time() - t0:.0f}s -> {d / f'{TEST}__{model}.npy'}", flush=True)


def load_preds(model):
    d = OUT / "preds"
    return np.load(d / f"{TEST}__{model}.npy", mmap_mode="r"), np.load(d / f"{TEST}__ids.npy")


def prepare(model):
    frames = common.frames(TEST)
    logits, ids = load_preds(model)
    assert list(ids) == [f["id"] for f in frames]
    pos = {k: [] for k in ("frame", "est", "type", "bin", "box")}
    negcat, boxes_tab, box_counts, gid = [], [], [], 0
    for k, f in enumerate(frames):
        q = frame_quantities(common.frame_power(TEST, f), f["boxes"])
        b = common.score_bins(logits[k])
        sel = q["box"]
        own = q["owner"][sel]
        pos["frame"].append(np.full(sel.sum(), k, np.int16))
        pos["est"].append(q["est"][sel])
        btype = np.array([TYPES.index(bx[4]) for bx in f["boxes"]] or [0], np.int8)
        pos["type"].append(btype[own])
        pos["bin"].append(b[sel].astype(np.int16))
        pos["box"].append((own + gid).astype(np.int32))
        clean = ~q["box"]
        noise = clean & ~q["near"] & ~q["unboxed"]
        negcat.append([np.bincount(b[m], minlength=common.NBINS) for m in (noise, q["near"], q["unboxed"])])
        for i, (x0, y0, x1, y1, t) in enumerate(f["boxes"]):
            m = q["owner"] == i
            box_counts.append(np.bincount(b[m], minlength=common.NBINS).astype(np.int32))
            boxes_tab.append((k, f["id"], f["block"], i, t, x0, y0, x1, y1, q["box_excess"][i], q["box_pixels"][i],
                              float((q["est"][m] >= FAINT).mean()) if m.any() else np.nan))
        gid += len(f["boxes"])
        if k % 20 == 0:
            print(f"frame {k}/{len(frames)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["frame", "frame_id", "block", "index", "type", "x0", "y0", "x1", "y1", "excess", "pixels", "fill"]
    np.savez(OUT / f"{TEST}__{model}.npz", **{f"pos_{k}": np.concatenate(v) for k, v in pos.items()},
             negcat=np.array(negcat, np.int64), box_counts=np.array(box_counts),
             **{f"box_{c}": np.array([r[j] for r in boxes_tab]) for j, c in enumerate(cols)},
             frame_block=np.array([f["block"] for f in frames]), frame_id=np.array([f["id"] for f in frames]))
    d = load(model)
    h = totals(d)
    print(f"{len(frames)} frames, {len(boxes_tab)} boxes, {h[0].sum()} box pixels; AP {common.ap_from_hist(h):.4f}")


def load(model):
    return dict(np.load(OUT / f"{TEST}__{model}.npz"))


def totals(d):
    pos = np.bincount(d["pos_bin"].astype(np.int64), minlength=common.NBINS)
    return np.stack([pos, d["negcat"].sum((0, 1))])


def threshold_bin(h, precision=0.5):
    tp, fp = np.cumsum(h[0][::-1]), np.cumsum(h[1][::-1])
    with np.errstate(invalid="ignore"):
        i = np.flatnonzero(tp / (tp + fp) >= precision).max()
    return common.NBINS - 1 - i, tp[i] / tp[-1]


def _style(ax):
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ============================================================================ plot 1

def recall(model):
    import matplotlib.pyplot as plt
    d = load(model)
    thr, pooled_recall = threshold_bin(totals(d))
    n = d["box_pixels"]
    keep = n > 0
    rec = d["box_counts"][:, thr:].sum(1) / np.maximum(n, 1)
    floor = 1e-3
    x1 = np.maximum(d["box_excess"], floor)
    size = lambda px: 10 + 140 * np.sqrt(px / n.max())
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=130)
    axes = [ax]
    for ax, x, lab, fl in ((axes[0], x1, "Box excess: mean power / channel level − 1  (log)", floor),):
        for t in TYPES:
            m = keep & (d["box_type"] == t)
            ax.scatter(x[m], rec[m], s=size(n[m]), color=TYPE_COLOUR[t], alpha=0.75, edgecolors="white",
                       linewidths=1.0, label=f"{t} ({m.sum()})", zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel(lab, color=INK)
        ax.axvline(fl * 1.25, color=MUTED, ls=":", lw=1)
        ax.text(fl * 1.3, 1.03, "≤ this: no excess", color=MUTED, fontsize=8, va="bottom")
        _style(ax)
    axes[0].set_ylabel("Recall of the box's pixels", color=INK)
    axes[0].set_ylim(-0.04, 1.08)
    fig.legend(*axes[0].get_legend_handles_labels(), title="Box type (dot area ∝ box pixels)", loc="lower center",
               ncol=2, frameon=False, fontsize=9, title_fontsize=9, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Box recall by measured excess", fontsize=12, color=INK)
    fig.tight_layout()
    path = OUT / f"box_recall_{model}.png"
    fig.savefig(path, bbox_inches="tight")
    return fig


# ============================================================================ plot 2

def cut(model):
    import matplotlib.pyplot as plt
    d = load(model)
    neg = d["negcat"].sum(1)                                            # (frames, NBINS)
    rows = []
    for c in [None] + CUTS:
        keep = np.ones(len(d["pos_est"]), bool) if c is None else d["pos_est"] >= c
        pos = np.zeros((len(neg), common.NBINS), np.int64)
        np.add.at(pos, (d["pos_frame"][keep].astype(np.int64), d["pos_bin"][keep].astype(np.int64)), 1)
        h = np.stack([pos, neg], 1)
        boot = common.block_bootstrap(h, d["frame_block"], common.ap_from_hist, n=1000)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append((c, common.ap_from_hist(h.sum(0)), lo, hi, keep.mean(), int(keep.sum())))
    c, ap, lo, hi, kept, npx = map(np.array, zip(*rows[1:]))
    BLUE = "#257de0"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=130)
    a1.fill_between(c, lo, hi, color=BLUE, alpha=0.18, lw=0)
    a1.plot(c, ap, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    a1.axhline(rows[0][1], color=MUTED, ls="--", lw=1)
    a1.text(c[0], rows[0][1] + 0.015, f"every box pixel counts (today): {rows[0][1]:.3f}", color=MUTED, fontsize=9)
    for i in range(len(c)):
        a1.annotate(f"{ap[i]:.2f}", (c[i], ap[i]), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=8.5, color=INK)
    a1.set_ylim(0, 1.02)
    a1.set_ylabel("Pooled pixel AP  (95% CI over blocks)", color=INK)
    a1.set_title("AP when only box pixels with estimated excess ≥ cut count as RFI", loc="left", fontsize=10,
                 color=INK)
    a2.plot(c, kept, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    a2.set_ylim(0, 1.02)
    a2.set_ylabel("Share of box pixels still counted", color=INK)
    a2.set_title("How much of the boxes each cut keeps (the rest is ignored)", loc="left", fontsize=10, color=INK)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlabel("Cut on the row / column excess inside the box (power / channel level − 1)", color=INK)
        _style(ax)
    fig.suptitle(f"{model} on {TEST} ({len(d['frame_id'])} frames, {len(d['box_pixels'])} boxes): measured excess",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    path = OUT / f"ap_vs_cut_{model}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"saved {path}")
    print(f"{'cut':>6s}{'AP':>7s}{'95% CI':>16s}{'kept':>7s}{'box px':>10s}")
    for r in rows:
        print(f"{'none' if r[0] is None else f'{r[0]:.2f}':>6s}{r[1]:7.3f}   [{r[2]:.3f}, {r[3]:.3f}]{r[4]:7.3f}"
              f"{r[5]:10d}")
    q = np.percentile(d["pos_est"], [10, 25, 50, 75, 90])
    print("box-pixel estimated excess percentiles 10/25/50/75/90:", np.round(q, 3))
    return fig


# ============================================================================ plot 3

def categories(d):
    est, typ, b = d["pos_est"], d["pos_type"], d["pos_bin"].astype(np.int64)
    cat = {"faint": np.bincount(b[est < FAINT], minlength=common.NBINS)}
    for j, t in enumerate(TYPES):
        cat[t] = np.bincount(b[(est >= FAINT) & (typ == j)], minlength=common.NBINS)
    cat.update({k: d["negcat"][:, i].sum(0) for i, k in enumerate(NEG_CATS)})
    return cat


def fix(h, key, cat):
    """Perfect scores for one category in an extended (2, NBINS + 2) histogram (bin 0 below, last above all)."""
    h = h.copy()
    r = 1 if key in NEG_CATS else 0
    h[r, 1:-1] -= cat[key]
    h[r, 0 if r else -1] += cat[key].sum()
    return h


def shapley(model):
    """Shapley split of the missing AP over the error categories of STEPS: dict(ap, keys, labels, shapley,
    alone, pixels), shapley adding up to 1 - ap. See failure_injected_inr.shapley."""
    d = load(model)
    cat = categories(d)
    keys = [k for k, _, _ in STEPS]
    n = len(keys)
    base = np.zeros((2, common.NBINS + 2), np.int64)
    base[:, 1:-1] = totals(d)
    v = {}
    for r in range(n + 1):
        for sub in itertools.combinations(range(n), r):
            h = base
            for i in sub:
                h = fix(h, keys[i], cat)
            v[frozenset(sub)] = common.ap_from_hist(h)
    ap0 = v[frozenset()]
    shap = np.zeros(n)
    for i in range(n):
        for sub, val in v.items():
            if i not in sub:
                shap[i] += factorial(len(sub)) * factorial(n - len(sub) - 1) / factorial(n) * (v[sub | {i}] - val)
    assert abs(shap.sum() - (1 - ap0)) < 1e-9
    return dict(ap=ap0, keys=keys, labels=[lab for _, lab, _ in STEPS], shapley=shap,
                alone=np.array([v[frozenset([i])] - ap0 for i in range(n)]),
                pixels=np.array([int(cat[k].sum()) for k in keys]), false_alarm=np.isin(keys, NEG_CATS))


def decompose(model):
    import matplotlib.pyplot as plt
    d = load(model)
    cat = categories(d)
    keys = [k for k, _, _ in STEPS]
    n = len(keys)
    base = np.zeros((2, common.NBINS + 2), np.int64)
    base[:, 1:-1] = totals(d)
    v = {}
    for r in range(n + 1):
        for sub in itertools.combinations(range(n), r):
            h = base
            for i in sub:
                h = fix(h, keys[i], cat)
            v[frozenset(sub)] = common.ap_from_hist(h)
    ap0 = v[frozenset()]
    shap = np.zeros(n)
    for i in range(n):
        for sub, val in v.items():
            if i not in sub:
                shap[i] += factorial(len(sub)) * factorial(n - len(sub) - 1) / factorial(n) * (v[sub | {i}] - val)
    alone = np.array([v[frozenset([i])] - ap0 for i in range(n)])
    assert abs(shap.sum() - (1 - ap0)) < 1e-9

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=130, gridspec_kw=dict(width_ratios=[1, 1.15]))
    a1.plot(*common.pr_curve(base), color=INK, lw=2.4, label=f"Model as is (AP {ap0:.3f})", zorder=4)
    for key, label, col in STEPS:
        a1.plot(*common.pr_curve(fix(base, key, cat)), color=col, lw=1.6, zorder=3)
    a1.set_xlabel("Recall", color=INK)
    a1.set_ylabel("Precision", color=INK)
    a1.set_xlim(0, 1.01)
    a1.set_ylim(0, 1.02)
    a1.set_title("PR curve with only that kind of error fixed (colours as on the right)", loc="left", fontsize=10,
                 color=INK)
    a1.legend(loc="lower left", frameon=False, fontsize=9)
    y = np.arange(n)[::-1]
    for i, (key, label, col) in enumerate(STEPS):
        a2.barh(y[i], shap[i], height=0.62, color=col, zorder=3)
        a2.text(shap[i] + 0.004, y[i], f"{shap[i]:.3f}   (alone +{alone[i]:.3f})", va="center", fontsize=9, color=INK)
    a2.set_yticks(y, [lab for _, lab, _ in STEPS], color=INK, fontsize=9)
    a2.set_xlim(0, max(shap) * 1.6)
    a2.set_xlabel("Share of the missing AP (Shapley; the bars add up to the gap)", color=INK)
    a2.set_title(f"Where the missing {1 - ap0:.3f} goes", loc="left", fontsize=10, color=INK)
    for ax in (a1, a2):
        _style(ax)
    fig.suptitle(f"{model} on {TEST}: the cost of each kind of error (its pixels given "
                 "perfect scores)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    path = OUT / f"ap_decomposition_{model}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"saved {path}")
    print(f"model as is: AP {ap0:.3f}; missing {1 - ap0:.3f}")
    print(f"{'kind of error':50s}{'pixels':>12s}{'Shapley':>9s}{'alone':>8s}")
    for i, (key, label, _) in enumerate(STEPS):
        print(f"{label:50s}{cat[key].sum():12d}{shap[i]:9.3f}{alone[i]:8.3f}")
    fa = [keys.index(k) for k in NEG_CATS]
    print(f"Shapley total: false alarms {shap[fa].sum():.3f}, misses {1 - ap0 - shap[fa].sum():.3f}")
    return fig

# ============================================================================ plot 4: frames

GAL_CATS = [  # (code = display priority when pooling, label, colour); as failure_gallery.CATS
    (0, "clean, scored low", "#f4f4f4"),
    (2, "box pixel caught", "#8c8c8c"),
    (3, "false alarm within 2 px of a box", "#ee7fac"),
    (4, "false alarm on an unboxed line / burst", "#008a17"),
    (5, f"missed box pixel (excess >= {FAINT})", "#257de0"),
    (6, f"missed box pixel with little excess (< {FAINT})", "#6a4ce2"),
    (7, "false alarm on noise", "#f2a600"),
]


def select(model, per_kind=4):
    """{kind: [frame indices]}: the frames with the most false alarms on noise / missed faint box pixels."""
    d = load(model)
    thr, _ = threshold_bin(totals(d))
    fa = d["negcat"][:, 0, thr:].sum(1)
    m = (d["pos_est"] < FAINT) & (d["pos_bin"] < thr)
    faint = np.bincount(d["pos_frame"][m], minlength=len(fa))
    return {"noise_fa": [int(k) for k in np.argsort(-fa)[:per_kind]],
            "faint_missed": [int(k) for k in np.argsort(-faint)[:per_kind]]}


def gallery_build(model):
    """Saves what show() needs for the selected frames (the antenna mean needs the raw block)."""
    import json
    sel = select(model)
    frames = common.frames(TEST)
    logits, _ = load_preds(model)
    d = load(model)
    thr, _ = threshold_bin(totals(d))
    gal = OUT / "gallery" / model
    gal.mkdir(parents=True, exist_ok=True)
    (gal / "selection.json").write_text(json.dumps(sel))
    for k in sorted(set(sel["noise_fa"] + sel["faint_missed"])):
        f = frames[k]
        power = common.frame_power(TEST, f)
        blk = common.block_power(f["block"], f["pol"])
        assert np.array_equal(blk[:, f["antenna"]], power)
        if model == "best_weights":                  # its second input: the mean of all 96 antennas
            mean = blk.mean(axis=1, dtype=np.float32)
        else:
            mean = (common.antenna_mean_all(blk) if common.GCNN_MEAN[model] == "all"
                    else common.antenna_mean(blk, f["antenna"], f["id"]))
        np.savez_compressed(gal / f"frame_{k}.npz", power=power.T, mean=mean.T.astype(np.float16),
                            logit=np.asarray(logits[k]), thr=thr, boxes=json.dumps(f["boxes"]), id=f["id"],
                            block=f["block"], antenna=f["antenna"], pol=f["pol"])
        print(f"frame {k} (id {f['id']}, {f['block']}, antenna {f['antenna']}, pol {f['pol']})", flush=True)


def show(model, k):
    import json
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm, LogNorm
    from matplotlib.patches import Patch, Rectangle
    from . import failure_gallery as G
    f = dict(np.load(OUT / "gallery" / model / f"frame_{k}.npz"))
    boxes = [tuple(b) for b in json.loads(str(f["boxes"]))]
    q = frame_quantities(f["power"].T, boxes)
    b = common.score_bins(f["logit"])
    hi = b >= int(f["thr"])
    box, est = q["box"], q["est"]
    cat = np.zeros(box.shape, np.uint8)
    cat[box & hi] = 2
    cat[q["near"] & hi] = 3
    cat[q["unboxed"] & hi] = 4
    cat[box & ~hi & (est >= FAINT)] = 5
    cat[box & ~hi & (est < FAINT)] = 6
    cat[~box & ~q["near"] & ~q["unboxed"] & hi] = 7
    counts = {code: int((cat == code).sum()) for code, _, _ in GAL_CATS}
    rel = lambda x: x / np.maximum(np.median(x, axis=1, keepdims=True), 1e-6)
    prob = 1 / (1 + np.exp(-np.clip(f["logit"].astype(np.float32), -60, 60)))
    kw = dict(aspect="auto", origin="lower", extent=[0, common.W, 0, common.H], interpolation="nearest")

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), dpi=110, constrained_layout=True)
    im = ax[0, 0].imshow(G._pool(rel(f["power"].astype(np.float32)), "mean"), cmap="Greys_r", vmin=0.4, vmax=1.8, **kw)
    fig.colorbar(im, ax=ax[0, 0], shrink=0.8, label="power / channel median")
    ax[0, 0].set_title(f"This frame's power (mean of {G.POOL} samples per column)", loc="left", fontsize=9.5)
    im = ax[0, 1].imshow(G._pool(rel(f["mean"].astype(np.float32)), "mean"), cmap="Greys_r", vmin=0.85, vmax=1.25,
                         **kw)
    fig.colorbar(im, ax=ax[0, 1], shrink=0.8, label="power / channel median")
    ax[0, 1].set_title("Antenna mean (the model's second input)", loc="left", fontsize=9.5)
    pooled = G._pool(np.where(box, np.maximum(est, 0), 0), "max")
    im = ax[0, 2].imshow(np.where(pooled > 0, pooled, np.nan), cmap="Purples", norm=LogNorm(1e-2, 10), **kw)
    cb = fig.colorbar(im, ax=ax[0, 2], shrink=0.8, label="row / column excess in the box (max per column)")
    cb.ax.axhline(FAINT, color=INK, lw=1.2)
    for x0, y0, x1, y1, _ in boxes:
        ax[0, 2].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.7))
    ax[0, 2].set_title(f"{BOXES_BY} boxes and their measured excess (line: {FAINT})", loc="left", fontsize=9.5)
    im = ax[1, 0].imshow(G._pool(prob, "max"), cmap="Blues", vmin=0, vmax=1, **kw)
    fig.colorbar(im, ax=ax[1, 0], shrink=0.8, label="model probability (max per column)")
    ax[1, 0].set_title("Model score", loc="left", fontsize=9.5)
    cmap = ListedColormap([c for _, _, c in GAL_CATS])
    codes = np.searchsorted([c for c, _, _ in GAL_CATS], G._pool(cat, "max"))
    ax[1, 1].imshow(codes, cmap=cmap, norm=BoundaryNorm(np.arange(len(GAL_CATS) + 1) - 0.5, len(GAL_CATS)), **kw)
    ax[1, 1].set_title("Errors at the precision-0.5 threshold (worst per column)", loc="left", fontsize=9.5)
    for a_ in ax.flat[:5]:
        a_.set_xlabel("time sample", color=MUTED, fontsize=8.5)
        a_.set_ylabel("channel", color=MUTED, fontsize=8.5)
        a_.tick_params(labelsize=8, colors=MUTED)
    handles = [Patch(color=c, label=f"{lab}: {counts[code]:,}") for code, lab, c in GAL_CATS if code >= 2]
    ax[1, 2].axis("off")
    ax[1, 2].legend(handles=handles, loc="center left", frameon=False, fontsize=9,
                    title="Error map: pixels in this frame", title_fontsize=9.5, alignment="left")
    nh = sum(t == "horizontal" for *_, t in boxes)
    fig.suptitle(f"Frame {k} (id {int(f['id'])}): block {f['block']}, antenna {int(f['antenna'])}, pol {int(f['pol'])}"
                 f"\n{BOXES_BY.lower()} boxes: {len(boxes)} ({nh} horizontal, {len(boxes) - nh} vertical)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")                   # off-screen when run as a script
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["predict", "prepare", "recall", "cut", "decompose", "gallery", "render"])
    p.add_argument("--model", default="gcnn_inj96")
    p.add_argument("--device")
    p.add_argument("--test", default="v1_human", choices=list(common.BOXED))
    a = p.parse_args()
    use(a.test)
    if a.cmd == "predict":
        return predict(a.model, a.device)
    if a.cmd == "render":                    # PNGs of the gallery for a quick look outside the notebook
        import json
        for kind, ks in json.loads((OUT / "gallery" / a.model / "selection.json").read_text()).items():
            for k in ks:
                show(a.model, k).savefig(OUT / "gallery" / a.model / f"{kind}_frame_{k}.png", bbox_inches="tight")
        return
    {"prepare": prepare, "recall": recall, "cut": cut, "decompose": decompose, "gallery": gallery_build}[a.cmd](a.model)


if __name__ == "__main__":
    main()
