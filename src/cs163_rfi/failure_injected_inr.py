"""Exact injected power of every labelled pixel in the injected full-96 test split, and AP against the label cut.

A pixel of the injected datasets is labelled RFI when |injected voltage|^2 >= 0.01 x that input's noise power
(dsa110_rfi.injection.inject). Here the injection is re-run from each recording's seed with the supplied
v2 kit's dsa110_rfi package (power and labels are checked byte for byte against the saved recording), with
dsa110_rfi's render() wrapped to record, on the 10 target antennas:
  * INR = |injected voltage|^2 / noise power, the quantity the label thresholds (exact, all events summed),
  * the event that put the most power into the pixel (owner; resolves overlapping events exactly).

Run from the repository root (python -m cs163_rfi.failure_injected_inr <command> --model gcnn_inj96):

  resim                      CPU, ~5 GB, about 5 minutes; needs dsa110_rfi installed (pip install -e $RFI_KIT_DIR)
                             and failure_event_recall infer first. -> results/failure_analysis/injected/inr/
                             injected_full96_test__<model>.npz: for every labelled, not ignored pixel of the 400
                             test frames: frame, channel, time, INR, owner event and the model's score bin; per
                             frame the histogram of the clean pixels.
                             Clean pixels are also split three ways (negcat): injected power below the 1% cut
                             ("subcut"), otherwise within +-2 px of a labelled pixel ("near"), otherwise noise.
  decompose                  Shapley split of the missing AP over the error categories (each given perfect
                             scores in turn); shapley(model) returns the numbers.
  plot                       Pooled pixel AP when only pixels with INR >= cut count as RFI and labelled pixels
                             below the cut are ignored (neither RFI nor clean); clean pixels unchanged.
"""
import argparse
import json
import time

import numpy as np

from . import failure_common as common

TEST = "injected_full96_test"
INR_DIR = common.INJECTED / "inr"
NEAR = 5                                 # clean pixels within +-2 channels / samples of a labelled one
NEG_CATS = ["noise", "near", "subcut"]
CUTS = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0]


class Recorder:
    """Wraps generators.render inside dsa110_rfi.injection: per-event power on the target inputs."""

    def __init__(self, targets):
        self.targets = list(targets)
        self.reset()

    def reset(self):
        self.prev = None
        self.best = None
        self.owner = None
        self.noise = None
        self.k = 0

    def wrap(self, render):
        def wrapped(ev, rfi, noise_power, alive, rng):
            render(ev, rfi, noise_power, alive, rng)
            cur = rfi[:, self.targets]                                      # copy (fancy index)
            if self.prev is None:
                self.prev = np.zeros_like(cur)
                self.best = np.zeros(cur.shape, np.float32)
                self.owner = np.full(cur.shape, -1, np.int8)
                self.noise = noise_power[self.targets].astype(np.float64)   # (10, NC, NP)
            p = np.abs(cur - self.prev) ** 2
            more = p > self.best
            self.best[more], self.owner[more] = p[more], self.k
            self.prev, self.k = cur, self.k + 1
        return wrapped


def resim(model):
    import dsa110_rfi.injection as I
    from dsa110_rfi.generators import LABEL_FRACTION
    from dsa110_rfi.data import simulate_recording
    logits = np.load(common.INJECTED / "logits" / f"{TEST}__{model}.npy", mmap_mode="r")
    orig = I.render
    out = {k: [] for k in ("frame", "channel", "time", "inr", "owner", "bin")}
    from scipy.ndimage import maximum_filter
    neg, negcat, background = [], [], []
    k, t0 = 0, time.time()
    for row in common.rows("test"):
        path = common.full96_dir() / row["path"]
        meta = json.loads((path / "recording.json").read_text())
        g = meta["generator"]
        rec_ = Recorder(row["targets"])
        I.render = rec_.wrap(orig)
        try:
            with common.recorded_background(meta["background"]["id"], meta["background"]["split"]):
                rec = simulate_recording(seed=g["seed"], rfi=g["rfi"], strength=g["strength"], split=g["split"],
                                         antennas="all", bad_antennas=g["bad_antennas"],
                                         positions=g["positions"], source=g["source"])
        finally:
            I.render = orig
        power, rfi_p, ig_p = common.read(row)
        assert rec["metadata"]["background"]["id"] == meta["background"]["id"]
        assert rec_.k == len(meta["events"]), (rec_.k, len(meta["events"]))
        assert np.array_equal(rec["power"], power), f"{row['sample_id']}: power differs"
        rfi_all = np.unpackbits(rfi_p, axis=2, count=common.H).astype(bool)          # (T, 96, NC, NP)
        assert np.array_equal(rec["rfi_mask"], rfi_all), f"{row['sample_id']}: labels differ"
        del rec
        if rec_.prev is None:                                               # clean recording
            inr = np.zeros((common.W, len(row["targets"]), common.H, 2), np.float32)
            owner = np.full(inr.shape, -1, np.int8)
        else:
            tot = rec_.prev.real ** 2 + rec_.prev.imag ** 2                 # (T, 10, NC, NP), as inject()
            inr = (tot / rec_.noise[None]).astype(np.float32)
            relabel = tot >= LABEL_FRACTION * rec_.noise[None]
            assert np.array_equal(relabel, rfi_all[:, row["targets"]]), f"{row['sample_id']}: INR rule differs"
            owner = rec_.owner
        for q in (0, 1):
            for j, a in enumerate(row["targets"]):
                y, valid = rfi_all[:, a, :, q].T, ~common.unpack(ig_p[:, a, :, q]).T      # (384, 4096)
                b = common.score_bins(logits[k])
                lab = y & valid
                c, t = np.nonzero(lab)
                out["frame"].append(np.full(len(c), k, np.int16))
                out["channel"].append(c.astype(np.int16))
                out["time"].append(t.astype(np.int16))
                out["inr"].append(inr[t, j, c, q])
                out["owner"].append(owner[t, j, c, q])
                out["bin"].append(b[lab].astype(np.int16))
                neg.append(np.bincount(b[valid & ~y], minlength=common.NBINS))
                clean = valid & ~y
                sub = clean & (inr[:, j, :, q].T > 0)                       # injected, below the 1% cut
                near = clean & ~sub & maximum_filter(lab, size=NEAR)          # within +-2 px of a label
                negcat.append([np.bincount(b[m], minlength=common.NBINS) for m in (clean & ~sub & ~near, near, sub)])
                background.append(row["background"])
                k += 1
        print(f"recording {row['sample_id']}  {k} frames  {time.time() - t0:.0f}s  "
              f"labelled INR median {np.median(out['inr'][-1]) if len(out['inr'][-1]) else float('nan'):.3g}",
              flush=True)
    INR_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(INR_DIR / f"{TEST}__{model}.npz", **{kk: np.concatenate(v) for kk, v in out.items()},
             neg=np.array(neg, np.int64), negcat=np.array(negcat, np.int32), background=np.array(background))
    print(f"{k} frames, {sum(len(v) for v in out['inr'])} labelled pixels; power, labels and the INR rule match "
          f"the saved recordings", flush=True)


def histograms(d, cut):
    """(frames, 2, NBINS): RFI = labelled with INR >= cut, clean = unlabelled; the rest ignored."""
    n = len(d["neg"])
    keep = d["inr"] >= cut
    pos = np.zeros((n, common.NBINS), np.int64)
    np.add.at(pos, (d["frame"][keep].astype(np.int64), d["bin"][keep].astype(np.int64)), 1)
    return np.stack([pos, d["neg"]], 1)


def plot(model):
    import matplotlib.pyplot as plt
    d = dict(np.load(INR_DIR / f"{TEST}__{model}.npz"))
    rows = []
    for cut in CUTS:
        h = histograms(d, cut)
        boot = common.block_bootstrap(h, d["background"], common.ap_from_hist, n=1000)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append((cut, common.ap_from_hist(h.sum(0)), lo, hi, (d["inr"] >= cut).mean(), h[:, 0].sum(),
                     int((h[:, 0].sum(1) > 0).sum())))
    cut, ap, lo, hi, kept, npos, nfr = map(np.array, zip(*rows))

    INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=130)
    a1.fill_between(cut, lo, hi, color=BLUE, alpha=0.18, lw=0)
    a1.plot(cut, ap, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    a1.set_ylim(0, 1.02)
    a1.set_ylabel("Pooled pixel AP  (95% CI over backgrounds)", color=INK)
    a1.set_title("AP when only pixels at or above the cut count as RFI", loc="left", fontsize=10, color=INK)
    for i in (0, int(np.argmin(np.abs(cut - 0.1))), int(np.argmin(np.abs(cut - 1.0))), len(cut) - 1):
        a1.annotate(f"{ap[i]:.2f}", (cut[i], ap[i]), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=9, color=INK)
    a2.plot(cut, kept, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    a2.set_ylim(0, 1.02)
    a2.set_ylabel("Share of today's RFI pixels still counted", color=INK)
    a2.set_title("How much of the label each cut keeps (the rest is ignored)", loc="left", fontsize=10, color=INK)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlabel("Label cut: injected power / noise power per sample  (today: 0.01)", color=INK)
        ax.axvline(0.01, color=MUTED, ls="--", lw=1)
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.tick_params(colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{model} on the injected full-96 test split (400 frames): exact injected power per pixel",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    path = common.INJECTED / f"ap_vs_label_cut_{model}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"saved {path}")
    print(f"{'cut':>6s}{'AP':>7s}{'95% CI':>16s}{'kept':>7s}{'RFI px':>10s}{'frames':>7s}")
    for r in rows:
        print(f"{r[0]:6.2f}{r[1]:7.3f}   [{r[2]:.3f}, {r[3]:.3f}]{r[4]:7.3f}{r[5]:10d}{r[6]:7d}")
    q = np.percentile(d["inr"], [10, 25, 50, 75, 90])
    print("labelled-pixel INR percentiles 10/25/50/75/90:", np.round(q, 3))


FAINT = 0.2              # labelled pixels below this INR are "faint" misses (plot 2: AP peaks near this cut)
STEPS = [  # (key, label, colour); fixed in this order. Colours: validated default slots, carrier/radar as in event_recall
    ("noise", "False alarms on noise", "#f2a600"),
    ("near", "False alarms within 2 px of RFI", "#ee7fac"),
    ("subcut", "False alarms on RFI below the 1% cut", "#008a17"),
    ("faint", f"Missed faint RFI (power < {FAINT} x noise)", "#6a4ce2"),
    ("carrier", "Missed carriers", "#257de0"),
    ("radar", "Missed radar", "#f47230"),
    ("other", "Missed bursts, impulses, pulses, specks", "#00b894"),
]


def categories(model):
    """Pooled (NBINS,) score histograms of every error category, and the frames' (2, NBINS) totals."""
    d = dict(np.load(INR_DIR / f"{TEST}__{model}.npz"))
    fam = {}
    for row in common.rows("test"):
        evs = json.loads((common.full96_dir() / row["path"] / "recording.json").read_text())["events"]
        fam[int(row["sample_id"])] = [e["family"] for e in evs]
    frame_rec = np.load(common.INJECTED / "events" / f"{TEST}__{model}.npz")["frame_recording"]
    family = np.array([fam[int(frame_rec[f])][o] for f, o in zip(d["frame"], d["owner"])])
    assert (d["owner"] >= 0).all()
    group = np.where(d["inr"] < FAINT, "faint",
                     np.where(family == "carrier", "carrier", np.where(family == "radar", "radar", "other")))
    cat = {k: np.bincount(d["bin"][group == k].astype(np.int64), minlength=common.NBINS)
           for k in ("faint", "carrier", "radar", "other")}
    cat.update({k: d["negcat"][:, i].sum(0).astype(np.int64) for i, k in enumerate(NEG_CATS)})
    total = np.stack([sum(cat[k] for k in ("faint", "carrier", "radar", "other")),
                      sum(cat[k] for k in NEG_CATS)])
    assert np.array_equal(total[1], d["neg"].sum(0)) and total[0].sum() == len(d["bin"])
    return cat, total


def fix(h, key, cat):
    """Give the pixels of one category perfect scores in an extended (2, NBINS + 2) histogram:
    bin 0 = below every score (fixed clean pixels), bin NBINS + 1 = above every score (fixed RFI)."""
    h = h.copy()
    r = 1 if key in NEG_CATS else 0
    h[r, 1:-1] -= cat[key]
    h[r, 0 if r else -1] += cat[key].sum()
    return h


def shapley(model):
    """Shapley split of the missing AP over the error categories of STEPS (see decompose): dict(ap, keys,
    labels, shapley, alone, pixels, false_alarm), shapley adding up to 1 - ap."""
    import itertools
    from math import factorial
    cat, total = categories(model)
    keys = [k for k, _, _ in STEPS]
    n = len(keys)
    base = np.zeros((2, common.NBINS + 2), np.int64)
    base[:, 1:-1] = total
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
    """Shapley split of the missing AP over the error categories, and each category's effect alone.

    In AP every error is a pair (an RFI pixel scored below a clean one), and fixing either side removes it:
    with all clean pixels fixed AP is 1 whatever the RFI scores are. So a fixed order hands the shared
    pairs to whichever side comes first. The Shapley value averages a category's gain over every order
    (2^7 subsets here, on histograms) and the values add up to 1 - AP exactly.
    """
    import itertools
    from math import factorial
    import matplotlib.pyplot as plt
    cat, total = categories(model)
    keys = [k for k, _, _ in STEPS]
    n = len(keys)
    base = np.zeros((2, common.NBINS + 2), np.int64)
    base[:, 1:-1] = total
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
                w = factorial(len(sub)) * factorial(n - len(sub) - 1) / factorial(n)
                shap[i] += w * (v[sub | {i}] - val)
    alone = np.array([v[frozenset([i])] - ap0 for i in range(n)])
    assert abs(shap.sum() - (1 - ap0)) < 1e-9

    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=130, gridspec_kw=dict(width_ratios=[1, 1.15]))
    a1.plot(*common.pr_curve(base), color=INK, lw=2.4, label=f"Model as is (AP {ap0:.3f})", zorder=4)
    for i, (key, label, col) in enumerate(STEPS):
        h = fix(base, key, cat)
        a1.plot(*common.pr_curve(h), color=col, lw=1.6, zorder=3)
    a1.set_xlabel("Recall", color=INK)
    a1.set_ylabel("Precision", color=INK)
    a1.set_xlim(0, 1.01)
    a1.set_ylim(0, 1.02)
    a1.set_title("PR curve with only that kind of error fixed (colours as on the right)", loc="left",
                 fontsize=10, color=INK)
    a1.legend(loc="lower left", frameon=False, fontsize=9)
    y = np.arange(n)[::-1]
    for i, (key, label, col) in enumerate(STEPS):
        a2.barh(y[i], shap[i], height=0.62, color=col, zorder=3)
        a2.text(shap[i] + 0.003, y[i], f"{shap[i]:.3f}   (alone +{alone[i]:.3f})", va="center", fontsize=9,
                color=INK)
    a2.set_yticks(y, [lab for _, lab, _ in STEPS], color=INK, fontsize=9)
    a2.set_xlim(0, max(shap) * 1.55)
    a2.set_xlabel("Share of the missing AP (Shapley; the bars add up to the gap)", color=INK)
    a2.set_title(f"Where the missing {1 - ap0:.3f} goes", loc="left", fontsize=10, color=INK)
    for ax in (a1, a2):
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.tick_params(colors=MUTED)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.suptitle(f"{model} on the injected full-96 test split: the cost of each kind of error "
                 "(its pixels given perfect scores)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    path = common.INJECTED / f"ap_decomposition_{model}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"saved {path}")
    print(f"model as is: AP {ap0:.3f}; missing {1 - ap0:.3f}")
    print(f"{'kind of error':45s}{'pixels':>12s}{'Shapley':>9s}{'alone':>8s}")
    for i, (key, label, _) in enumerate(STEPS):
        print(f"{label:45s}{cat[key].sum():12d}{shap[i]:9.3f}{alone[i]:8.3f}")
    fa, miss = [keys.index(k) for k in NEG_CATS], [i for i in range(n) if keys[i] not in NEG_CATS]
    print(f"all false alarms fixed: AP {v[frozenset(fa)]:.3f};  all misses fixed: AP {v[frozenset(miss)]:.3f}")
    print(f"Shapley total: false alarms {shap[fa].sum():.3f}, misses {shap[miss].sum():.3f}")


def main():
    import matplotlib
    matplotlib.use("Agg")                   # off-screen when run as a script
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["resim", "plot", "decompose"])
    p.add_argument("--model", default="gcnn_inj96")
    a = p.parse_args()
    {"resim": resim, "plot": plot, "decompose": decompose}[a.cmd](a.model)


if __name__ == "__main__":
    main()
