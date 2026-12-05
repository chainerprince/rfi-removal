"""Frames behind the two biggest AP losses on the injected full-96 test split: false alarms on noise and faint
misses (Figure 4 of notebooks/week_10/combined_failure_analysis.ipynb).

Run from the repository root (python -m cs163_rfi.failure_gallery <command> --model gcnn_inj96):

  build                      CPU, ~5 GB; needs dsa110_rfi installed, failure_event_recall infer and
                             failure_injected_inr resim first. Picks the frames (select()), re-runs the injection of
                             their recordings (failure_injected_inr.Recorder; power checked against the saved
                             recording) and writes results/failure_analysis/injected/gallery/<model>/frame_<k>.npz:
                             power, antenna mean, logits, exact injected power / noise (INR, including signal below
                             the 1% label cut), labels, ignore mask.
  render                     PNGs of the selected frames, for a quick look outside the notebook.
  show(model, k)             One frame, five panels and the error legend (in a notebook).

Error categories at the pooled precision-0.5 threshold (as failure_event_recall), as in
failure_injected_inr.decompose:
caught RFI; missed RFI >= 0.2 x noise; missed faint RFI (< 0.2); false alarms within 2 px of RFI, on injected
power below the 1% cut, and on noise.
"""
import argparse
import json

import numpy as np

from . import failure_common as common
from . import failure_event_recall as ER
from . import failure_injected_inr as IN

GAL = common.INJECTED / "gallery"
POOL = 8                                 # time samples per displayed column (4096 -> 512)
CATS = [  # (code = display priority when pooling, label, colour)
    (0, "clean, scored low", "#f4f4f4"),
    (1, "ignored (known RFI in the background)", "#d6d6d6"),
    (2, "RFI caught", "#8c8c8c"),
    (3, "false alarm within 2 px of RFI", "#ee7fac"),
    (4, "false alarm on injected power below the 1% cut", "#008a17"),
    (5, "missed RFI (>= 0.2 x noise)", "#257de0"),
    (6, "missed faint RFI (< 0.2 x noise)", "#6a4ce2"),
    (7, "false alarm on noise", "#f2a600"),
]


def frame_tables(model):
    ev = np.load(ER.EVENTS / f"{IN.TEST}__{model}.npz")
    d = np.load(IN.INR_DIR / f"{IN.TEST}__{model}.npz")
    thr, _ = ER.threshold_bin(model)
    fa = d["negcat"][:, 0, thr:].sum(1)
    m = (d["inr"] < IN.FAINT) & (d["bin"] < thr)
    faint = np.bincount(d["frame"][m], minlength=len(fa))
    return dict(recording=ev["frame_recording"], antenna=ev["frame_antenna"], pol=ev["frame_pol"],
                noise_fa=fa, faint_missed=faint, thr=thr)


def select(model, per_kind=4):
    """{kind: [frames]}: the worst frame of each of the `per_kind` recordings with the most of that error."""
    t = frame_tables(model)
    out = {}
    for kind in ("noise_fa", "faint_missed"):
        v, rec = t[kind], t["recording"]
        recs = sorted(np.unique(rec), key=lambda r: -v[rec == r].sum())[:per_kind]
        out[kind] = [int(np.flatnonzero(rec == r)[np.argmax(v[rec == r])]) for r in recs]
    return out


def build(model):
    import dsa110_rfi.injection as I
    from dsa110_rfi.data import simulate_recording
    sel = select(model)
    frames = sorted(set(sel["noise_fa"] + sel["faint_missed"]))
    t = frame_tables(model)
    logits = np.load(common.INJECTED / "logits" / f"{IN.TEST}__{model}.npy", mmap_mode="r")
    out = GAL / model
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(sel))
    rows = {int(r["sample_id"]): r for r in common.rows("test")}
    for r in sorted({int(t["recording"][k]) for k in frames}):
        row = rows[r]
        meta = json.loads((common.full96_dir() / row["path"] / "recording.json").read_text())
        g = meta["generator"]
        rec_ = IN.Recorder(row["targets"])
        orig = I.render
        I.render = rec_.wrap(orig)
        try:
            with common.recorded_background(meta["background"]["id"], meta["background"]["split"]):
                rec = simulate_recording(seed=g["seed"], rfi=g["rfi"], strength=g["strength"], split=g["split"],
                                         antennas="all", bad_antennas=g["bad_antennas"],
                                         positions=g["positions"], source=g["source"])
        finally:
            I.render = orig
        power, rfi_p, ig_p = common.read(row)
        assert np.array_equal(rec["power"], power), f"{r}: power differs"
        del rec
        good = row["good"]
        for k in frames:
            if t["recording"][k] != r:
                continue
            a, q = int(t["antenna"][k]), int(t["pol"][k])
            j = row["targets"].index(a)
            if rec_.prev is None:
                inr = np.zeros((common.H, common.W), np.float32)
            else:
                v = rec_.prev[:, j, :, q]
                inr = ((v.real ** 2 + v.imag ** 2) / rec_.noise[j, :, q][None]).T.astype(np.float32)
            y = common.unpack(rfi_p[:, a, :, q]).T              # the INR rule was checked in failure_injected_inr resim
            np.savez_compressed(
                out / f"frame_{k}.npz", power=power[:, a, :, q].T, mean=common.antenna_mean_all(power[..., q][:, good]).T
                .astype(np.float16), logit=np.asarray(logits[k]), inr=inr.astype(np.float16), label=y,
                ignore=common.unpack(ig_p[:, a, :, q]).T, recording=r, antenna=a, pol=q, thr=t["thr"],
                rfi_type=row["rfi_type"], events=json.dumps(meta["events"]))
            print(f"frame {k}: recording {r} antenna {a} pol {q}", flush=True)


def categories(f):
    """(384, 4096) error category codes of one saved frame."""
    from scipy.ndimage import maximum_filter
    b = common.score_bins(f["logit"])
    hi = b >= int(f["thr"])
    y, ign, inr = f["label"], f["ignore"], f["inr"].astype(np.float32)
    lab = y & ~ign
    clean = ~y & ~ign
    sub = clean & (inr > 0)
    near = clean & ~sub & maximum_filter(lab, size=IN.NEAR)
    c = np.zeros(y.shape, np.uint8)
    c[ign] = 1
    c[lab & hi] = 2
    c[near & hi] = 3
    c[sub & hi] = 4
    c[lab & ~hi & (inr >= IN.FAINT)] = 5
    c[lab & ~hi & (inr < IN.FAINT)] = 6
    c[clean & ~sub & ~near & hi] = 7
    return c


def _pool(x, how):
    x = x.reshape(x.shape[0], -1, POOL)
    return x.max(-1) if how == "max" else x.mean(-1, dtype=np.float32)


def show(model, k):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm, LogNorm
    from matplotlib.patches import Patch
    f = dict(np.load(GAL / model / f"frame_{k}.npz"))
    cat = categories(f)
    counts = np.bincount(cat.ravel(), minlength=len(CATS))
    INK, MUTED = "#191919", "#666666"
    power = f["power"].astype(np.float32)
    mean = f["mean"].astype(np.float32)
    rel = lambda x: x / np.maximum(np.median(x, axis=1, keepdims=True), 1e-6)     # per-channel level -> 1
    prob = 1 / (1 + np.exp(-f["logit"].astype(np.float32)))
    inr = f["inr"].astype(np.float32)
    ext = [0, common.W, 0, common.H]

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), dpi=110, constrained_layout=True)
    kw = dict(aspect="auto", origin="lower", extent=ext, interpolation="nearest")
    im = ax[0, 0].imshow(_pool(rel(power), "mean"), cmap="Greys_r", vmin=0.4, vmax=1.8, **kw)
    fig.colorbar(im, ax=ax[0, 0], shrink=0.8, label="power / channel median")
    ax[0, 0].set_title(f"This frame's power (mean of {POOL} samples per column)", loc="left", fontsize=9.5)
    im = ax[0, 1].imshow(_pool(rel(mean), "mean"), cmap="Greys_r", vmin=0.85, vmax=1.25, **kw)
    fig.colorbar(im, ax=ax[0, 1], shrink=0.8, label="power / channel median")
    ax[0, 1].set_title("Antenna mean (the model's second input)", loc="left", fontsize=9.5)
    pooled = _pool(inr, "max")                                   # pool first: a NaN would blank its column
    im = ax[0, 2].imshow(np.where(pooled > 0, pooled, np.nan), cmap="Purples", norm=LogNorm(1e-3, 10), **kw)
    cb = fig.colorbar(im, ax=ax[0, 2], shrink=0.8, label="injected power / noise (max per column)")
    cb.ax.axhline(0.01, color=INK, lw=1.2)
    ax[0, 2].set_title("Injected RFI, exact (label = at or above 0.01, the line)", loc="left", fontsize=9.5)
    im = ax[1, 0].imshow(_pool(prob, "max"), cmap="Blues", vmin=0, vmax=1, **kw)
    fig.colorbar(im, ax=ax[1, 0], shrink=0.8, label="model probability (max per column)")
    ax[1, 0].set_title("Model score", loc="left", fontsize=9.5)
    cmap = ListedColormap([c for _, _, c in CATS])
    ax[1, 1].imshow(_pool(cat, "max"), cmap=cmap, norm=BoundaryNorm(np.arange(len(CATS) + 1) - 0.5, len(CATS)), **kw)
    ax[1, 1].set_title("Errors at the precision-0.5 threshold (worst per column)", loc="left", fontsize=9.5)
    for a_ in ax.flat[:5]:
        a_.set_xlabel("time sample", color=MUTED, fontsize=8.5)
        a_.set_ylabel("channel", color=MUTED, fontsize=8.5)
        a_.tick_params(labelsize=8, colors=MUTED)

    # the sixth slot holds the error legend, with this frame's pixel counts
    handles = [Patch(color=c, label=f"{lab}: {counts[code]:,}") for code, lab, c in CATS if code >= 2]
    ax[1, 2].axis("off")
    ax[1, 2].legend(handles=handles, loc="center left", frameon=False, fontsize=9,
                    title="Error map: pixels in this frame", title_fontsize=9.5, alignment="left")
    evs = json.loads(str(f["events"]))
    desc = "; ".join(f"{e['family']} ch {e['c0']}–{e['c0'] + e['n_c'] - 1} s={e['strength']:.3g}" for e in evs[:8])
    fig.suptitle(f"Frame {k}: recording {int(f['recording'])} ({f['rfi_type']}), antenna {int(f['antenna'])}, "
                 f"pol {int(f['pol'])}\nevents: {desc or 'none'}{' …' if len(evs) > 8 else ''}",
                 x=0.01, ha="left", fontsize=10, color=INK)
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["build", "render"])
    p.add_argument("--model", default="gcnn_inj96")
    a = p.parse_args()
    if a.cmd == "build":
        build(a.model)
    else:                                    # PNGs for a quick look outside the notebook
        sel = json.loads((GAL / a.model / "selection.json").read_text())
        for kind, ks in sel.items():
            for k in ks:
                fig = show(a.model, k)
                fig.savefig(GAL / a.model / f"{kind}_frame_{k}.png", bbox_inches="tight")
                print(GAL / a.model / f"{kind}_frame_{k}.png")


if __name__ == "__main__":
    main()
