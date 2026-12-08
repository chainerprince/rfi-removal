"""Human-labelled, AI-labelled and injected test sets side by side (notebooks/week_10/combined_failure_analysis.ipynb).

Run from the repository root after the scores exist (slurm/run_failure_analysis.sh runs everything):

  python -m cs163_rfi.failure_compare heuristic   CPU, ~1 minute. Renders the 132 human-labelled frames as the
        kit's make_frames.py renders annotation PNGs and boxes them with the kit's scripts/annotate_rfi-v1.py
        (the generator of the AI labels) -> results/failure_analysis/human/heuristic/boxes.json
  python -m cs163_rfi.failure_compare summary     CPU. Pooled pixel AP with a 95% block-bootstrap CI of each
        model in SUMMARY_MODELS on each test set, and the positive / negative pixels of each test set
        -> results/failure_analysis/summary.json

Figures (in the notebook): ap_bars(model), cost(test, model), pixel_counts(), label_frame(frame_id), and the
table frame_stats(frame_ids).
"""
import argparse
import importlib.util
import json
import sys

import numpy as np

from . import failure_common as common
from . import failure_event_recall as ER
from . import failure_human as HF
from . import failure_injected_inr as IN

INJ = IN.TEST
TESTS = ["v1_human", "ai_labelled", INJ]                     # display order
TEST_LABEL = {"v1_human": "Human-labelled", "ai_labelled": "AI-labelled", INJ: "Injected"}
SUMMARY_MODELS = ["best_weights", "gcnn_inj96"]
SUMMARY = common.RESULTS / "summary.json"
HEURISTIC = common.HUMAN / "heuristic"

# Figure style: validated default palette (categorical slots 1-2), text inks, recessive hairline grid.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = common.INK, common.MUTED, common.GRID
TEST_COLOUR = {"v1_human": "#257de0", "ai_labelled": "#00b894", INJ: "#6a4ce2"}   # palette slots 1, 3, 7


# ============================================================================ heuristic boxes on the human frames

def render_png(power_tf, path):
    """The kit's make_frames.py annotation PNG: 1-99.5 percentile contrast, inferno, rows = channels."""
    import matplotlib.pyplot as plt
    from PIL import Image
    lo, hi = np.percentile(power_tf, [1, 99.5])
    scaled = np.clip((power_tf.T - lo) / max(hi - lo, 1), 0, 1)
    Image.fromarray(plt.get_cmap("inferno")(scaled, bytes=True)[..., :3]).save(path)


def heuristic():
    """Box the human-labelled frames with the kit's annotate_rfi-v1.py, exactly as the AI-labelled frames were."""
    import os
    from PIL import Image
    kit = common.kit_dir()
    # the renderer reproduces make_frames.py's PNGs pixel for pixel (checked on two AI-labelled frames)
    d = kit / "data" / common.BOXED["ai_labelled"]["dir"]
    HEURISTIC.mkdir(parents=True, exist_ok=True)
    for f in json.load(open(d / "manifest.json"))["frames"][:2]:
        check = HEURISTIC / "_check.png"
        render_png(np.load(d / "power" / f"{f['id']:04d}.npy"), check)
        assert np.array_equal(np.asarray(Image.open(check)), np.asarray(Image.open(d / "frames" / f"{f['id']:04d}.png")))
        check.unlink()
    frames_dir = HEURISTIC / "frames"
    frames_dir.mkdir(exist_ok=True)
    for f in common.frames("v1_human"):
        render_png(common.frame_power("v1_human", f), frames_dir / f"{f['id']:04d}.png")
    spec = importlib.util.spec_from_file_location("annotate_rfi_v1", kit / "scripts" / "annotate_rfi-v1.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["annotate_rfi_v1"] = mod                 # pool workers unpickle annotate() by module name
    spec.loader.exec_module(mod)
    mod.INPUT_DIR, mod.OUTPUT_DIR = str(frames_dir), str(HEURISTIC / "annotated")
    mod.JSON_PATH, mod.OVERWRITE = str(HEURISTIC / "boxes.json"), True
    mod.WORKERS = len(os.sched_getaffinity(0))
    mod.main()


def heuristic_boxes():
    """{frame id: [(x0, y0, x1, y1, type)]} script boxes on the human-labelled frames (exclusive x1/y1)."""
    raw = json.load(open(HEURISTIC / "boxes.json"))
    return {int(name[:-4]): [(b["box"][0], b["box"][1], b["box"][2] + 1, b["box"][3] + 1, b["type"]) for b in bs]
            for name, bs in raw.items()}


def box_stats(boxes):
    """Number of boxes, mean box size (pixels) and pixels inside any box (overlaps counted once)."""
    if not boxes:
        return dict(boxes=0, mean_box_pixels=0.0, boxed_pixels=0)
    return dict(boxes=len(boxes), mean_box_pixels=float(np.mean([(x1 - x0) * (y1 - y0) for x0, y0, x1, y1, _ in boxes])),
                boxed_pixels=int(common.box_mask(dict(boxes=boxes)).sum()))


# ============================================================================ summary numbers

def _test_hists(test, model):
    """(frames, 2, NBINS) per-frame [RFI, clean] histograms and the frames' blocks (backgrounds)."""
    if test == INJ:
        ev = np.load(ER.EVENTS / f"{INJ}__{model}.npz")
        return ev["hist"], ev["frame_background"]
    HF.use(test)
    logits, ids = HF.load_preds(model)
    frames = common.frames(test)
    assert list(ids) == [f["id"] for f in frames]
    hist = []
    for k, f in enumerate(frames):
        b, y = common.score_bins(logits[k]), common.box_mask(f)
        hist.append([np.bincount(b[y], minlength=common.NBINS), np.bincount(b[~y], minlength=common.NBINS)])
    return np.array(hist, np.int64), np.array([f["block"] for f in frames])


def summary():
    out = dict(ap={}, pixels={})
    for test in TESTS:
        for model in SUMMARY_MODELS:
            h, blocks = _test_hists(test, model)
            boot = common.block_bootstrap(h, blocks, common.ap_from_hist, n=1000)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            out["ap"][f"{test}/{model}"] = dict(ap=common.ap_from_hist(h.sum(0)), ci=[float(lo), float(hi)])
            print(f"{test:22s} {model:14s} AP {out['ap'][f'{test}/{model}']['ap']:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
        tot = h.sum(0)
        out["pixels"][test] = dict(frames=len(h), blocks=len(set(blocks)), positive=int(tot[0].sum()),
                                   negative=int(tot[1].sum()), frames_with_rfi=int((h[:, 0].sum(1) > 0).sum()))
    SUMMARY.write_text(json.dumps(out, indent=1))
    print(f"-> {SUMMARY}")


def load_summary():
    return json.loads(SUMMARY.read_text())


# ============================================================================ figures

def _style(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="y", colors=INK, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def ap_bars(model, title=None):
    """Pooled pixel AP of one model on the three test sets; the 95% block-bootstrap CI is printed above each bar."""
    import matplotlib.pyplot as plt
    s = load_summary()
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=120)
    x = np.arange(len(TESTS))
    for xi, test in zip(x, TESTS):
        r = s["ap"][f"{test}/{model}"]
        ax.bar(xi, r["ap"], width=0.55, color=TEST_COLOUR[test], zorder=2)
        ax.text(xi, r["ap"] + 0.02, f"{r['ap']:.3f}\n[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]",
                ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x, [f"{TEST_LABEL[t]}\n{s['pixels'][t]['frames']} frames" for t in TESTS], fontsize=9.5, color=INK)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pixel average precision\n(in brackets: 95% CI from resampling whole blocks)", fontsize=8.5, color=MUTED)
    _style(ax, axis="y")
    ax.tick_params(axis="x", colors=INK, labelsize=9.5, length=0)
    ax.tick_params(axis="y", colors=MUTED, labelsize=9, length=0)
    ax.set_title(title or f"{model}: pixel AP on each test set", loc="left", fontsize=11, color=INK, pad=10)
    fig.tight_layout()
    return fig


def _shapley(test, model):
    if test == INJ:
        return IN.shapley(model)
    HF.use(test)
    return HF.shapley(model)


def cost(test, model, xmax=None):
    """Shapley split of the missing AP (1 - AP) over the kinds of error: false alarms vs misses."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    r = _shapley(test, model)
    order = np.r_[np.flatnonzero(r["false_alarm"]), np.flatnonzero(~r["false_alarm"])]
    n = len(order)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * n + 1.3), dpi=120)
    y = np.arange(n)[::-1]
    for yi, i in zip(y, order):
        ax.barh(yi, r["shapley"][i], height=0.5, color=ORANGE if r["false_alarm"][i] else BLUE, zorder=2)
        ax.text(r["shapley"][i] + 0.006, yi, f"{r['shapley'][i]:.3f}", va="center", fontsize=9.5, color=INK)
    labels = [r["labels"][i].replace("False alarms ", "").replace("Missed ", "") for i in order]
    ax.set_yticks(y, labels, fontsize=9.5, color=INK)
    ax.set_xlim(0, xmax or max(0.1, r["shapley"].max() * 1.2))
    ax.set_xlabel("Share of the missing AP (Shapley values; the bars add up to 1 − AP)", fontsize=8.5, color=MUTED)
    ax.legend(handles=[Patch(color=ORANGE, label="False alarms (clean pixels scored high)"),
                       Patch(color=BLUE, label="Misses (RFI pixels scored low)")],
              loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=9, handlelength=1.2)
    _style(ax)
    ax.set_title(f"{TEST_LABEL[test]}: {model} has AP {r['ap']:.3f}; where the missing {1 - r['ap']:.3f} goes",
                 loc="left", fontsize=11, color=INK, pad=26)
    fig.tight_layout()
    return fig


def pixel_counts():
    """Positive (RFI) and negative (clean) labelled pixels of each test set (log scale)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    s = load_summary()["pixels"]
    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=120)
    fmt = lambda v: f"{v / 1e6:.1f} M" if v >= 1e6 else f"{v / 1e3:.0f} k"
    y = np.arange(len(TESTS))[::-1]
    for yi, test in zip(y, TESTS):
        p = s[test]
        for dy, v, c in ((0.15, p["positive"], BLUE), (-0.15, p["negative"], ORANGE)):
            ax.barh(yi + dy, v, height=0.26, color=c, zorder=2, left=1e5)
            ax.text(v * 1.08 + 1e5, yi + dy, fmt(v), va="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1e5, 3e9)
    ax.set_yticks(y, [f"{TEST_LABEL[t]}\n{100 * s[t]['positive'] / (s[t]['positive'] + s[t]['negative']):.2f}% positive"
                      for t in TESTS], fontsize=9.5, color=INK)
    ax.set_xlabel("Labelled pixels (log scale)", fontsize=8.5, color=MUTED)
    ax.legend(handles=[Patch(color=BLUE, label="Positive (RFI)"), Patch(color=ORANGE, label="Negative (clean)")],
              loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=9, handlelength=1.2)
    _style(ax)
    ax.set_title("Positive and negative pixels in each test set", loc="left", fontsize=11, color=INK, pad=26)
    fig.tight_layout()
    return fig


def frame_stats(frame_ids):
    """Table: human boxes vs the script's boxes on the same frames."""
    import pandas as pd
    frames = {f["id"]: f for f in common.frames("v1_human")}
    heur = heuristic_boxes()
    rows = []
    for fid in frame_ids:
        for who, boxes in (("Human", frames[fid]["boxes"]), ("Script (AI)", heur[fid])):
            st = box_stats(boxes)
            rows.append({"frame id": fid, "labelled by": who, "boxes": st["boxes"],
                         "mean box size (pixels)": round(st["mean_box_pixels"]),
                         "pixels inside boxes": st["boxed_pixels"],
                         "% of frame": round(100 * st["boxed_pixels"] / (common.H * common.W), 2)})
    return pd.DataFrame(rows).set_index(["frame id", "labelled by"])


def label_frame(frame_id):
    """One human-labelled frame as the annotators saw it, with the human boxes (top) and the script's boxes
    (bottom) drawn on the same image."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    f = {fr["id"]: fr for fr in common.frames("v1_human")}[frame_id]
    power = common.frame_power("v1_human", f).T.astype(np.float32)             # (384, 4096)
    lo, hi = np.percentile(power, [1, 99.5])
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.4), dpi=110, sharex=True)
    for ax, (who, boxes) in zip(axes, (("Human", f["boxes"]), ("Script (annotate_rfi-v1.py)", heuristic_boxes()[frame_id]))):
        ax.imshow(power, cmap="inferno", vmin=lo, vmax=hi, aspect="auto", interpolation="antialiased")
        for x0, y0, x1, y1, _ in boxes:
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.1))
        st = box_stats(boxes)
        ax.set_title(f"{who}: {st['boxes']} box{'' if st['boxes'] == 1 else 'es'}, mean box {st['mean_box_pixels']:,.0f} px, "
                     f"{st['boxed_pixels']:,} px inside boxes", loc="left", fontsize=10, color=INK)
        ax.set_ylabel("channel", fontsize=9, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[1].set_xlabel("time sample", fontsize=9, color=MUTED)
    fig.suptitle(f"Frame {frame_id}: block {f['block']}, antenna {f['antenna']}, feed {f['pol']}",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["heuristic", "summary"])
    a = p.parse_args()
    {"heuristic": heuristic, "summary": summary}[a.cmd]()


if __name__ == "__main__":
    main()
