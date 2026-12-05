"""Per-event recall of a Global CNN on the injected full-96 test split (what is missed, and how strong it was).

Run from the repository root:

  python -m cs163_rfi.failure_event_recall infer --model gcnn_inj96
      GPU or CPU (CPU: about 2 minutes). Scores the 400 test frames (10 target antennas x 2 polarisations of
      each test recording) with the model's antenna mean and writes, under results/failure_analysis/injected/,
        logits/injected_full96_test__<model>.npy   (400, 384, 4096) float16 logits
        events/injected_full96_test__<model>.npz   per-frame [RFI, clean] score histograms ("hist"), and per
                                                   (event, frame) score-bin counts with a table of events
  python -m cs163_rfi.failure_event_recall plot --model gcnn_inj96
      Recall at the pooled precision-0.5 threshold against strength.

Events come from each recording's recording.json (family, t0, n_t, c0, n_c, strength). An event's pixels in a
frame = the labelled, not-ignored pixels inside its (time, channel) box. Pixels inside more than one box go to
the event with the smallest box (n_shared counts them; in recording 236 the strong carrier at channels
247-248 sits inside a radar band that spans every time sample). Labelled pixels outside every box are counted
per frame but belong to no event.

strength = the event's RFI-to-noise power ratio averaged over the inputs it reaches (dsa110_rfi
generators.draw_event); the ratio on one input varies around it.
"""
import argparse
import time

import numpy as np

from . import failure_common as common

TEST = "injected_full96_test"
LOGITS = common.INJECTED / "logits"
EVENTS = common.INJECTED / "events"
COLS = ["frame", "recording", "rfi_type", "antenna", "pol", "event", "family", "strength", "t0", "n_t", "c0",
        "n_c", "n_pixels", "n_shared"]


def infer(model, device=None):
    device = common.default_device(device)
    net = common.load_gcnn(model, device)
    rows = common.rows("test")
    n_frames = sum(2 * len(r["targets"]) for r in rows)
    LOGITS.mkdir(parents=True, exist_ok=True)
    EVENTS.mkdir(parents=True, exist_ok=True)
    tmp = LOGITS / f"{TEST}__{model}.npy.part"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n_frames, common.H, common.W))
    table, counts, frames, hist = [], [], [], []
    k, t0 = 0, time.time()
    for row in rows:
        power, rfi, ig = common.read(row)
        good = row["good"]
        events = common.events(row)
        boxes = [(max(e["t0"], 0), min(e["t0"] + e["n_t"], common.W), max(e["c0"], 0),
                  min(e["c0"] + e["n_c"], common.H)) for e in events]
        order = sorted(range(len(events)), key=lambda i: -(boxes[i][1] - boxes[i][0]) * (boxes[i][3] - boxes[i][2]))
        for q in (0, 1):
            pq = power[..., q][:, good]
            mean = common.antenna_mean_all(pq) if common.GCNN_MEAN[model] == "all" else None
            for a in row["targets"]:
                if mean is None:
                    m = common.antenna_mean(pq, good.index(a), int(row["sample_id"]) * 1000 + 2 * a + q)
                else:
                    m = mean
                lg = common.gcnn_logits(net, power[:, a, :, q], m, device).astype(np.float16)    # (384, 4096)
                out[k] = lg
                y, valid = common.unpack(rfi[:, a, :, q]).T, ~common.unpack(ig[:, a, :, q]).T
                b = common.score_bins(lg)
                hist.append(np.stack([np.bincount(b[valid & y], minlength=common.NBINS),
                                      np.bincount(b[valid & ~y], minlength=common.NBINS)]))
                # owner: smallest box wins; nbox: how many boxes cover the pixel
                owner = np.full((common.H, common.W), -1, np.int16)
                nbox = np.zeros((common.H, common.W), np.uint8)
                for i in order:
                    t_lo, t_hi, c_lo, c_hi = boxes[i]
                    owner[c_lo:c_hi, t_lo:t_hi] = i
                    nbox[c_lo:c_hi, t_lo:t_hi] += 1
                lab = valid & y
                frames.append(dict(frame=k, recording=int(row["sample_id"]), antenna=a, pol=q,
                                   background=row["background"], n_labelled=int(lab.sum()),
                                   n_outside=int((lab & (owner < 0)).sum())))
                for i, e in enumerate(events):
                    sel = lab & (owner == i)
                    n = int(sel.sum())
                    table.append(dict(frame=k, recording=int(row["sample_id"]), rfi_type=row["rfi_type"],
                                      antenna=a, pol=q, event=i, family=e["family"], strength=e["strength"],
                                      t0=e["t0"], n_t=e["n_t"], c0=e["c0"], n_c=e["n_c"], n_pixels=n,
                                      n_shared=int((sel & (nbox > 1)).sum())))
                    counts.append(np.bincount(b[sel], minlength=common.NBINS).astype(np.int32))
                k += 1
        print(f"recording {row['sample_id']}  {k} frames  {time.time() - t0:.0f}s", flush=True)
    out.flush()
    del out
    tmp.rename(LOGITS / f"{TEST}__{model}.npy")
    h = np.array(hist, np.int64)
    np.savez(EVENTS / f"{TEST}__{model}.npz", hist=h, counts=np.array(counts),
             **{c: np.array([r[c] for r in table]) for c in COLS},
             **{f"frame_{c}": np.array([f[c] for f in frames]) for c in frames[0]})
    print(f"{k} frames, {len(table)} (event, frame) rows, {sum(r['n_pixels'] > 0 for r in table)} with labelled "
          f"pixels; pooled AP {common.ap_from_hist(h.sum(0)):.4f}", flush=True)


def threshold_bin(model, precision=0.5):
    """Lowest score bin whose pooled precision (pixels scoring >= it) is still >= `precision`, and the
    pooled recall there."""
    return common.threshold_bin(np.load(EVENTS / f"{TEST}__{model}.npz")["hist"].sum(0), precision)


FAMILY_ORDER = ["carrier", "radar", "burst", "pulse", "speck", "switched_carrier", "impulse"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # validated default, fixed order


def plot(model):
    import matplotlib.pyplot as plt
    INK, MUTED = common.INK, common.MUTED
    ev = dict(np.load(EVENTS / f"{TEST}__{model}.npz"))
    thr, _ = threshold_bin(model)
    n = ev["n_pixels"]
    keep = n > 0
    recall = np.where(keep, ev["counts"][:, thr:].sum(1) / np.maximum(n, 1), np.nan)
    fams = [f for f in FAMILY_ORDER if f in set(ev["family"])] + sorted(set(ev["family"]) - set(FAMILY_ORDER))
    color = {f: SERIES[FAMILY_ORDER.index(f)] if f in FAMILY_ORDER else MUTED for f in fams}
    size = lambda px: 10 + 140 * np.sqrt(px / n.max())   # noqa: E731

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=130)
    for f in fams:
        m = keep & (ev["family"] == f)
        ax.scatter(ev["strength"][m], recall[m], s=size(n[m]), color=color[f], alpha=0.75, edgecolors="white",
                   linewidths=1.0, label=f.replace("_", " "), zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Event strength (RFI / noise power per sample, log)", color=INK)
    common.style(ax)
    ax.set_ylabel("Recall of the event's labelled pixels", color=INK)
    ax.set_ylim(-0.04, 1.08)
    leg = fig.legend(title="Family (dot area ∝ labelled pixels)", loc="lower center", ncol=len(fams), frameon=False,
                     fontsize=9, title_fontsize=9, bbox_to_anchor=(0.5, -0.07))
    for hnd in leg.legend_handles:
        hnd.set_sizes([40])
    fig.suptitle("Event recall by injected strength", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(common.INJECTED / f"event_recall_{model}.png", bbox_inches="tight")
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")                   # off-screen when run as a script
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["infer", "plot"])
    p.add_argument("--model", default="gcnn_inj96")
    p.add_argument("--device")
    a = p.parse_args()
    infer(a.model, a.device) if a.cmd == "infer" else plot(a.model)


if __name__ == "__main__":
    main()
