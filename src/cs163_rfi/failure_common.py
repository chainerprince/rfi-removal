"""Shared data access and scoring for the Global CNN failure analysis.

The analysis (notebooks/week_10/combined_failure_analysis.ipynb) studies one Global CNN retrained on
injected data with full-array context (``gcnn_inj96``) on two test sets:

* the injected full-96 test split: 20 recordings x 10 target antennas x 2 polarisations = 400 frames,
  injected-pixel labels;
* the human-labelled v1 frames: 132 frames with human boxes (every pixel in a box counts as RFI).

Folders come from ``.env`` through ``cs163_rfi.paths``:

``RFI_FULL96_INJECTION_DIR``
    ``injected-two-pol-joint-v2-full96`` (dataset.csv, target_context_protocol.json, recordings/).
``RFI_KIT_DIR``
    the supplied cs163-rfi-dsa110 v2 kit: ``data/unlabelled-200-v1`` (the 132 human-labelled frames) and
    ``data/unlabelled-v1`` (their raw blocks, for the antenna mean). Re-running the injection also needs
    the kit's ``dsa110_rfi`` package installed in the runtime (``pip install -e $RFI_KIT_DIR``).
``RFI_CHECKPOINTS_ROOT``
    ``<RFI_NAME>/failure_analysis/<model>.pt`` (``paths.CHECKPOINT_DIR``): the trained weights.

The Global CNN architecture is ``cs163_rfi/global_cnn.py`` in this repository.

Generated results go to ``results/failure_analysis/`` (ignored by Git).

Scores are float16 logits. Each frame's pixels are counted into 4096 ordered score bins (the top 12 bits of
the float16 rank) separately for RFI and clean pixels, so pooled AP, PR curves and block bootstraps are sums
of per-frame histograms.
"""
import contextlib
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import global_cnn, paths

H, W = 384, 4096                       # channels, time samples (image rows, columns)
NBINS = 4096
RESULTS = paths.RESULTS_DIR / "failure_analysis"
INJECTED = RESULTS / "injected"
HUMAN = RESULTS / "human"
CHECKPOINTS = paths.CHECKPOINT_DIR / "failure_analysis"
# Second model input: mean power over this antenna and 9 others ("10") or over every good antenna ("all").
GCNN_MEAN = {"gcnn_inj": "10", "gcnn96": "all", "gcnn_inj96": "all", "gcnn_inj96_sim": "all"}

# 4-bit complex byte -> power, as in the kit's scripts/make_frames.py
_c = np.arange(256, dtype=np.uint8)
_RE = ((_c & 15).astype(np.int16) + 8) % 16 - 8
_IM = ((_c >> 4).astype(np.int16) + 8) % 16 - 8
PLUT = (_RE ** 2 + _IM ** 2).astype(np.uint8)


def _folder(value, key):
    if value is None:
        raise RuntimeError(f"Set {key} in {paths.ENV_FILE} (see .env.example).")
    return value


def full96_dir():
    return _folder(paths.FULL96_INJECTION_DIR, "RFI_FULL96_INJECTION_DIR")


def kit_dir():
    return _folder(paths.KIT_DIR, "RFI_KIT_DIR")


# ============================================================================ injected full-96 test split

def rows(split=None):
    """dataset.csv rows of one split, with the good antennas and the 10 target antennas of each recording."""
    root = full96_dir()
    tg = {r["recording"]: [m["new_axis"] for m in r["physical_target_mapping"]]
          for r in json.load(open(root / "target_context_protocol.json"))["records"]}
    out = []
    for r in csv.DictReader((root / "dataset.csv").open()):
        if split and r["split"] != split:
            continue
        rid = r["path"].split("/")[-1]
        bad = {int(a) for a in r["bad_antennas"].split()}
        r["good"] = [a for a in range(96) if a not in bad]
        r["targets"] = tg[rid]
        assert not bad & set(r["targets"]), f"{rid}: a target antenna is bad"
        out.append(r)
    return out


def read(row):
    """power (4096, 96, 384, 2) uint8; rfi and ignore packed along channels (4096, 96, 48, 2)."""
    p = full96_dir() / row["path"]
    return np.load(p / "power.npy"), np.load(p / "rfi_mask.npy"), np.load(p / "ignore_mask.npy")


def events(row):
    return json.loads((full96_dir() / row["path"] / "recording.json").read_text())["events"]


def unpack(m):
    """Unpack the last (channel) axis of one frame's packed mask."""
    return np.unpackbits(m, axis=-1, count=H).astype(bool)


@contextlib.contextmanager
def recorded_background(background_id, recorded_split):
    """Make dsa110_rfi.data.simulate_recording draw the recorded background.

    The dataset used its own background split table, which is not available. simulate_recording draws its
    background as table[split].iloc[rng.integers(len)]; a pool of the recorded background repeated 100 times
    makes that draw return it while using the same random numbers (any pool size below 2**32 does, barring a
    ~1e-8 rejection), so everything after it is reproduced as generated.
    """
    import dsa110_rfi.data as D
    orig = D.list_backgrounds

    def patched(split=None, backgrounds=D.BACKGROUNDS):
        t = orig(backgrounds=backgrounds)
        t = t[t.id == background_id].iloc[[0] * 100].reset_index(drop=True)
        t["split"] = recorded_split
        return t if split is None else t[t.split == split].reset_index(drop=True)
    D.list_backgrounds = patched
    try:
        yield
    finally:
        D.list_backgrounds = orig


# ============================================================================ human-labelled v1 frames

def human_frames():
    """The 132 completed human annotations (2 'uncertain' left out): id, block, antenna, pol and boxes.

    Boxes are (x0, y0, x1, y1, type) with exclusive x1/y1 (x = time, y = channel = image row); the float
    annotations are rounded outwards. Type: taller than wide = vertical, else horizontal.
    """
    d = kit_dir() / "data" / "unlabelled-200-v1"
    manifest = {f["id"]: f for f in json.load(open(d / "manifest.json"))["frames"]}
    frames = []
    for p in sorted((d / "annotations").glob("*.json")):
        a = json.load(open(p))
        if a["decision"] not in ("clean", "rfi"):
            continue
        bx = []
        for x0, y0, x1, y1 in a["boxes"]:
            x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
            x1, y1 = min(W, math.ceil(x1)), min(H, math.ceil(y1))
            if x1 > x0 and y1 > y0:
                bx.append((x0, y0, x1, y1, "vertical" if y1 - y0 >= x1 - x0 else "horizontal"))
        f = manifest[int(p.stem)]
        frames.append(dict(id=f["id"], block=f["block_id"], antenna=f["antenna"], pol=f["pol"], boxes=bx))
    return frames


def human_power(frame):
    """(4096 time, 384 channel) uint8 power of one frame."""
    return np.load(kit_dir() / "data" / "unlabelled-200-v1" / "power" / f"{frame['id']:04d}.npy")


def block_power(block, pol):
    """(4096, 96, 384) uint8 power of every antenna in one raw block and polarisation."""
    raw = np.load(kit_dir() / "data" / "unlabelled-v1" / f"{block}.raw.npy", mmap_mode="r").reshape(2048, 96, H, 2, 2)
    return PLUT[np.ascontiguousarray(raw[..., pol])].transpose(0, 3, 1, 2).reshape(W, 96, H)


# ============================================================================ antenna mean and model

def antenna_mean(power_all, antenna, frame_id, n=10):
    """Mean power over this antenna and 9 others drawn (seeded by frame id) from antennas whose mean power is
    within a factor 2 of the block median."""
    level = power_all.mean(axis=(0, 2))
    med = np.median(level)
    ok = [a for a in range(power_all.shape[1]) if a != antenna and 0.5 * med <= level[a] <= 2 * med]
    others = np.random.default_rng([163, frame_id]).choice(ok, n - 1, replace=False)
    return power_all[:, [antenna, *sorted(others)], :].mean(axis=1, dtype=np.float32)


def antenna_mean_all(power_all):
    """Mean power over every good antenna: mean power within a factor 2 of the block median."""
    level = power_all.mean(axis=(0, 2))
    med = np.median(level)
    ok = np.flatnonzero((level >= 0.5 * med) & (level <= 2 * med))
    return power_all[:, ok].mean(axis=1, dtype=np.float32)


def load_gcnn(model, device):
    """(module, network, normalization) of a retrained Global CNN.

    The architecture is this repository's ``cs163_rfi/global_cnn.py``; the weights and fixed training
    normalization are ``paths.CHECKPOINT_DIR/failure_analysis/<model>.pt``.
    """
    import torch
    mod = global_cnn
    ck = torch.load(CHECKPOINTS / f"{model}.pt", map_location="cpu", weights_only=False)
    net = mod.GlobalCNN()
    net.load_state_dict(ck["state_dict"], strict=True)
    return mod, net.to(device).eval(), ck["normalization"]


def gcnn_logits(gcnn, power, mean, device):
    """(384, 4096) float32 logits of one (4096, 384) frame and its antenna mean."""
    import torch
    mod, net, norm = gcnn
    x = mod.make_global_features(power, mean, norm)                           # (2, 4096, 384)
    with torch.inference_mode():
        return net(torch.from_numpy(x[None]).to(device))[0, 0].float().cpu().numpy().T


def default_device(device=None):
    import os
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    return device


# ============================================================================ scoring

def score_bins(logits16):
    """Float16 logits are ranked exactly by their bit pattern; keep the top 12 bits of that rank."""
    u = np.ascontiguousarray(logits16, dtype=np.float16).view(np.uint16)
    key = np.where(u & 0x8000, ~u & 0xFFFF, u | 0x8000).astype(np.uint16)   # monotone in value
    return (key >> 4).astype(np.int64)


def ap_from_hist(h):
    """Average precision (scikit-learn definition, ties shared) from (2, bins) counts [RFI, clean]."""
    pos, neg = h[0][::-1].astype(float), h[1][::-1].astype(float)     # descending score
    keep = pos + neg > 0
    pos, neg = pos[keep], neg[keep]
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    if tp[-1] == 0:
        return np.nan
    return float((pos * tp / (tp + fp)).sum() / tp[-1])


def pr_curve(h):
    pos, neg = h[0][::-1].astype(float), h[1][::-1].astype(float)
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    keep = (pos + neg) > 0
    return tp[keep] / tp[-1], tp[keep] / (tp[keep] + fp[keep])       # recall, precision


def threshold_bin(h, precision=0.5):
    """(lowest score bin whose pooled precision is still >= `precision`, pooled recall there)."""
    tp, fp = np.cumsum(h[0][::-1]), np.cumsum(h[1][::-1])            # descending score
    with np.errstate(invalid="ignore"):
        i = np.flatnonzero(tp / (tp + fp) >= precision).max()
    return NBINS - 1 - i, tp[i] / tp[-1]


def block_bootstrap(per_frame, blocks, stat, n=1000, seed=0):
    """Resample whole blocks (backgrounds) with replacement. per_frame: (frames, ...) histograms."""
    ub, inv = np.unique(blocks, return_inverse=True)
    per_block = np.zeros((len(ub),) + per_frame.shape[1:], per_frame.dtype)
    np.add.at(per_block, inv, per_frame)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=n)    # (n, blocks) counts
    flat = per_block.reshape(len(ub), -1)
    return np.array([stat((wi @ flat).reshape(per_frame.shape[1:])) for wi in w])


# ============================================================================ figure style

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
