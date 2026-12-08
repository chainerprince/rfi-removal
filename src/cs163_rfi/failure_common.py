"""Shared data access and scoring for the failure analysis (notebooks/week_10/combined_failure_analysis.ipynb).

Models (``MODELS``): ``best_weights``, the AI-label grid winner of ``cs163_rfi.ai_label_training``
(``cnn_b16_d4``; input = this antenna's two feeds and the mean of ALL 96 antennas, bad ones included), and
Global CNNs retrained on injected data (``gcnn_inj96``: mean over the good antennas only). Test sets:

* ``injected_full96_test``: the injected full-96 test split, 20 recordings x 10 target antennas x
  2 polarisations = 400 frames, injected-pixel labels;
* ``v1_human``: the 132 human-labelled v1 frames (every pixel in a human box counts as RFI);
* ``ai_labelled``: 132 frames boxed by the kit's ``scripts/annotate_rfi-v1.py`` (the generator of the
  labels ``best_weights`` was trained on), drawn from raw blocks not used by any earlier frame batch
  (kit ``data/unlabelled-132-v4``: ``make_frames.py --exclude-by block --seed 166`` over v1, v2 and v3).

Folders come from ``.env`` through ``cs163_rfi.paths``:

``RFI_FULL96_INJECTION_DIR``
    ``injected-two-pol-joint-v2-full96`` (dataset.csv, target_context_protocol.json, recordings/).
``RFI_KIT_DIR``
    the supplied cs163-rfi-dsa110 v2 kit: ``data/unlabelled-200-v1`` (the 132 human-labelled frames),
    ``data/unlabelled-132-v4`` (the AI-labelled frames, boxes in ``python-annotated/boxes.json``),
    ``scripts/annotate_rfi-v1.py`` (the heuristic labeller) and ``data/unlabelled-v1`` (the raw blocks). Re-running the injection also needs
    the kit's ``dsa110_rfi`` package installed in the runtime (``pip install -e $RFI_KIT_DIR``).
``RFI_CHECKPOINTS_ROOT``
    ``<RFI_NAME>/failure_analysis/<model>.pt`` (``paths.CHECKPOINT_DIR``): the trained weights.

The architectures are in this repository: ``cs163_rfi/global_cnn.py`` (Global CNN) and
``cs163_rfi.capacity_models`` built by ``cs163_rfi.ai_label_training.build`` (``best_weights``).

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
AI_LABELLED = RESULTS / "ai_labelled"
CHECKPOINTS = paths.CHECKPOINT_DIR / "failure_analysis"
# Second model input: mean power over this antenna and 9 others ("10") or over every good antenna ("all").
GCNN_MEAN = {"gcnn_inj": "10", "gcnn96": "all", "gcnn_inj96": "all", "gcnn_inj96_sim": "all"}
MODELS = ["best_weights", *GCNN_MEAN]
# Boxed test sets of real frames: kit data folder, results folder, who drew the boxes.
BOXED = {"v1_human": dict(dir="unlabelled-200-v1", out=HUMAN, by="Human"),
         "ai_labelled": dict(dir="unlabelled-132-v4", out=AI_LABELLED, by="AI (heuristic)")}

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


# ============================================================================ boxed real frames

def frames(test):
    """Frames of a boxed test set (``BOXED``): id, block, antenna, pol and boxes (x0, y0, x1, y1, type)."""
    return human_frames() if test == "v1_human" else ai_frames()


def frame_power(test, frame):
    """(4096 time, 384 channel) uint8 power of one frame of a boxed test set."""
    return np.load(kit_dir() / "data" / BOXED[test]["dir"] / "power" / f"{frame['id']:04d}.npy")


def ai_frames():
    """The 132 AI-labelled frames, boxed by the kit's annotate_rfi-v1.py (inclusive integer boxes, typed by
    the detector), as (x0, y0, x1, y1, type) with exclusive x1/y1."""
    d = kit_dir() / "data" / BOXED["ai_labelled"]["dir"]
    boxes = json.load(open(d / "python-annotated" / "boxes.json"))
    return [dict(id=f["id"], block=f["block_id"], antenna=f["antenna"], pol=f["pol"],
                 boxes=[(b["box"][0], b["box"][1], b["box"][2] + 1, b["box"][3] + 1, b["type"])
                        for b in boxes[f"{f['id']:04d}.png"]])
            for f in json.load(open(d / "manifest.json"))["frames"]]


def box_mask(frame):
    """(384, 4096) bool: every pixel inside one of the frame's boxes."""
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1, _ in frame["boxes"]:
        m[y0:y1, x0:x1] = True
    return m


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
    """(4096 time, 384 channel) uint8 power of one human-labelled frame."""
    return frame_power("v1_human", frame)


def block_power(block, pol):
    """(4096, 96, 384) uint8 power of every antenna in one raw block and polarisation."""
    raw = np.load(kit_dir() / "data" / "unlabelled-v1" / f"{block}.raw.npy", mmap_mode="r").reshape(2048, 96, H, 2, 2)
    return PLUT[np.ascontiguousarray(raw[..., pol])].transpose(0, 3, 1, 2).reshape(W, 96, H)


def block_power_all(block):
    """(4096, 96, 384, 2) uint8 power of every antenna and both polarisations of one raw block (the layout of
    the injected recordings' power.npy)."""
    return np.stack([block_power(block, q) for q in (0, 1)], axis=-1)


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


class Scorer:
    """Scores frames of one block or recording with a model's own second input.

    ``set_block(power, good)`` once per block: power (4096, 96, 384, 2) uint8, good = the antennas a Global CNN
    may average (None: all; its own factor-2 rule then drops dead and hot ones). ``frame(antenna, pol,
    frame_id)`` -> (384, 4096) float32 logits.

    * Global CNN: this antenna's power and the mean over the good antennas (``GCNN_MEAN``), one feed at a time.
    * ``best_weights``: [this antenna's B, A, mean of ALL 96 antennas B, A], each normalised by its own
      median / IQR (``ai_label_data.normalize_features``), as in ``ai_label_training``; both feeds at once.
      The 96-antenna mean includes bad antennas because the model was trained that way.
    """

    def __init__(self, model, device):
        self.model, self.device = model, device
        if model == "best_weights":
            import torch
            from .ai_label_training import build
            torch.backends.cudnn.allow_tf32 = False           # as in training (ai_label_training.setup)
            torch.backends.cuda.matmul.allow_tf32 = False
            ck = torch.load(CHECKPOINTS / f"{model}.pt", map_location="cpu", weights_only=False)
            self.net = build(ck["config"], device)
            self.net.load_state_dict(ck["model"], strict=True)
            self.net.eval()
        else:
            self.net = load_gcnn(model, device)

    def set_block(self, power, good=None):
        self.power, self.good, self.cache = power, list(range(96)) if good is None else list(good), {}
        if self.model == "best_weights":                    # as cs163_rfi.weak_data.antenna_mean: sum / 96
            self.mean = (power.sum(axis=1, dtype=np.uint32).astype(np.float32) / np.float32(96)).transpose(2, 0, 1)
        else:
            self.mean = {}

    def frame(self, antenna, pol, frame_id=0):
        if self.model == "best_weights":
            if antenna not in self.cache:
                import torch
                from .ai_label_data import normalize_features
                local = self.power[:, antenna].transpose(2, 0, 1).astype(np.float32)        # (2, 4096, 384)
                x, _ = normalize_features(np.concatenate([local, self.mean]))
                with torch.inference_mode():
                    z = self.net(torch.from_numpy(x)[None].to(self.device))[0].float().cpu().numpy()
                self.cache[antenna] = z                                                    # (2, 4096, 384)
            return self.cache[antenna][pol].T
        pq = self.power[..., pol][:, self.good]
        if GCNN_MEAN[self.model] == "all":
            if pol not in self.mean:
                self.mean[pol] = antenna_mean_all(pq)
            mean = self.mean[pol]
        else:
            mean = antenna_mean(pq, self.good.index(antenna), frame_id)
        return gcnn_logits(self.net, self.power[:, antenna, :, pol], mean, self.device)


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
