#!/usr/bin/env python3
r"""Train on injected data, then test all eight models on human labels.

Requires CUDA-enabled PyTorch, numpy, pandas, scikit-learn and matplotlib.

Train all eight configurations, then test their best-validation checkpoints:
    python run_rfi_levels_experiment.py run --train-data /path/to/injected-dataset \
        --test-data human_labelled.csv --output ./levels_runs/b8_diff_levels

Results: training/ and summary.csv; human results: human_test/human_summary.csv.

Training accepts a native v2 dataset directory or a CSV; use --val-data for a
separate validation source. CSV columns: sample_id, background_id, family,
power_path, mask_path, ignore_path. Paths are relative to the CSV; arrays are
aligned [T,F] linear power and binary masks (ignore=1 excludes a pixel).
A combined training CSV needs a split column; clean training rows need family=clean.
Use original source-background IDs consistently across datasets for leakage checks.

Defaults: width 8, levels 2/3/4/5, skips off/on, axial context enabled,
antenna averaging disabled. Run --help or a subcommand's --help for options.
"""
import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "rfi-levels-mpl"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score

class ConvBlock(nn.Module):
    """Two padded 3x3 convolutions, matching the earlier CNN/U-Net blocks."""
    def __init__(self, cin, cout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.layers(x)


class AxialContext(nn.Module):
    """Broadcast time/frequency averages, then fuse them with local features."""
    def __init__(self, channels):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(3 * channels, channels, 1), nn.ReLU(inplace=True))

    def forward(self, z):
        time_avg = z.mean(dim=2, keepdim=True).expand_as(z)
        freq_avg = z.mean(dim=3, keepdim=True).expand_as(z)
        return z + self.mix(torch.cat([z, time_avg, freq_avg], dim=1))

class LogitAxialMix(nn.Module):
    """Learn a convex mixture of local logits and their two axial averages."""
    def __init__(self):
        super().__init__()
        self.weight_logits = nn.Parameter(torch.zeros(3))

    def forward(self, logits):
        time_avg = logits.mean(dim=2, keepdim=True).expand_as(logits)
        freq_avg = logits.mean(dim=3, keepdim=True).expand_as(logits)
        w = torch.softmax(self.weight_logits, dim=0)
        return w[0] * logits + w[1] * time_avg + w[2] * freq_avg


class EncoderDecoderLevelsCNN(nn.Module):
    """Global CNN context at every depth, with optional U-Net channel skips."""
    def __init__(self, levels=2, base_channels=8, use_skips=False, input_channels=1):
        super().__init__()
        if type(levels) is not int or levels not in (2, 3, 4, 5):
            raise ValueError("levels must be 2, 3, 4 or 5")
        if type(base_channels) is not int or base_channels < 1:
            raise ValueError("base_channels must be a positive integer")
        if type(use_skips) is not bool:
            raise ValueError("use_skips must be a boolean")
        if input_channels not in (1, 2):
            raise ValueError("input_channels must be 1 or 2")
        self.input_channels = input_channels
        self.levels, self.base_channels, self.use_skips = levels, base_channels, use_skips
        widths = [base_channels * 2**i for i in range(levels)]
        self.encoders = nn.ModuleList([
            ConvBlock(input_channels if i == 0 else widths[i-1], c) for i, c in enumerate(widths)])
        self.contexts = nn.ModuleList([AxialContext(c) for c in widths])
        self.bottleneck_context = AxialContext(widths[-1]*2)
        self.logit_mix = LogitAxialMix()
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(widths[-1], widths[-1]*2)
        self.upsamplers = nn.ModuleList([
            nn.ConvTranspose2d(c*2, c, 2, stride=2) for c in reversed(widths)])
        self.decoders = nn.ModuleList([
            ConvBlock(c*2 if use_skips else c, c) for c in reversed(widths)])
        self.output = nn.Conv2d(base_channels, 1, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.input_channels:
            raise ValueError(f"Expected [N, {self.input_channels}, time, frequency] input")
        multiple = 2**self.levels
        if any(n < multiple or n % multiple for n in x.shape[-2:]):
            raise ValueError(f"Time and frequency must be positive multiples of {multiple}")
        skips = []
        for block, context in zip(self.encoders, self.contexts):
            x = context(block(x))
            if self.use_skips:
                skips.append(x)
            x = self.pool(x)
        x = self.bottleneck_context(self.bottleneck(x))
        for i, (up, block) in enumerate(zip(self.upsamplers, self.decoders)):
            x = up(x)
            if self.use_skips:
                x = torch.cat((x, skips[-1-i]), dim=1)
            x = block(x)
        return self.logit_mix(self.output(x))

    def load_global_two_level(self, state_dict):
        """Map the contextual reference CNN/U-Net weights with strict shape checks."""
        if self.levels != 2:
            raise ValueError("Reference checkpoint mapping requires two levels")
        mapping = {"enc1": "encoders.0", "enc2": "encoders.1",
                   "up2": "upsamplers.0", "up1": "upsamplers.1",
                   "dec2": "decoders.0", "dec1": "decoders.1",
                   "ctx1": "contexts.0", "ctx2": "contexts.1",
                   "ctx3": "bottleneck_context"}
        converted = {}
        for key, value in state_dict.items():
            name, dot, rest = key.partition(".")
            converted[mapping.get(name, name) + dot + rest] = value
        return self.load_state_dict(converted, strict=True)


def model_arms(base_channels=8, antenna_mean=False):
    return [dict(name=f"levels{levels}_b{base_channels}_global_{'skip' if skips else 'noskip'}",
                 kind="encoder_decoder_levels", levels=levels, base_channels=base_channels,
                 use_skips=skips, convs_per_block=2, input_channels=2 if antenna_mean else 1,
                 global_context="axial_features_and_logits", antenna_mean=antenna_mean)
            for levels in (2, 3, 4, 5) for skips in (False, True)]


def build_model(arm):
    if arm.get("kind") != "encoder_decoder_levels" or arm.get("convs_per_block", 2) != 2:
        raise ValueError("Expected encoder_decoder_levels with two convolutions per block")
    return EncoderDecoderLevelsCNN(arm["levels"], arm["base_channels"], arm["use_skips"], arm["input_channels"])


def describe_grid(base_channels=8, shape=(4096, 384), antenna_mean=False):
    """Trace full-size tensors on the meta device, without allocating image memory."""
    reports = []
    for arm in model_arms(base_channels, antenna_mean):
        with torch.device("meta"):
            model = build_model(arm)
            x = torch.empty(1, arm["input_channels"], *shape)
            stages, hooks = {}, []
            named = [(f"encoder{i+1}", block) for i, block in enumerate(model.encoders)]
            named += [("bottleneck", model.bottleneck)]
            named += [(f"decoder{arm['levels']-i}", block) for i, block in enumerate(model.decoders)]
            for name, block in named:
                hooks.append(block.register_forward_hook(
                    lambda m, args, out, name=name: stages.update({name: list(out.shape)})))
            out = model(x)
            for h in hooks:
                h.remove()
        reports.append(dict(**arm, parameters=sum(p.numel() for p in model.parameters()),
                            stages=stages, output_shape=list(out.shape),
                            total_3x3_convolutions=4*arm["levels"]+2))
    return reports


def native_index(dataset, pol=0, antennas=None):
    """Index native recordings without exporting or reading their held-out labels.

    antennas selects RETAINED axis indices, not original 96-antenna station IDs.
    Bad retained indices are always excluded from this injected-event experiment.
    """
    dataset = Path(dataset).expanduser().resolve()
    if pol not in (0, 1):
        raise ValueError("pol must be 0 or 1; compare feeds in separate grids")
    table = pd.read_csv(dataset / "dataset.csv")
    required = {"sample_id", "path", "split", "rfi_type"}
    if not required <= set(table) or table[list(required)].isna().any().any():
        raise ValueError(f"Native dataset.csv requires {sorted(required)}")
    if not table.sample_id.is_unique or not table.path.is_unique:
        raise ValueError("Duplicate recording IDs or paths")
    if not set(table.split) <= {"train", "val", "test"}:
        raise ValueError("Native v2 splits must be train/val/test")
    rows, backgrounds, sources, event_splits = [], {}, {}, {}
    for row in table.itertuples():
        folder = (dataset / row.path).resolve()
        if not folder.is_relative_to(dataset):
            raise ValueError("Recording path escapes dataset")
        meta = json.loads((folder / "recording.json").read_text())
        if str(meta.get("version")) != "2.0":
            raise ValueError("Expected native v2.0 recording metadata")
        background = meta["background"]
        if background["split"] != row.split or meta["generator"]["split"] != row.split:
            raise ValueError("Catalog/metadata split mismatch")
        bid = str(background["id"])
        if "background" in table and str(row.background) != bid:
            raise ValueError("Catalog/metadata background mismatch")
        previous = backgrounds.setdefault(bid, row.split)
        if previous != row.split:
            raise ValueError("Background leakage across splits")
        # Concrete census sources have identities. Modelled impulses and persistent
        # line frequencies do not identify individual examples and are not IDs.
        source_events = {str(background['event'])}
        for event in meta["events"]:
            src = event.get("source", {})
            if isinstance(src, dict):
                source_events.update(str(src[k]) for k in ('event','train_event') if k in src)
            if isinstance(src, dict) and ("event" in src or "train_event" in src):
                identity = json.dumps(src, sort_keys=True)
                if sources.setdefault(identity, row.split) != row.split:
                    raise ValueError("RFI source example leakage across splits")
        for identity in source_events:
            if event_splits.setdefault(identity, row.split) != row.split:
                raise ValueError('Joint background/RFI-template event leakage across native splits')
        if not np.isclose(meta["label_noise_fraction"], .01):
            raise ValueError("Expected v2 1% injected-power label rule")
        raw = np.load(folder / "power.npy", mmap_mode="r", allow_pickle=False)
        shape = raw.shape
        if raw.dtype != np.uint8 or len(shape) != 4 or shape[3] != 2 or min(shape) <= 0:
            raise ValueError("Expected uint8 power with time/antenna/channel/two-pol axes")
        if list(shape) != meta["shape"] or len(meta["antenna_index"]) != shape[1]:
            raise ValueError("Stored shape or antenna metadata mismatch")
        station_ids = meta["antenna_index"]
        if (any(type(value) is not int or not 0 <= value < 96 for value in station_ids)
                or len(set(station_ids)) != len(station_ids)):
            raise ValueError("Antenna physical IDs must be unique integers in 0..95")
        for name in ["rfi_mask.npy", "ignore_mask.npy"]:
            packed = np.load(folder / name, mmap_mode="r", allow_pickle=False)
            if packed.dtype != np.uint8 or packed.shape != (shape[0], shape[1], (shape[2] + 7) // 8, 2):
                raise ValueError(f"Invalid channel-packed {name}")
        bad_indices = meta["bad_antennas"]
        if (any(type(value) is not int for value in bad_indices)
                or len(set(bad_indices)) != len(bad_indices)):
            raise ValueError("Bad antennas must be unique integer retained-axis indices")
        bad = set(bad_indices)  # These are retained-axis positions, not station IDs.
        if not bad <= set(range(shape[1])):
            raise ValueError("Bad antenna index outside retained antenna axis")
        selected = list(range(shape[1])) if antennas is None else list(antennas)
        if len(selected) != len(set(selected)) or not set(selected) <= set(range(shape[1])):
            raise ValueError("Selected retained antenna index is duplicate or unavailable")
        for antenna in selected:
            if antenna in bad:
                continue
            rows.append(dict(sample_id=f"{row.sample_id}_a{antenna:02d}_p{pol}",
                             recording_id=int(row.sample_id), dataset_root=str(dataset),
                             recording_path=str(folder), background_id=bid,
                             source_events=json.dumps(sorted(source_events)),
                             split="validation" if row.split == "val" else row.split,
                             native_split=row.split, family=row.rfi_type, pol=pol,
                             feed=("B", "A")[pol],
                             antenna=antenna, station_index=meta["antenna_index"][antenna],
                             n_time=shape[0], n_channels=shape[2],
                             bad_antennas_excluded=len(bad.intersection(selected)),
                             reference_power_ratio=getattr(row, "reference_power_ratio", np.nan),
                             subband=meta["subband"]))
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No usable good-antenna samples")
    return frame


@lru_cache(maxsize=256)
def _native_antenna_mean(folder, pol, size, mtime_ns, metadata_sha256):
    folder = Path(folder)
    meta = json.loads((folder / "recording.json").read_text())
    raw = np.load(folder / "power.npy", mmap_mode="r", allow_pickle=False)
    good = [i for i in range(raw.shape[1]) if i not in meta["bad_antennas"]]
    if not good:
        raise ValueError("No good antennas for array mean")
    mean = np.zeros((raw.shape[0], raw.shape[2]), dtype=np.float32)
    for antenna in good:
        mean += raw[:, antenna, :, pol]
    mean /= len(good)
    mean.setflags(write=False)
    return mean


def antenna_mean_power(row):
    """Same-recording/feed mean; cache native means without averaging labels."""
    if hasattr(row, "recording_path") and pd.notna(row.recording_path):
        folder = Path(row.recording_path)
        if hasattr(row, 'native_context_path') and pd.notna(row.native_context_path):
            if row.native_context_pol != row.pol:
                raise ValueError('Native context cache polarization differs from target')
            for path, expected in [(folder/'power.npy', row.native_context_power_sha256),
                                   (folder/'recording.json', row.native_context_metadata_sha256),
                                   (Path(row.native_context_path), row.native_context_sha256)]:
                _verify_linear_file(path, expected)
            mean = np.load(row.native_context_path, mmap_mode='r', allow_pickle=False)
            if mean.dtype != np.float32:
                raise ValueError('Native context cache must preserve float32 power')
        else:
            stat = (folder / "power.npy").stat()
            mean = _native_antenna_mean(str(folder), int(row.pol), stat.st_size,
                                       stat.st_mtime_ns, file_hash(folder / "recording.json"))
    elif hasattr(row, "cache_input") and pd.notna(row.cache_input):
        mean = decode_cached_channel(row, int(row.pol)+2)
    else:
        mean = np.load(row.antenna_mean_path, allow_pickle=False)
        if getattr(row, 'linear_cache', False):
            _verify_linear_file(row.antenna_mean_path, row.antenna_mean_sha256)
            if mean.ndim != 3 or mean.shape[0] != 2:
                raise ValueError('Expected raw-linear [2,T,F] human context cache')
            mean = mean[int(row.pol)]
        mean = mean.astype(np.float32)
    if mean.ndim != 2 or not np.isfinite(mean).all() or (mean < 0).any():
        raise ValueError("Expected finite nonnegative 2D antenna mean power")
    return mean


def power_features(row, power):
    if not row.use_antenna_mean:
        return power[None]
    mean = antenna_mean_power(row)
    if mean.shape != power.shape:
        raise ValueError("Local power and antenna mean must have identical shapes")
    return np.stack([power, mean])


def fit_normalization(frame):
    clean = frame[(frame.split == "train") & (frame.family == "clean")]
    if clean.empty:
        raise ValueError("Need certified clean training rows with family='clean'")
    count = 0
    channels = 2 if bool(frame.use_antenna_mean.iloc[0]) else 1
    total, squares = np.zeros(channels, dtype=np.float64), np.zeros(channels, dtype=np.float64)
    for row in clean.itertuples():
        power, truth, valid = read_arrays(row)
        if (truth & valid).any():
            raise ValueError("Clean normalization row contains positive truth")
        features = power_features(row, power)[:, valid].astype(np.float64)
        count += features.shape[1]
        total += features.sum(axis=1)
        squares += np.square(features).sum(axis=1)
    if not count:
        raise ValueError("No certified clean pixels for normalization")
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0))
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid clean training variance")
    return dict(mean=mean.tolist(), std=std.tolist(), clean_pixel_count=count,
                channels=["local_power", "same_feed_good_antenna_mean"][:channels])


def normalization_config(frame, mode='fixed-clean'):
    if mode == 'fixed-clean':
        return dict(mode=mode, **fit_normalization(frame))
    if mode != 'per-image-robust':
        raise ValueError('Unknown normalization mode')
    channels = 2 if bool(frame.use_antenna_mean.iloc[0]) else 1
    return dict(mode=mode, mean=[0.]*channels, std=[1.]*channels,
                channels=['local_power', 'same_feed_good_antenna_mean'][:channels],
                iqr_divisor=1.3489795003921634, scale_floor=1.,
                statistics='Independent time-frequency median/IQR per image and feature channel; no labels')


def normalize_features(features, norm):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 3 or not np.isfinite(features).all():
        raise ValueError('Expected finite [feature,T,F] power')
    if norm.get('mode', 'fixed-clean') == 'per-image-robust':
        q = np.percentile(features, [25, 50, 75], axis=(1,2), method='linear')
        location = q[1].astype(np.float32)
        scale = np.maximum((q[2]-q[0])/norm['iqr_divisor'], norm['scale_floor']).astype(np.float32)
    else:
        location = np.asarray(norm['mean'], dtype=np.float32)
        scale = np.asarray(norm['std'], dtype=np.float32)
    value = (features-location[:,None,None])/scale[:,None,None]
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite normalized power')
    return value.astype(np.float32)


def feature_source_signature(row):
    """Cheap mutation guard for frozen input-only normalization statistics."""
    paths = ([str(Path(row.recording_path)/'power.npy'), str(Path(row.recording_path)/'recording.json')]
             if hasattr(row, 'recording_path') and pd.notna(row.recording_path)
             else [str(row.power_path), str(row.antenna_mean_path)] if bool(row.use_antenna_mean)
             else [str(row.power_path)])
    if hasattr(row, 'native_context_path') and pd.notna(row.native_context_path):
        paths.append(str(row.native_context_path))
    return json.dumps([(p, Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths])


def cache_feature_statistics(frame, norm):
    """Freeze per-image/feed statistics once; labels never enter this calculation."""
    if norm.get('mode') != 'per-image-robust':
        return frame
    frame = frame.copy()
    locations, scales, signatures = [], [], []
    for row in frame.itertuples():
        power, _, _ = read_arrays(row)
        signature = feature_source_signature(row)
        features = power_features(row, power)
        q = np.percentile(features, [25, 50, 75], axis=(1,2), method='linear')
        locations.append(json.dumps(q[1].astype(np.float32).tolist()))
        scales.append(json.dumps(np.maximum((q[2]-q[0])/norm['iqr_divisor'], norm['scale_floor']).astype(np.float32).tolist()))
        if feature_source_signature(row) != signature:
            raise ValueError('Input changed while computing normalization statistics')
        signatures.append(signature)
    frame['normalization_location'] = locations
    frame['normalization_scale'] = scales
    frame['normalization_source_signature'] = signatures
    return frame


class Images(Dataset):
    def __init__(self, frame, norm):
        self.rows = list(frame.itertuples())
        self.norm = norm

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        p, y, v = read_arrays(row)
        if not v.any():
            raise ValueError(f"No valid pixels in {row.sample_id}")
        features = power_features(row, p)
        if self.norm.get('mode') == 'per-image-robust' and hasattr(row, 'normalization_location'):
            if feature_source_signature(row) != row.normalization_source_signature:
                raise ValueError('Input changed after normalization statistics were frozen')
            cached = dict(mean=json.loads(row.normalization_location), std=json.loads(row.normalization_scale))
            normalized = normalize_features(features, cached)
        else:
            normalized = normalize_features(features, self.norm)
        return (torch.from_numpy(normalized),
                torch.from_numpy(y.astype(np.float32)[None]),
                torch.from_numpy(v[None]))


def masked_loss(logits, truth, valid):
    if not valid.any():
        raise ValueError("No valid loss pixels")
    return nn.functional.binary_cross_entropy_with_logits(logits[valid], truth[valid])


def histogram(probability, truth, valid, bins=65536):
    q = np.floor(np.clip(probability, 0, 1).astype(np.float64) * (bins - 1)).astype(np.int64)
    return np.stack([np.bincount(q[valid & truth], minlength=bins),
                     np.bincount(q[valid & ~truth], minlength=bins)])


def histogram_ap(h):
    bins = h.shape[1]
    if not h[0].sum():
        return float("nan")
    weights = h.ravel()
    present = weights > 0
    return float(average_precision_score(np.repeat([1, 0], bins)[present],
                 np.tile(np.arange(bins), 2)[present], sample_weight=weights[present]))


def calibrate(h, target_fpr):
    if not 0 <= target_fpr <= 1 or h[1].sum() == 0:
        raise ValueError("Need validation negatives and FPR in [0,1]")
    tails = np.r_[np.cumsum(h[1, ::-1])[::-1], 0]
    return int(np.flatnonzero(tails / h[1].sum() <= target_fpr)[0])


@torch.no_grad()
def evaluate(model, frame, norm, device, cut=None, output=None, bins=65536):
    model.eval()
    dataset = Images(frame, norm)
    pooled = np.zeros((2, bins), dtype=np.int64)
    family_hist = {}
    feed_hist = {}
    records = []
    worst = []
    for i, row in enumerate(dataset.rows):
        x, y, v = dataset[i]
        p = model(x[None].to(device)).sigmoid()[0, 0].cpu().numpy()
        truth, valid = y[0].numpy().astype(bool), v[0].numpy()
        h = histogram(p, truth, valid, bins)
        pooled += h
        family_hist.setdefault(row.family, np.zeros_like(h))[:] += h
        feed = str(getattr(row, 'feed', ('B','A')[int(getattr(row, 'pol', 0))]))
        feed_hist.setdefault(feed, np.zeros_like(h))[:] += h
        if cut is None:
            continue
        pred = np.floor(p.astype(np.float64) * (bins - 1)).astype(np.int64) >= cut
        tp = int((pred & truth & valid).sum())
        fp = int((pred & ~truth & valid).sum())
        fn = int((~pred & truth & valid).sum())
        tn = int((~pred & ~truth & valid).sum())
        record = {k: getattr(row, k) for k in frame.columns if not k.endswith("_path")}
        record.update(tp=tp, fp=fp, fn=fn, tn=tn, ap=histogram_ap(h))
        records.append(record)
        if output is not None and tp + fn:
            worst.append((fn / (tp + fn), i))
    result = {"ap": histogram_ap(pooled), "histogram": pooled,
              "family_ap": {k: histogram_ap(h) for k, h in family_hist.items()},
              "feed_ap": {k: histogram_ap(h) for k, h in feed_hist.items()}}
    if cut is not None:
        result["records"] = pd.DataFrame(records)
    if output is not None:
        output = Path(output)
        output.mkdir(exist_ok=True)
        np.savez_compressed(output / "score_histograms.npz", pooled=pooled,
                            **{f"family_{k}": v for k, v in family_hist.items()})
        result["records"].to_csv(output / "per_sample.csv", index=False)
        for grouping in ["family", "background_id"]:
            report = result["records"].groupby(grouping)[["tp", "fp", "fn", "tn"]].sum()
            report["precision"] = report.tp / (report.tp + report.fp).replace(0, np.nan)
            report["recall"] = report.tp / (report.tp + report.fn).replace(0, np.nan)
            report["fpr"] = report.fp / (report.fp + report.tn).replace(0, np.nan)
            if grouping == "family":
                report["ap"] = pd.Series(result["family_ap"])
            report.to_csv(output / f"by_{grouping}.csv")
        # Re-run only the worst three samples; retain no entire dataset in memory.
        import matplotlib.pyplot as plt
        for rank, (_, i) in enumerate(sorted(worst, reverse=True)[:3]):
            x, y, v = dataset[i]
            p = model(x[None].to(device)).sigmoid()[0, 0].cpu().numpy()
            pred = np.floor(p.astype(np.float64) * (bins - 1)).astype(np.int64) >= cut
            truth, valid = y[0].numpy().astype(bool), v[0].numpy()
            power = read_arrays(dataset.rows[i])[0]
            panels = [np.log1p(power), truth, p, pred, (~pred & truth & valid), ~valid]
            fig, axes = plt.subplots(1, 6, figsize=(18, 5))
            for ax, arr, title in zip(axes, panels, ["log1p(power)", "truth", "score", "prediction", "false negatives", "ignored"]):
                ax.imshow(arr, aspect="auto", interpolation="nearest")
                ax.set_title(title); ax.set_xlabel("frequency bin")
            axes[0].set_ylabel("time bin")
            fig.suptitle(str(dataset.rows[i].sample_id)); fig.tight_layout()
            fig.savefig(output / f"worst_recall_{rank + 1}.png", dpi=120)
            plt.close(fig)
    return result


def train_models(frame, out, arms, seed, norm, config, device,
                 epochs=100, min_epochs=20, patience=10, min_delta=.001,
                 lr=3e-4, target_fpr=.001, resume=False):
    train = frame[frame.split == "train"]
    validation = frame[frame.split == "validation"]
    seeds = [seed]
    summary = []
    for arm in arms:
        for seed in seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
            model = build_model(arm).to(device)
            # Separate sampler RNG preserves sample order across different architectures.
            sampler_rng = torch.Generator().manual_seed(seed)
            loader = DataLoader(Images(train, norm), batch_size=1, shuffle=True,
                                generator=sampler_rng, num_workers=0)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            trial = out / f"{arm['name']}_seed{seed}"
            trial.mkdir(exist_ok=resume)
            identity = dict(arm=arm, seed=seed, normalization=norm, config=config,
                            min_epochs=min_epochs, patience=patience, min_delta=min_delta,
                            lr=lr, target_fpr=target_fpr)
            best_ap, anchor, stale = -float("inf"), -float("inf"), 0
            plateau = False
            history = []
            started = time.perf_counter()
            start_epoch = 1
            if resume and (trial/'last.pt').exists():
                saved = torch.load(trial/'last.pt', map_location=device, weights_only=False)
                if saved['identity'] != identity:
                    raise ValueError('Resume scientific configuration changed')
                model.load_state_dict(saved['model'])
                optimizer.load_state_dict(saved['optimizer'])
                history, best_ap, anchor, stale = (saved[k] for k in ['history', 'best_ap', 'anchor', 'stale'])
                plateau = saved['plateau']
                start_epoch = saved['epoch'] + 1
                random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
                torch.set_rng_state(saved['torch_rng'].cpu())
                sampler_rng.set_state(saved['sampler_rng'].cpu())
                if device.type == 'cuda':
                    torch.cuda.set_rng_state_all([r.cpu() for r in saved['cuda_rng']])
                started -= saved['seconds']
                if plateau:
                    start_epoch = epochs + 1
            epoch = history[-1]['epoch'] if history else 0
            for epoch in range(start_epoch, epochs + 1):
                model.train()
                total_loss, pixels = 0., 0
                for x, y, v in loader:
                    x, y, v = x.to(device), y.to(device), v.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = masked_loss(model(x), y, v)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise ValueError("Missing or nonfinite training gradient")
                    optimizer.step()
                    n = int(v.sum()); total_loss += loss.item() * n; pixels += n
                score = evaluate(model, validation, norm, device)["ap"]
                if not np.isfinite(score):
                    raise ValueError("Validation needs positive labels")
                if score > best_ap:
                    best_ap = score
                    torch.save({"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                                "arm": arm, "normalization": norm, "seed": seed,
                                "epoch": epoch, "validation_ap": score,
                                "data_config": config}, trial / "best.pt")
                if score > anchor + min_delta:
                    anchor, stale = score, 0
                else:
                    stale += 1
                history.append(dict(epoch=epoch, train_bce=total_loss / pixels,
                                    validation_ap=score))
                pd.DataFrame(history).to_csv(trial / "history.csv", index=False)
                print(arm["name"], seed, epoch, f"validation AP={score:.5f}", flush=True)
                plateau = epoch >= min_epochs and stale >= patience
                last = dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            epoch=epoch, history=history, best_ap=best_ap, anchor=anchor, stale=stale,
                            plateau=plateau, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                            torch_rng=torch.get_rng_state(), sampler_rng=sampler_rng.get_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                            seconds=time.perf_counter()-started)
                torch.save(last, trial/'last.pt.tmp')
                (trial/'last.pt.tmp').replace(trial/'last.pt')
                if plateau:
                    break
            checkpoint = torch.load(trial / "best.pt", map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            h = evaluate(model, validation, norm, device)["histogram"]
            cut = calibrate(h, target_fpr)
            result = evaluate(model, validation, norm, device, cut, trial / "validation")
            totals = result["records"][["tp", "fp", "fn", "tn"]].sum()
            tp, fp, fn, tn = (int(totals[k]) for k in ["tp", "fp", "fn", "tn"])
            metrics = dict(arm=arm["name"], seed=seed, ap=result["ap"],
                           train_ap=evaluate(model, train, norm, device)["ap"],
                           precision=tp / (tp + fp) if tp + fp else None,
                           recall=tp / (tp + fn), fpr=fp / (fp + tn), cut=cut,
                           parameters=sum(p.numel() for p in model.parameters()),
                           best_epoch=checkpoint["epoch"], epochs_run=epoch,
                           plateau_reached=plateau, levels=arm["levels"],
                           use_skips=arm["use_skips"], base_channels=arm["base_channels"],
                           input_channels=arm["input_channels"], convs_per_block=2,
                           total_3x3_convolutions=4*arm["levels"]+2,
                           checkpoint=str((trial / "best.pt").relative_to(out)),
                           seconds=time.perf_counter() - started)
            checkpoint["cut"] = cut
            checkpoint["target_fpr"] = target_fpr
            checkpoint["calibration_population"] = config["calibration_population"]
            torch.save(checkpoint, trial / "best.pt")
            (trial / "metrics.json").write_text(json.dumps(metrics, indent=2))
            summary.append(metrics)
            pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
            del checkpoint, model, optimizer, loader
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return pd.DataFrame(summary)


def profile_grid(frame, norm, arms, seed, warmup=1, steps=3, lr=3e-4):
    """Profile real full-size training data; never interpret profiling as performance."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for full-image profiling")
    if warmup < 0 or steps < 1:
        raise ValueError("Nonnegative warmup and positive profile steps required")
    train = frame[frame.split == "train"]
    x, y, valid = Images(train.iloc[:1], norm)[0]
    x, y, valid = (a[None].to("cuda") for a in (x, y, valid))
    reports = []
    for arm in arms:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = build_model(arm).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        def update():
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y, valid)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss during profiling")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Missing or nonfinite gradient during profiling')
            losses.append(float(loss.detach()))
            optimizer.step()
        for _ in range(warmup):
            update()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(steps):
            update()
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - started) / steps
        allocated = torch.cuda.max_memory_allocated()
        model.eval()
        with torch.no_grad():
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(steps):
                model(x)
            torch.cuda.synchronize()
            inference_seconds = (time.perf_counter() - started) / steps
        reports.append(dict(arm=arm["name"], seconds_per_update=seconds,
                            seconds_per_forward=inference_seconds,
                            peak_allocated_bytes=allocated, initial_bce=losses[0], final_bce=losses[-1],
                            finite_gradients=True,
                            parameters=sum(p.numel() for p in model.parameters())))
        print("PROFILE", reports[-1], flush=True)
        del model, optimizer
        torch.cuda.empty_cache()
    return reports




def decode_cached_channel(row, channel):
    if file_hash(row.cache_input) != row.cache_input_sha256:
        raise ValueError('Cached input checksum differs')
    features = np.load(row.cache_input, mmap_mode='r', allow_pickle=False)
    if features.ndim != 3 or features.shape[0] != 4 or features.dtype != np.float32:
        raise ValueError('Expected float32 [4,T,F] normalized feature cache')
    value = features[channel].astype(np.float64)*row.cache_scales[channel] + row.cache_medians[channel]
    if not np.isfinite(value).all() or value.min() < -1e-3:
        raise ValueError('Cache inverse transform produced invalid power; check exact preparation statistics')
    # Roundoff from float32 cached normalization can produce tiny negatives.
    return np.maximum(value,0).astype(np.float32)


def read_cached_arrays(row):
    power = decode_cached_channel(row, int(row.pol))
    if file_hash(row.cache_mask) != row.cache_mask_sha256:
        raise ValueError('Cached mask checksum differs')
    with np.load(row.cache_mask, allow_pickle=False) as masks:
        for key in ('target', 'valid'):
            arr = masks[key]
            if arr.dtype != np.uint8 or arr.shape != (2, power.shape[0], (power.shape[1]+7)//8):
                raise ValueError('Invalid packed mask geometry')
        truth = np.unpackbits(masks['target'][int(row.pol)],axis=-1,count=power.shape[1]).astype(bool)
        valid = np.unpackbits(masks['valid'][int(row.pol)],axis=-1,count=power.shape[1]).astype(bool)
    return power, truth, valid


def load_normalized_cache(path, pol, antenna_mean, medians, scales):
    """Read the supplied training script's protocol cache contract, undo scaling."""
    if (medians is None) != (scales is None):
        raise ValueError('Provide both --cache-medians and --cache-scales or per-record metadata')
    protocol = json.loads(path.read_text())
    if not protocol.get('passed'):
        raise ValueError('Cache data preflight has not passed')
    rows=[]
    for record in protocol['records']:
        if record['split']!='human_test':
            continue
        paths={}
        for key in ('input','mask'):
            item=(path.parent/record[key]).resolve()
            if not item.is_relative_to(path.parent):
                raise ValueError('Cache path escapes protocol root')
            paths[key]=str(item)
        per_record = record.get('normalization', {})
        row_medians = per_record.get('median', medians)
        row_scales = per_record.get('scale', scales)
        if row_medians is None or row_scales is None or len(row_medians)!=4 or len(row_scales)!=4:
            raise ValueError('Normalized caches require --cache-medians/--cache-scales or exact per-record statistics')
        if (not np.isfinite(row_medians).all() or not np.isfinite(row_scales).all()
                or (np.asarray(row_scales)<=0).any()):
            raise ValueError('Invalid cache inverse-normalization statistics')
        if 'block' not in record:
            raise ValueError('Human cache needs actual source block IDs, not observing dates')
        row=dict(sample_id=str(record['key']), background_id=str(record['block']),
                 source_events=json.dumps([str(record.get('event', record['block'].split('_')[0]))]),
                 family='human_boxes', split='test', pol=pol,
                 cache_input=paths['input'], cache_mask=paths['mask'],
                 cache_input_sha256=record['input_sha256'], cache_mask_sha256=record['mask_sha256'],
                 cache_medians=list(row_medians), cache_scales=list(row_scales),
                 power_identity=paths['input'], use_antenna_mean=bool(antenna_mean))
        from types import SimpleNamespace
        _, _, valid=read_cached_arrays(SimpleNamespace(**row))
        if valid.any():  # Unannotated feeds contribute neither loss nor metrics.
            rows.append(row)
    frame=pd.DataFrame(rows)
    if frame.empty or not frame.sample_id.is_unique:
        raise ValueError('No annotated human examples for selected feed, or duplicate cache keys')
    return frame


@lru_cache(maxsize=2048)
def _linear_hash(path, size, mtime_ns):
    return file_hash(path)


def _verify_linear_file(path, expected):
    stat = Path(path).stat()
    if _linear_hash(str(path), stat.st_size, stat.st_mtime_ns) != expected:
        raise ValueError('Raw-linear cache checksum differs')


def read_linear_cache(row):
    _verify_linear_file(row.power_path, row.power_sha256)
    _verify_linear_file(row.mask_path, row.mask_sha256)
    raw = np.load(row.power_path, allow_pickle=False)
    if raw.ndim != 3 or raw.shape[0] != 2 or raw.dtype != np.uint8:
        raise ValueError('Expected native raw-linear [2,T,F] uint8 power cache')
    power = raw[int(row.pol)].astype(np.float32)
    with np.load(row.mask_path, allow_pickle=False) as z:
        expected = (2, power.shape[0], (power.shape[1]+7)//8)
        if any(z[k].dtype != np.uint8 or z[k].shape != expected for k in ('target','valid')):
            raise ValueError('Invalid raw-linear cache mask geometry')
        truth = np.unpackbits(z['target'][int(row.pol)], axis=-1, count=power.shape[1]).astype(bool)
        valid = np.unpackbits(z['valid'][int(row.pol)], axis=-1, count=power.shape[1]).astype(bool)
    return power, truth, valid


def read_arrays(row):
    """Read local linear power and masks directly; no project imports."""
    if getattr(row, 'linear_cache', False):
        return read_linear_cache(row)
    if hasattr(row, 'cache_input') and pd.notna(row.cache_input):
        power, truth, valid = read_cached_arrays(row)
        return power, truth, valid
    if hasattr(row, 'recording_path') and pd.notna(row.recording_path):
        folder = Path(row.recording_path)
        antenna, pol = int(row.antenna), int(row.pol)
        raw = np.load(folder/'power.npy', mmap_mode='r', allow_pickle=False)
        power = raw[:, antenna, :, pol].astype(np.float32)
        def unpack(name):
            packed = np.load(folder/name, mmap_mode='r', allow_pickle=False)
            return np.unpackbits(packed[:, antenna, :, pol], axis=1,
                                 count=raw.shape[2]).astype(bool)
        truth, ignore = unpack('rfi_mask.npy'), unpack('ignore_mask.npy')
    else:
        power = np.load(row.power_path, allow_pickle=False).astype(np.float32)
        truth = np.load(row.mask_path, allow_pickle=False)
        ignore = np.load(row.ignore_path, allow_pickle=False)
    if power.ndim != 2 or truth.shape != power.shape or ignore.shape != power.shape:
        raise ValueError(f'Expected aligned 2D arrays for {row.sample_id}')
    if not np.isfinite(power).all() or (power < 0).any():
        raise ValueError('Expected finite nonnegative linear power')
    if not np.isin(truth, [0, 1]).all() or not np.isin(ignore, [0, 1]).all():
        raise ValueError('Expected binary unpacked masks')
    return power, truth.astype(bool), ~ignore.astype(bool)


def load_source(path, role=None, pol=0, antennas=None, antenna_mean=False, cache_medians=None, cache_scales=None):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == '.json':
        if role != 'test':
            raise ValueError('Normalized caches are supported for human test only')
        return load_normalized_cache(path, pol, antenna_mean, cache_medians, cache_scales)
    if path.is_dir():
        frame = native_index(path, pol, antennas)
        frame['power_identity'] = frame.recording_path.map(lambda p: str(Path(p)/'power.npy'))
    else:
        frame = pd.read_csv(path, dtype={'sample_id': str, 'background_id': str})
        required = {'sample_id', 'background_id', 'power_path', 'mask_path', 'ignore_path'}
        if antenna_mean:
            required.add('antenna_mean_path')
        if not required <= set(frame) or frame[list(required)].isna().any().any():
            raise ValueError(f'{path} requires nonempty columns {sorted(required)}')
        if 'family' not in frame:
            frame['family'] = 'human_boxes' if role == 'test' else 'unknown'
        if frame.family.isna().any():
            raise ValueError('Empty family labels are not allowed')
        if 'split' not in frame:
            if role is None:
                raise ValueError('Combined training manifest needs a split column, or pass --val-data')
            frame['split'] = role
        frame['split'] = frame.split.replace({'val': 'validation'})
        for col in ['power_path', 'mask_path', 'ignore_path'] + (['antenna_mean_path'] if antenna_mean else []):
            frame[col] = frame[col].map(lambda p: str((path.parent / p).resolve()))
            if not frame[col].map(lambda p: Path(p).is_file()).all():
                raise FileNotFoundError(f'Missing file in {col} of {path}')
        if 'bad_antenna' in frame:
            if not frame.bad_antenna.isin([0, 1]).all():
                raise ValueError('bad_antenna must be 0 or 1')
            frame = frame[frame.bad_antenna == 0].copy()
        frame['power_identity'] = frame.power_path
    if not set(frame.split) <= {'train', 'validation', 'test'}:
        raise ValueError('Use split train/val/validation/test')
    if not frame.sample_id.is_unique:
        raise ValueError('Duplicate sample IDs')
    if (frame.groupby('background_id').split.nunique() > 1).any():
        raise ValueError('Source background leakage between splits')
    if role is not None:
        frame = frame[frame.split == role].copy()
    if frame.empty:
        raise ValueError(f'No usable {role or "training/validation"} rows in {path}')
    frame['use_antenna_mean'] = bool(antenna_mean)
    return frame


def assert_isolated(left, right, *, check_events=True):
    if set(left.background_id.astype(str)) & set(right.background_id.astype(str)):
        raise ValueError('Source background leakage between datasets')
    if set(left.power_identity) & set(right.power_identity):
        raise ValueError('Reused source power paths between datasets')
    if check_events and 'source_events' in left and 'source_events' in right:
        events = lambda frame: {str(event) for value in frame.source_events for event in json.loads(value)}
        if events(left) & events(right):
            raise ValueError('Joint background/RFI-template event leakage between datasets')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def check_shapes(frame, expected=(4096, 384)):
    """Checks every selected image/mask and feature alignment before training."""
    for row in frame.itertuples():
        power, truth, valid = read_arrays(row)
        if tuple(power.shape) != tuple(expected):
            raise ValueError(f'{row.sample_id}: expected {expected}, got {power.shape}')
        if not valid.any():
            raise ValueError(f'{row.sample_id}: no valid pixels')
        power_features(row, power)


def run_experiment(train_data, output, val_data=None, *, pol=0, antennas=None,
                   antenna_mean=False, epochs=100, min_epochs=20, patience=10,
                   min_delta=.001, lr=3e-4, target_fpr=.001, profile_steps=3,
                   require_cuda=True, expected_shape=(4096, 384), seed=163,
                   normalization='fixed-clean'):
    """Train/select using injected data only. Human labels are never read here."""
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the scientific experiment')
    if min(epochs, min_epochs, patience) < 1 or lr <= 0 or min_delta < 0 or not 0 < target_fpr < 1:
        raise ValueError('Invalid training/stopping/calibration settings')
    if require_cuda and profile_steps < 1:
        raise ValueError('Full-image GPU profiling is required before the grid')
    out = Path(output).expanduser().resolve()
    if out.exists():
        raise FileExistsError('Choose a new output directory; previous attempts are preserved')
    options = dict(pol=pol, antennas=antennas, antenna_mean=antenna_mean)
    if val_data is None:
        combined = load_source(train_data, **options)
        train = combined[combined.split == 'train'].copy()
        validation = combined[combined.split == 'validation'].copy()
    else:
        train = load_source(train_data, role='train', **options)
        validation = load_source(val_data, role='validation', **options)
    if train.empty or validation.empty:
        raise ValueError('Both injected training and validation examples are required')
    assert_isolated(train, validation)
    frame = pd.concat([train, validation], ignore_index=True)
    check_shapes(frame, expected_shape)
    norm = normalization_config(frame, normalization)
    frame = cache_feature_statistics(frame, norm)
    arms = model_arms(8, antenna_mean)
    shapes = describe_grid(8, expected_shape, antenna_mean)
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError('Seed must be in [0, 2**32)')
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out/'resolved_manifest.csv', index=False)
    config = dict(protocol='phase1_injected_local_only' if not antenna_mean else 'separate_antenna_mean_grid',
                  train_data=str(Path(train_data).resolve()),
                  val_data=str(Path(val_data).resolve()) if val_data else None,
                  seed=seed, arms=arms, normalization=norm, expected_shape=list(expected_shape),
                  pol=pol, retained_antennas=antennas, antenna_mean=antenna_mean,
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  implementation_sha256=file_hash(__file__), torch_version=str(torch.__version__),
                  numpy_version=np.__version__, precision='float32',
                  gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu_fixture',
                  epochs=epochs, min_epochs=min_epochs, patience=patience, min_delta=min_delta,
                  lr=lr, target_fpr=target_fpr, profile_steps=profile_steps,
                  calibration_population='all valid injected-validation negatives',
                  selection='highest injected validation AP; exact ties: fewer levels then parameters',
                  test_used_for_selection=False,
                  leakage_checks='declared original background IDs and resolved power paths')
    sources = [Path(train_data)] + ([Path(val_data)] if val_data else [])
    config['catalog_sha256'] = {str(p.resolve()): file_hash(p/'dataset.csv' if p.is_dir() else p) for p in sources}
    config['resolved_manifest_sha256'] = file_hash(out/'resolved_manifest.csv')
    write_json(out/'run_config.json', config)
    write_json(out/'architecture_shapes.json', shapes)
    state = dict(status='profiling', completed=0)
    write_json(out/'status.json', state)
    try:
        profiles = profile_grid(frame, norm, arms, seed, steps=profile_steps, lr=lr) if profile_steps else []
        write_json(out/'gpu_profile.json', profiles)
        state['status'] = 'training'; write_json(out/'status.json', state)
        training_out = out/'training'; training_out.mkdir()
        summary = train_models(frame, training_out, arms, seed, norm, config, device,
                               epochs, min_epochs, patience, min_delta, lr, target_fpr)
        if profiles:
            summary = summary.merge(pd.DataFrame(profiles), on=['arm', 'parameters'], validate='one_to_one')
        summary['train_validation_ap_gap'] = summary.train_ap - summary.ap
        summary.to_csv(out/'summary.csv', index=False)
        paired = summary.pivot(index='levels', columns='use_skips', values='ap')
        paired.columns = ['ap_skip' if c else 'ap_noskip' for c in paired.columns]
        paired['skip_ap_difference'] = paired.ap_skip - paired.ap_noskip
        paired.to_csv(out/'skip_comparison.csv')
        ranked = summary.sort_values(['ap', 'levels', 'parameters', 'arm'], ascending=[False, True, True, True])
        winner = ranked.iloc[0]
        checkpoint_path = Path('training')/winner.checkpoint
        write_json(out/'selection.json', dict(arm=winner.arm, validation_ap=float(winner.ap),
                   checkpoint=str(checkpoint_path), checkpoint_sha256=file_hash(out/checkpoint_path),
                   run_config_sha256=file_hash(out/'run_config.json'),
                   resolved_manifest_sha256=file_hash(out/'resolved_manifest.csv'),
                   provisional=True, unconverged_arms=summary.loc[~summary.plateau_reached, 'arm'].tolist(),
                   test_used_for_selection=False))
        frozen_models = []
        for row in summary.itertuples():
            path = Path('training')/row.checkpoint
            frozen_models.append(dict(arm=row.arm, checkpoint=str(path),
                                      checkpoint_sha256=file_hash(out/path),
                                      validation_ap=float(row.ap), best_epoch=int(row.best_epoch),
                                      cut=int(row.cut), levels=int(row.levels), use_skips=bool(row.use_skips)))
        write_json(out/'evaluation_models.json', dict(models=frozen_models,
                   run_config_sha256=file_hash(out/'run_config.json'),
                   resolved_manifest_sha256=file_hash(out/'resolved_manifest.csv'),
                   test_used_for_selection=False))
        state.update(status='complete', completed=8); write_json(out/'status.json', state)
        return summary
    except Exception as exc:
        partial = out/'training/summary.csv'
        state.update(status='failed', completed=len(pd.read_csv(partial)) if partial.exists() else 0,
                     error=f'{type(exc).__name__}: {exc}')
        write_json(out/'status.json', state)
        raise


def test_all_models(run, test_data, output, *, require_cuda=True, cache_medians=None, cache_scales=None):
    """Evaluate every frozen best-validation checkpoint, without human refitting."""
    run = Path(run).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError('Choose a new human-test output directory')
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for full-image evaluation')
    frozen = json.loads((run/'evaluation_models.json').read_text())
    config = json.loads((run/'run_config.json').read_text())
    if frozen['test_used_for_selection'] or json.loads((run/'status.json').read_text())['status'] != 'complete':
        raise ValueError('A completed validation-only grid is required')
    for name, expected in [('run_config.json', frozen['run_config_sha256']),
                           ('resolved_manifest.csv', frozen['resolved_manifest_sha256'])]:
        if file_hash(run/name) != expected:
            raise ValueError(f'Frozen {name} changed')
    if file_hash(__file__) != config['implementation_sha256']:
        raise ValueError('Runner changed since training; evaluate with the same Python file')
    expected_arms = {arm['name']: arm for arm in config['arms']}
    models = frozen['models']
    if len(models) != 8 or len(expected_arms) != 8 or {m['arm'] for m in models} != set(expected_arms):
        raise ValueError('Evaluation requires all eight distinct frozen configurations')
    # Validate every checkpoint before opening human data or writing any results.
    for entry in models:
        checkpoint_path = (run/entry['checkpoint']).resolve()
        if not checkpoint_path.is_relative_to(run) or file_hash(checkpoint_path) != entry['checkpoint_sha256']:
            raise ValueError(f"Frozen checkpoint differs: {entry['arm']}")
    frame = load_source(test_data, role='test', pol=config['pol'], antennas=config['retained_antennas'],
                        antenna_mean=config['antenna_mean'], cache_medians=cache_medians, cache_scales=cache_scales)
    development = pd.read_csv(run/'resolved_manifest.csv', dtype={'background_id': str})
    # This is the explicitly declared historical shared-source human benchmark.
    # Source-event exposure and the strict unseen-event subgroup are audited separately.
    assert_isolated(development, frame, check_events=False)
    check_shapes(frame, config['expected_shape'])
    frame = cache_feature_statistics(frame, config['normalization'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output/'resolved_test_manifest.csv', index=False)
    provenance = dict(label_source='human', label_definition='supplied pixel masks; filled boxes if rasterized',
                      threshold_source='injected validation only',
                      normalization_source=('per-image/feed robust statistics, without labels'
                          if config['normalization'].get('mode')=='per-image-robust'
                          else 'injected clean training only'),
                      frozen_models_sha256=file_hash(run/'evaluation_models.json'),
                      test_manifest_sha256=file_hash(output/'resolved_test_manifest.csv'),
                      test_used_for_selection=False, cache_medians=cache_medians, cache_scales=cache_scales)
    write_json(output/'evaluation_config.json', provenance)
    reports = []
    write_json(output/'status.json', dict(status='testing', completed=0, expected=8))
    try:
        for entry in models:
            checkpoint = torch.load(run/entry['checkpoint'], map_location='cpu', weights_only=False)
            if (checkpoint['arm'] != expected_arms[entry['arm']] or
                    checkpoint['normalization'] != config['normalization'] or
                    checkpoint['cut'] != entry['cut'] or checkpoint['epoch'] != entry['best_epoch'] or
                    checkpoint['validation_ap'] != entry['validation_ap']):
                raise ValueError(f"Frozen model metadata differs: {entry['arm']}")
            model = build_model(checkpoint['arm']).to(device)
            model.load_state_dict(checkpoint['model'], strict=True)
            model_output = output/entry['arm']; model_output.mkdir()
            result = evaluate(model, frame, checkpoint['normalization'], device,
                              checkpoint['cut'], model_output/'diagnostics')
            totals = result['records'][['tp', 'fp', 'fn', 'tn']].sum()
            tp, fp, fn, tn = (int(totals[k]) for k in ['tp', 'fp', 'fn', 'tn'])
            report = dict(arm=entry['arm'], levels=entry['levels'], use_skips=entry['use_skips'],
                          validation_ap=entry['validation_ap'], best_epoch=entry['best_epoch'],
                          ap=result['ap'] if np.isfinite(result['ap']) else None,
                          per_feed_ap=result['feed_ap'],
                          precision=tp/(tp+fp) if tp+fp else None,
                          recall=tp/(tp+fn) if tp+fn else None, fpr=fp/(fp+tn) if fp+tn else None,
                          tp=tp, fp=fp, fn=fn, tn=tn, examples=len(frame),
                          frozen_cut_bin=checkpoint['cut'], target_validation_fpr=checkpoint['target_fpr'],
                          checkpoint_sha256=entry['checkpoint_sha256'], **provenance)
            write_json(model_output/'human_test_metrics.json', report)
            reports.append(report)
            pd.DataFrame(reports).to_csv(output/'human_summary.csv', index=False)
            write_json(output/'status.json', dict(status='testing', completed=len(reports), expected=8))
            print('HUMAN TEST', entry['arm'], 'AP=', report['ap'], flush=True)
            del checkpoint, model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        paired = pd.DataFrame(reports).pivot(index='levels', columns='use_skips', values='ap')
        paired.columns = ['ap_skip' if c else 'ap_noskip' for c in paired.columns]
        paired['skip_ap_difference'] = paired.ap_skip - paired.ap_noskip
        paired.to_csv(output/'skip_comparison.csv')
        final = dict(models=reports, number_of_models=8, **provenance)
        write_json(output/'human_test_metrics.json', final)
        write_json(output/'status.json', dict(status='complete', completed=8, expected=8))
        return final
    except Exception as exc:
        write_json(output/'status.json', dict(status='failed', completed=len(reports), expected=8,
                                             error=f'{type(exc).__name__}: {exc}'))
        raise


def run_all(train_data, test_data, output, *, cache_medians=None, cache_scales=None,
            **training_options):
    """Train/freeze all eight models first, then evaluate each on held-out human labels."""
    test_data = Path(test_data).expanduser().resolve()
    if not test_data.exists():
        raise FileNotFoundError(f"Human test source does not exist: {test_data}")
    summary = run_experiment(train_data, output, **training_options)
    report = test_all_models(output, test_data, Path(output)/"human_test",
                           require_cuda=training_options.get("require_cuda", True),
                           cache_medians=cache_medians, cache_scales=cache_scales)
    return summary, report


def self_test():
    """Fast CPU fixtures only; creates no scientific results or persistent data."""
    import tempfile
    import unittest
    from unittest.mock import patch

    class Checks(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            torch.set_num_threads(1)

        def test_models_shapes_gradients_and_ignored_pixels(self):
            for use_mean in (False, True):
                for arm in model_arms(2, use_mean):
                    model = build_model(arm)
                    x = torch.randn(1, arm['input_channels'], 32, 32)
                    logits = model(x)
                    self.assertEqual(tuple(logits.shape), (1, 1, 32, 32))
                    valid = torch.ones_like(logits, dtype=torch.bool); valid[..., 0, :] = False
                    loss = masked_loss(logits, torch.zeros_like(logits), valid)
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()))
            for report in describe_grid():
                self.assertEqual(report['output_shape'], [1, 1, 4096, 384])
                L = report['levels']
                self.assertEqual(report['stages']['bottleneck'], [1, 8*2**L, 4096//2**L, 384//2**L])
            z = torch.tensor([1., 4.], requires_grad=True)
            masked_loss(z, torch.zeros(2), torch.tensor([True, False])).backward()
            self.assertEqual(float(z.grad[1]), 0.)
            valid = np.array([True, False])
            np.testing.assert_array_equal(histogram(np.array([.4,.9]), np.array([True,True]), valid),
                                          histogram(np.array([.4,.1]), np.array([True,False]), valid))
            with self.assertRaises(ValueError):
                EncoderDecoderLevelsCNN(5)(torch.randn(1, 1, 32, 48))

        def fixture(self, root):
            rows = []; rng = np.random.default_rng(42)
            for i, (split, family) in enumerate([('train','clean'), ('train','carrier'),
                                                ('validation','carrier'), ('test','human_boxes')]):
                power = rng.exponential(size=(32,32)).astype(np.float32)
                mask = np.zeros((32,32), dtype=bool); ignore = mask.copy(); ignore[0] = True
                if family != 'clean':
                    mask[5:9, 10:14] = True; power[mask] += 4
                row = dict(sample_id=f's{i}', background_id=f'original{i}', split=split, family=family)
                for name, arr in [('power',power), ('mask',mask), ('ignore',ignore), ('antenna_mean',power*.5+1)]:
                    np.save(root/f'{i}_{name}.npy', arr); row[name+'_path'] = f'{i}_{name}.npy'
                rows.append(row)
            manifest = root/'images.csv'; pd.DataFrame(rows).to_csv(manifest,index=False)
            return manifest

        def test_direct_native_packed_loading_and_good_antenna_mean(self):
            from types import SimpleNamespace
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                raw = np.zeros((32,3,32,2), dtype=np.uint8)
                raw[:,0,:,0]=2; raw[:,1,:,0]=6; raw[:,2,:,0]=200; raw[:,:,:,1]=90
                truth = np.zeros_like(raw, dtype=bool); truth[3,0,5,0]=True
                ignore = np.zeros_like(truth); ignore[0]=True
                np.save(root/'power.npy',raw)
                for name, arr in [('rfi_mask.npy',truth), ('ignore_mask.npy',ignore)]:
                    np.save(root/name,np.packbits(arr,axis=2))
                (root/'recording.json').write_text(json.dumps({'bad_antennas':[2]}))
                row=SimpleNamespace(recording_path=str(root), antenna=0, pol=0,
                                    sample_id='native', use_antenna_mean=True)
                power, mask, valid = read_arrays(row)
                np.testing.assert_array_equal(mask,truth[:,0,:,0])
                np.testing.assert_array_equal(valid,~ignore[:,0,:,0])
                features=power_features(row,power)
                np.testing.assert_array_equal(features[1],np.full((32,32),4))
                row.use_antenna_mean=False
                self.assertEqual(power_features(row,power).shape,(1,32,32))

        def test_cache_inverse_normalization_and_feed_mask(self):
            from types import SimpleNamespace
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                raw=np.stack([np.full((32,32),v,dtype=np.float32) for v in (4,8,12,16)])
                medians=[1,2,3,4]; scales=[2,3,4,5]
                encoded=((raw-np.asarray(medians)[:,None,None])/np.asarray(scales)[:,None,None]).astype(np.float32)
                np.save(root/'input.npy',encoded)
                truth=np.zeros((2,32,32),dtype=bool); truth[0,4:8,5:9]=True
                valid=np.zeros_like(truth);valid[0]=True
                np.savez(root/'mask.npz',target=np.packbits(truth,axis=-1),valid=np.packbits(valid,axis=-1))
                record=dict(key='human1',group='date1',block='original_human_block',event='event1',split='human_test',
                            input='input.npy',mask='mask.npz',input_sha256=file_hash(root/'input.npy'),
                            mask_sha256=file_hash(root/'mask.npz'))
                path=root/'protocol.json';write_json(path,dict(passed=True,records=[record]))
                with self.assertRaisesRegex(ValueError,'cache-medians'):
                    load_source(path,role='test')
                frame=load_source(path,role='test',antenna_mean=True,cache_medians=medians,cache_scales=scales)
                row=next(frame.itertuples());power,mask,scored=read_arrays(row)
                np.testing.assert_allclose(power,raw[0],atol=1e-6)
                np.testing.assert_allclose(power_features(row,power)[1],raw[2],atol=1e-6)
                np.testing.assert_array_equal(mask,truth[0]);np.testing.assert_array_equal(scored,valid[0])
                with self.assertRaisesRegex(ValueError,'No annotated'):
                    load_source(path,role='test',pol=1,cache_medians=medians,cache_scales=scales)
                np.save(root/'input.npy',encoded+1)
                with self.assertRaisesRegex(ValueError,'checksum'):
                    read_arrays(row)

        def test_normalization_and_declared_source_isolation(self):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); path=self.fixture(root)
                frame=load_source(path)
                development=frame[frame.split.isin(['train','validation'])]
                norm=fit_normalization(development)
                x,y,v=Images(development.iloc[:1],norm)[0]
                self.assertAlmostEqual(float(x[0][v[0]].mean()),0,places=5)
                for row in frame[frame.split!='train'].itertuples():
                    np.save(row.power_path,np.full((32,32),1e6,dtype=np.float32))
                self.assertEqual(norm,fit_normalization(development))
                duplicate=frame.iloc[:1].copy()
                with self.assertRaisesRegex(ValueError,'leakage'):
                    assert_isolated(frame,duplicate)
                second=load_source(path,antenna_mean=True)
                self.assertEqual(len(fit_normalization(second)['mean']),2)

        def test_combined_command_order_and_failure(self):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);human=root/'human.csv';human.touch()
                events=[]
                def train(*args, **kwargs):
                    events.append('train_and_freeze')
                    return pd.DataFrame({'arm':['winner']})
                def test(*args, **kwargs):
                    events.append('human_test')
                    self.assertEqual(args[2],root/'run/human_test')
                    return {'ap':.5}
                with patch(__name__+'.run_experiment',side_effect=train), patch(__name__+'.test_all_models',side_effect=test):
                    summary,report=run_all('injected',human,root/'run')
                self.assertEqual(events,['train_and_freeze','human_test'])
                self.assertEqual(report,{'ap':.5})
                with patch(__name__+'.run_experiment',side_effect=RuntimeError('training failed')), patch(__name__+'.test_all_models') as evaluate_test:
                    with self.assertRaisesRegex(RuntimeError,'training failed'):
                        run_all('injected',human,root/'run')
                    evaluate_test.assert_not_called()

        def test_grid_freezes_and_human_test_uses_saved_statistics(self):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); manifest=self.fixture(root)
                # Tests use miniature fixtures and a one-epoch cap, never the science protocol.
                import matplotlib.pyplot  # Load decorators before patching savefig.
                with patch('matplotlib.figure.Figure.savefig'):
                    summary=run_experiment(manifest,root/'run', epochs=1,min_epochs=2,
                                           profile_steps=0,require_cuda=False,expected_shape=(32,32))
                    self.assertEqual(len(summary),8)
                    self.assertEqual(summary.seed.nunique(),1)
                    self.assertEqual(set(summary.input_channels),{1})
                    self.assertFalse(summary.plateau_reached.any())
                    selected=json.loads((root/'run/selection.json').read_text())
                    saved=torch.load(root/'run'/selected['checkpoint'],weights_only=False)
                    model=build_model(saved['arm']); model.load_state_dict(saved['model'],strict=True)
                    reloaded=build_model(saved['arm']); reloaded.load_state_dict(saved['model'],strict=True)
                    x=torch.randn(1,1,32,32)
                    torch.testing.assert_close(model(x),reloaded(x),atol=0,rtol=0)
                    before=file_hash(root/'run/selection.json')
                    frozen_before=file_hash(root/'run/evaluation_models.json')
                    report=test_all_models(root/'run',manifest,root/'human',require_cuda=False)
                    self.assertEqual(report['number_of_models'],8)
                    self.assertEqual({r['arm'] for r in report['models']},set(summary.arm))
                    human_summary=pd.read_csv(root/'human/human_summary.csv')
                    self.assertEqual(len(human_summary),8)
                    self.assertEqual(len(pd.read_csv(root/'human/skip_comparison.csv')),4)
                    for result in report['models']:
                        original=next(r for r in summary.itertuples() if r.arm==result['arm'])
                        self.assertEqual(result['examples'],1)
                        self.assertEqual(result['frozen_cut_bin'],original.cut)
                        self.assertTrue((root/'human'/result['arm']/'human_test_metrics.json').is_file())
                    self.assertEqual(json.loads((root/'human/status.json').read_text())['completed'],8)
                    self.assertEqual(before,file_hash(root/'run/selection.json'))
                    self.assertEqual(frozen_before,file_hash(root/'run/evaluation_models.json'))
                with self.assertRaises(FileExistsError):
                    run_experiment(manifest,root/'run',require_cuda=False)
                # Human rows from the development source are explicitly rejected.
                data=pd.read_csv(manifest); data.loc[data.split=='test','background_id']='original0'
                data.to_csv(root/'leaky.csv',index=False)
                with self.assertRaisesRegex(ValueError,'leakage'):
                    test_all_models(root/'run',root/'leaky.csv',root/'leaky_test',require_cuda=False)
                frozen_path=root/'run/evaluation_models.json'
                frozen=json.loads(frozen_path.read_text())
                incomplete=dict(frozen,models=frozen['models'][:-1]);write_json(frozen_path,incomplete)
                with self.assertRaisesRegex(ValueError,'all eight'):
                    test_all_models(root/'run',manifest,root/'subset',require_cuda=False)
                write_json(frozen_path,frozen)
                checkpoint=root/'run'/frozen['models'][-1]['checkpoint']
                with checkpoint.open('ab') as stream:
                    stream.write(b'changed')
                with self.assertRaisesRegex(ValueError,'checkpoint differs'):
                    test_all_models(root/'run',manifest,root/'changed',require_cuda=False)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands=parser.add_subparsers(dest='command',required=True)
    training_arguments=argparse.ArgumentParser(add_help=False)
    training_arguments.add_argument('--train-data',type=Path,required=True,help='Native injected directory or image CSV')
    training_arguments.add_argument('--val-data',type=Path,help='Optional separate validation source; otherwise use train source splits')
    training_arguments.add_argument('--output',type=Path,required=True,help='New private experiment directory')
    training_arguments.add_argument('--pol',type=int,choices=[0,1],default=0,help='Native feed: 0=B, 1=A')
    training_arguments.add_argument('--antennas',type=int,nargs='+',help='Target retained-axis indices; default all good antennas')
    training_arguments.add_argument('--antenna-mean',action='store_true',help='Include same-feed antenna-mean input')
    training_arguments.add_argument('--seed',type=int,default=163)
    training_arguments.add_argument('--normalization',choices=['fixed-clean','per-image-robust'],default='fixed-clean')
    training_arguments.add_argument('--epochs',type=int,default=100)
    training_arguments.add_argument('--min-epochs',type=int,default=20)
    training_arguments.add_argument('--patience',type=int,default=10)
    training_arguments.add_argument('--min-delta',type=float,default=.001)
    training_arguments.add_argument('--lr',type=float,default=3e-4)
    training_arguments.add_argument('--target-fpr',type=float,default=.001)
    training_arguments.add_argument('--profile-steps',type=int,default=3)
    commands.add_parser('train',parents=[training_arguments],help='Train eight arms on injected train/validation only')
    combined=commands.add_parser('run',parents=[training_arguments],help='Train all eight models, then evaluate all eight on human labels')
    combined.add_argument('--test-data',type=Path,required=True,help='Human CSV or prepared cache protocol.json')
    combined.add_argument('--cache-medians',type=float,nargs=4,help='Original four medians if using normalized cache')
    combined.add_argument('--cache-scales',type=float,nargs=4,help='Original four scale denominators if using normalized cache')
    test=commands.add_parser('test',help='Evaluate all eight frozen checkpoints on human-labelled data')
    test.add_argument('--run',type=Path,required=True)
    test.add_argument('--test-data',type=Path,required=True,help='Human image CSV; see top-of-file schema')
    test.add_argument('--output',type=Path,required=True)
    test.add_argument('--cache-medians',type=float,nargs=4,help='Exact four feature medians used by cache preparation')
    test.add_argument('--cache-scales',type=float,nargs=4,help='Exact four denominators max(IQR/1.3489795003921634,1) used in cache')
    commands.add_parser('self-test',help='Run bundled CPU implementation checks, no real data needed')
    commands.add_parser('describe',help='Trace the eight full-image local-only architectures without GPU/data')
    args=parser.parse_args(argv)
    if args.command=='self-test':
        self_test()
    elif args.command=='describe':
        print(json.dumps(describe_grid(),indent=2))
    elif args.command=='run':
        options=vars(args);options.pop('command')
        summary,report=run_all(**options)
        print(summary.to_string(index=False))
        print(json.dumps(report,indent=2))
    elif args.command=='train':
        options=vars(args);options.pop('command')
        print(run_experiment(**options).to_string(index=False))
    elif args.command=='test':
        print(json.dumps(test_all_models(args.run,args.test_data,args.output,cache_medians=args.cache_medians,cache_scales=args.cache_scales),indent=2))


if __name__=='__main__':
    main()
