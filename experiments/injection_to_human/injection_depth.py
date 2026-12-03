"""Controlled CNN depth experiment for native dsa110_rfi v2 injected recordings.

The companion notebook embeds this file. No synthetic data fallback is used.
"""
from pathlib import Path
import hashlib
import json
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score


class PlainCNN(nn.Module):
    """depth counts 3x3 convolutions; one additional 1x1 logit head."""
    def __init__(self, depth=2, width=16):
        super().__init__()
        if depth < 1 or width < 1:
            raise ValueError("Positive depth and width required")
        layers = []
        for i in range(depth):
            layers += [nn.Conv2d(1 if i == 0 else width, width, 3, padding=1),
                       nn.ReLU()]
        self.features = nn.Sequential(*layers)
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        return self.output(self.features(x))


class Week2CNN(nn.Module):
    """Week2 no-skip topology. Reference only until injection model is confirmed."""
    def __init__(self, base=8):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.ReLU())
        self.enc1 = block(1, base)
        self.enc2 = block(base, 2 * base)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = block(2 * base, 4 * base)
        self.up2 = nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2)
        self.dec2 = block(2 * base, 2 * base)
        self.up1 = nn.ConvTranspose2d(2 * base, base, 2, stride=2)
        self.dec1 = block(base, base)
        self.output = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        if x.shape[-2] % 4 or x.shape[-1] % 4:
            raise ValueError("Week2 reference requires dimensions divisible by four")
        z = self.bottleneck(self.pool(self.enc2(self.pool(self.enc1(x)))))
        return self.output(self.dec1(self.up1(self.dec2(self.up2(z)))))


def build_model(arm):
    return Week2CNN(arm.get("base", 8)) if arm["kind"] == "week2" else PlainCNN(
        arm["depth"], arm["width"])


def configure_kit(root=None):
    """Use the installed supplied v2 package; never modify import search paths."""
    import dsa110_rfi
    if root is not None:
        source = Path(root).expanduser().resolve() / "src"
        if not Path(dsa110_rfi.__file__).resolve().is_relative_to(source):
            raise RuntimeError("Install the requested v2 kit in the runtime before running")
    return dsa110_rfi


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
    rows, backgrounds, sources = [], {}, {}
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
        for event in meta["events"]:
            src = event.get("source", {})
            if isinstance(src, dict) and ("event" in src or "train_event" in src):
                identity = json.dumps(src, sort_keys=True)
                if sources.setdefault(identity, row.split) != row.split:
                    raise ValueError("RFI source example leakage across splits")
        if not np.isclose(meta["label_noise_fraction"], .01):
            raise ValueError("Expected v2 1% injected-power label rule")
        raw = np.load(folder / "power.npy", mmap_mode="r", allow_pickle=False)
        shape = raw.shape
        if raw.dtype != np.uint8 or len(shape) != 4 or shape[3] != 2 or min(shape) <= 0:
            raise ValueError("Expected uint8 power with time/antenna/channel/two-pol axes")
        if list(shape) != meta["shape"] or len(meta["antenna_index"]) != shape[1]:
            raise ValueError("Stored shape or antenna metadata mismatch")
        for name in ["rfi_mask.npy", "ignore_mask.npy"]:
            packed = np.load(folder / name, mmap_mode="r", allow_pickle=False)
            if packed.dtype != np.uint8 or packed.shape != (shape[0], shape[1], (shape[2] + 7) // 8, 2):
                raise ValueError(f"Invalid channel-packed {name}")
        bad = set(meta["bad_antennas"])  # These are retained-axis positions, not station IDs.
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
                             split="validation" if row.split == "val" else row.split,
                             native_split=row.split, family=row.rfi_type, pol=pol,
                             feed=("B", "A")[pol],
                             antenna=antenna, station_index=meta["antenna_index"][antenna],
                             n_time=shape[0], n_channels=shape[2],
                             bad_antennas_excluded=len(bad.intersection(selected)),
                             reference_power_ratio=getattr(row, "reference_power_ratio", np.nan),
                             subband=meta["subband"]))
    frame = pd.DataFrame(rows)
    if frame.empty or not {"train", "validation"} <= set(frame.split):
        raise ValueError("Need usable good-antenna train and val samples")
    return frame


def read_arrays(row):
    """Use the official v2 loader for native records; retain legacy 2D export support."""
    if hasattr(row, "recording_path"):
        sample = configure_kit().load_sample(row.dataset_root, int(row.recording_id),
                                            antenna=int(row.antenna), pol=int(row.pol),
                                            samples=int(row.n_time))
        if sample["bad_antenna"]:
            raise ValueError("Bad antenna unexpectedly reached injected-event training")
        power, truth, ignore = (sample[k] for k in ["power", "rfi_mask", "ignore_mask"])
    else:
        power = np.load(row.power_path, allow_pickle=False).astype(np.float32)
        truth = np.load(row.mask_path, allow_pickle=False)
        ignore = np.load(row.ignore_path, allow_pickle=False)
    if power.ndim != 2 or truth.shape != power.shape or ignore.shape != power.shape:
        raise ValueError(f"Expected aligned 2D arrays for {row.sample_id}")
    if not np.isin(truth, [0, 1]).all() or not np.isin(ignore, [0, 1]).all():
        raise ValueError("Masks must be unpacked binary arrays; do not pass packed bits")
    if not np.isfinite(power).all() or (power < 0).any():
        raise ValueError("Expected finite nonnegative original power")
    return power, truth.astype(bool), ~ignore.astype(bool)


def read_manifest(path):
    path = Path(path).expanduser().resolve()
    frame = pd.read_csv(path, dtype={"sample_id": str, "background_id": str})
    required = {"sample_id", "background_id", "split", "family", "power_path",
                "mask_path", "ignore_path"}
    if not required <= set(frame) or frame[list(required)].isna().any().any():
        raise ValueError(f"Manifest requires nonempty columns: {sorted(required)}")
    if not frame.sample_id.is_unique or not frame.power_path.is_unique:
        raise ValueError("Duplicate sample IDs or power paths")
    if not set(frame.split) <= {"train", "validation", "test"}:
        raise ValueError("Use train/validation/test split names")
    if not {"train", "validation"} <= set(frame.split):
        raise ValueError("Train and validation splits required")
    if (frame.groupby("background_id").split.nunique() != 1).any():
        raise ValueError("Background leakage across splits")
    # background_id identifies the source real block, shared by ALL its injections,
    # antennas, polarizations, and windows. Never substitute injection sample_id.
    for col in ["power_path", "mask_path", "ignore_path"]:
        frame[col] = frame[col].map(lambda p: str((path.parent / p).resolve()))
        if not frame[col].map(lambda p: Path(p).is_file()).all():
            raise FileNotFoundError(f"Missing file in {col}")
    if "bad_antenna" in frame:
        if not frame.bad_antenna.isin([0, 1]).all():
            raise ValueError("bad_antenna must be 0 or 1")
        frame = frame[frame.bad_antenna == 0].copy()
    if not {"train", "validation"} <= set(frame.split):
        raise ValueError("No usable train or validation samples after antenna exclusions")
    return frame


def fit_normalization(frame):
    clean = frame[(frame.split == "train") & (frame.family == "clean")]
    if clean.empty:
        raise ValueError("Need certified clean training rows with family='clean'")
    count, total, squares = 0, 0., 0.
    for row in clean.itertuples():
        power, truth, valid = read_arrays(row)
        if (truth & valid).any():
            raise ValueError("Clean normalization row contains positive truth")
        p = power[valid].astype(np.float64)
        count += p.size
        total += p.sum()
        squares += np.square(p).sum()
    if not count:
        raise ValueError("No certified clean pixels for normalization")
    mean = total / count
    std = float(np.sqrt(max(squares / count - mean**2, 0)))
    if std <= 0:
        raise ValueError("Zero clean training variance")
    return {"mean": mean, "std": std, "clean_pixel_count": count}


class Images(Dataset):
    def __init__(self, frame, norm):
        self.rows = list(frame.itertuples())
        self.norm = norm

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, y, v = read_arrays(self.rows[i])
        if not v.any():
            raise ValueError(f"No valid pixels in {self.rows[i].sample_id}")
        normalized = ((p - self.norm["mean"]) / self.norm["std"]).astype(np.float32)
        return (torch.from_numpy(normalized[None]),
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
    records = []
    worst = []
    for i, row in enumerate(dataset.rows):
        x, y, v = dataset[i]
        p = model(x[None].to(device)).sigmoid()[0, 0].cpu().numpy()
        truth, valid = y[0].numpy().astype(bool), v[0].numpy()
        h = histogram(p, truth, valid, bins)
        pooled += h
        family_hist.setdefault(row.family, np.zeros_like(h))[:] += h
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
              "family_ap": {k: histogram_ap(h) for k, h in family_hist.items()}}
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
            power = x[0].numpy() * norm["std"] + norm["mean"]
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


def run_grid(manifest, output, arms, seeds=(163, 164, 165), epochs=100,
             min_epochs=20, patience=10, min_delta=.001, lr=3e-4, target_fpr=.001,
             pol=0, antennas=None, kit_root=None):
    """Validation-only grid; output must be new. Each completed arm saves a checkpoint."""
    if epochs < 1 or min_epochs < 1 or patience < 1 or not arms or not seeds:
        raise ValueError("Positive epoch limits, nonempty arms and seeds required")
    native = Path(manifest).is_dir()
    if native:
        configure_kit(kit_root)
    frame = native_index(manifest, pol, antennas) if native else read_manifest(manifest)
    train = frame[frame.split == "train"]
    validation = frame[frame.split == "validation"]
    norm = fit_normalization(frame)
    out = Path(output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / "resolved_manifest.csv", index=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_catalog = Path(manifest) / "dataset.csv" if native else Path(manifest)
    config = dict(arms=arms, seeds=list(seeds), epochs=epochs, min_epochs=min_epochs,
                  patience=patience, min_delta=min_delta, lr=lr, target_fpr=target_fpr,
                  normalization=norm, device=str(device), torch_version=torch.__version__,
                  manifest_sha256=hashlib.sha256(input_catalog.read_bytes()).hexdigest(),
                  data_format="dsa110-v2-native" if native else "legacy-2d-export",
                  pol=pol if native else None, feed=("B", "A")[pol] if native else None,
                  retained_antennas=antennas,
                  bad_antenna_policy="exclude", power_transform="linear training-clean z-score",
                  calibration_population="all valid validation negatives", bins=65536)
    if native:
        kit = configure_kit()
        config["kit_source"] = str(Path(kit.__file__).resolve())
        digest = hashlib.sha256()
        for folder in sorted(frame.recording_path.unique()):
            digest.update(str(folder).encode())
            digest.update((Path(folder) / "recording.json").read_bytes())
        config["recording_metadata_sha256"] = digest.hexdigest()
    (out / "config.json").write_text(json.dumps(config, indent=2))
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
            trial.mkdir()
            best_ap, anchor, stale = -float("inf"), -float("inf"), 0
            history = []
            started = time.perf_counter()
            for epoch in range(1, epochs + 1):
                model.train()
                total_loss, pixels = 0., 0
                for x, y, v in loader:
                    x, y, v = x.to(device), y.to(device), v.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = masked_loss(model(x), y, v)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward(); optimizer.step()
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
                if epoch >= min_epochs and stale >= patience:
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
                           plateau_reached=epoch >= min_epochs and stale >= patience,
                           seconds=time.perf_counter() - started)
            checkpoint["cut"] = cut
            checkpoint["target_fpr"] = target_fpr
            checkpoint["calibration_population"] = config["calibration_population"]
            torch.save(checkpoint, trial / "best.pt")
            (trial / "metrics.json").write_text(json.dumps(metrics, indent=2))
            summary.append(metrics)
            pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    return pd.DataFrame(summary)
