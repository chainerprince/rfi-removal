"""Portable inference for the validation-selected real-data Global CNN."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .ai_label_data import normalize_features
from .capacity_models import CapacitySegmentationModel

CONFIG = dict(use_skips=False, base=16, convolutions_per_block=4)
SOURCE_SHA256 = 'c20291d30f6e45c018bd815471a6d8823be56973e1e2869296deb1bb5974f26b'
CUT_BIN = 2654
BINS = 65536


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint, device='cpu', *, require_original=True):
    """Load the small inference-only bundle, checking its adjacent manifest."""
    checkpoint = Path(checkpoint)
    manifest = json.loads(checkpoint.with_suffix('.json').read_text())
    if manifest['checkpoint_sha256'] != sha256(checkpoint):
        raise ValueError('Checkpoint checksum differs from its manifest.')
    if require_original and manifest['source_checkpoint_sha256'] != SOURCE_SHA256:
        raise ValueError('This is not the final real-data checkpoint.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['config'] != CONFIG or not 0 <= state['cut_bin'] <= BINS:
        raise ValueError('Invalid selected architecture or cutoff.')
    if require_original and state['cut_bin'] != CUT_BIN:
        raise ValueError('Final architecture or validation cutoff differs.')
    model = CapacitySegmentationModel(**CONFIG)
    model.load_state_dict(state['model'], strict=True)
    if sum(p.numel() for p in model.parameters()) != 242053:
        raise ValueError('Unexpected model parameter count.')
    model.cut_bin = int(state['cut_bin'])
    return model.to(device).eval(), manifest


def prepare_features(local_power, antenna_mean):
    """Raw power [B/A,T,F] -> normalized [local B,local A,mean B,mean A]."""
    local, mean = np.asarray(local_power), np.asarray(antenna_mean)
    if local.ndim != 3 or local.shape[0] != 2 or mean.shape != local.shape:
        raise ValueError('Require aligned [2,time,frequency] local and mean power.')
    if any(n < 4 or n % 4 for n in local.shape[1:]):
        raise ValueError('Native spatial dimensions must be positive multiples of four.')
    return normalize_features(np.concatenate([local, mean], axis=0))


def raw_features(path, antenna):
    """Decode the supplied 96-antenna packed-voltage block without resizing."""
    if not 0 <= antenna < 96:
        raise ValueError('Antenna must be in [0,95].')
    raw = np.load(path, mmap_mode='r', allow_pickle=False)
    if raw.dtype != np.uint8 or raw.shape != (301989888,):
        raise ValueError('Expected the supplied native packed uint8 voltage block.')
    view = raw.reshape(2048, 96, 384, 2, 2)
    codes = np.arange(256, dtype=np.int16)
    power = ((((codes & 15) + 8) % 16 - 8) ** 2
             + (((codes >> 4) + 8) % 16 - 8) ** 2).astype(np.uint8)
    local = np.empty((2, 4096, 384), np.float32)
    mean = np.empty_like(local)
    for start in range(0, 2048, 128):
        stop = min(start + 128, 2048)
        values = power[view[start:stop]]
        local[:, 2*start:2*stop] = values[:, antenna].transpose(0, 2, 1, 3).reshape(-1, 384, 2).transpose(2, 0, 1)
        mean[:, 2*start:2*stop] = (values.sum(axis=1, dtype=np.uint32)
            .transpose(0, 2, 1, 3).reshape(-1, 384, 2).transpose(2, 0, 1) / np.float32(96))
    return local, mean


@torch.inference_mode()
def predict(model, features, device='cpu'):
    """Return native [B/A,T,F] logits, probabilities and frozen binary masks."""
    x = np.asarray(features)
    if x.ndim != 3 or x.shape[0] != 4 or not np.isfinite(x).all():
        raise ValueError('Require finite normalized [4,time,frequency] features.')
    if any(n < 4 or n % 4 for n in x.shape[1:]):
        raise ValueError('Spatial dimensions must be multiples of four; do not resize.')
    logits = model(torch.from_numpy(x.astype(np.float32))[None].to(device))[0]
    if logits.shape != (2, *x.shape[1:]) or not torch.isfinite(logits).all():
        raise ValueError('Invalid model output.')
    probability = logits.sigmoid().cpu().numpy()
    bins = np.floor(probability.astype(np.float64) * (BINS-1)).astype(np.int64)
    return logits.cpu().numpy(), probability, bins >= getattr(model, "cut_bin", CUT_BIN)


def frame_digest(features, target, valid):
    """Container-independent fingerprint for native features and packed masks."""
    digest = hashlib.sha256(np.asarray(features, dtype='<f4').tobytes())
    for array in (target, valid):
        digest.update(np.packbits(array, axis=-1).tobytes())
    return digest.hexdigest()


def cohort_digest(entries):
    return hashlib.sha256(json.dumps(sorted(entries), separators=(',', ':')).encode()).hexdigest()
