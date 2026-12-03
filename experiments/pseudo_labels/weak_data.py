"""Freeze human box labels, date-disjoint splits and local/96-antenna-mean inputs."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import numpy as np
import torch
from torch.utils.data import Dataset
from . import paths
from .real_scaling import sha256, write_json

SEED = 163
SHAPE = (4096, 384)
FRACTIONS = np.array([0.60, 0.15, 0.25])
SPLITS = ("train", "val", "test")
_byte = np.arange(256, dtype=np.int16)
POWER = (((_byte & 15) + 8) % 16 - 8) ** 2 + (((_byte >> 4) + 8) % 16 - 8) ** 2
POWER = POWER.astype(np.uint8)


def rasterize(boxes, shape=SHAPE):
    """Box coordinates are x=time, y=channel; include pixel centres, upper bounds exclusive."""
    target = np.zeros(shape, bool)
    t, f = np.arange(shape[0]) + .5, np.arange(shape[1]) + .5
    for box in boxes:
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("Invalid annotation box.")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= shape[0] and 0 <= y0 < y1 <= shape[1]):
            raise ValueError("Annotation box lies outside the native image.")
        target |= ((t >= x0) & (t < x1))[:, None] & ((f >= y0) & (f < y1))[None, :]
    return target


def raw_view(path):
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    if raw.dtype != np.uint8 or raw.shape != (301989888,):
        raise ValueError("Expected a native 96-antenna, two-feed voltage block.")
    return raw.reshape(2048, 96, 384, 2, 2)


def local_power(view, antenna):
    """Two feeds in B/A order, shape (2,time,frequency), without averaging."""
    values = view[:, antenna].transpose(0, 2, 1, 3).reshape(2*len(view), view.shape[2], 2)
    return np.ascontiguousarray(POWER[values].transpose(2, 0, 1))


def antenna_mean(view):
    """Mean power over all 96 aligned antennas, independently for each feed."""
    assert view.shape[1] == 96 and view.shape[3:] == (2, 2)
    result = np.empty((2, 2*len(view), view.shape[2]), np.float32)
    for start in range(0, len(view), 128):
        stop = min(start + 128, len(view))
        total = POWER[view[start:stop]].sum(axis=1, dtype=np.uint32)
        mean = total.transpose(0, 2, 1, 3).reshape(2 * (stop-start), view.shape[2], 2)
        result[:, 2*start:2*stop] = mean.transpose(2, 0, 1).astype(np.float32) / np.float32(96)
    return result


def group_split(frames, seed=SEED, trials=3000):
    """Seeded group-stratification using only date, RFI/clean decision and feed identity."""
    groups = sorted({f['group'] for f in frames})
    if len(groups) < 6:
        raise ValueError("Too few observing dates for isolated train/validation/test splits.")
    features = np.zeros((len(groups), 7), int)
    for i, group in enumerate(groups):
        for frame in frames:
            if frame['group'] != group:
                continue
            p = frame['pol']; positive = frame['decision'] == 'rfi'
            features[i] += [1, positive, not positive, p == 0, p == 1,
                            positive and p == 0, positive and p == 1]
    target = FRACTIONS[:, None] * features.sum(0)
    rng = np.random.default_rng(seed); best = None; best_cost = np.inf
    for _ in range(trials):
        assignment = rng.choice(3, len(groups), p=FRACTIONS)
        counts = np.array([features[assignment == k].sum(0) for k in range(3)])
        if any(np.count_nonzero(assignment == k) < 2 for k in range(3)):
            continue
        if (counts[:, 1:3] < 3).any() or (counts[:, 5:7] < 1).any():
            continue
        cost = float(((counts-target)**2 / (target+1)).sum())
        if cost < best_cost:
            best_cost, best = cost, assignment.copy()
    if best is None:
        raise ValueError("Cannot stratify available labels without sharing observing dates.")
    return {g: SPLITS[int(k)] for g, k in zip(groups, best)}


def pair_key(block, antenna):
    return hashlib.sha256(f'{block}|{antenna}'.encode()).hexdigest()[:20]


def pack_masks(path, target, valid):
    np.savez_compressed(path, target=np.packbits(target, axis=-1), valid=np.packbits(valid, axis=-1))


def unpack_masks(path):
    with np.load(path, allow_pickle=False) as z:
        return tuple(np.unpackbits(z[k], axis=-1, count=384).astype(bool) for k in ['target', 'valid'])


def features(data, item):
    local = np.load(Path(data)/item['power'], allow_pickle=False).astype(np.float32)
    mean = np.load(Path(data)/item['context'], allow_pickle=False)
    x = np.concatenate([local, mean], axis=0)
    assert x.shape == (4, *SHAPE) and np.isfinite(x).all()
    return x


def fit_normalization(data, items):
    count = np.zeros(4, np.int64); sums = np.zeros(4); squares = np.zeros(4)
    for item in items:
        x = features(data, item); y, valid = unpack_masks(Path(data)/item['mask'])
        for c in range(4):
            v = x[c][valid[c % 2] & ~y[c % 2]].astype(np.float64)
            count[c] += len(v); sums[c] += v.sum(); squares[c] += (v*v).sum()
    assert (count > 0).all(), 'Each feed needs annotated training-background pixels.'
    mean = sums/count; std = np.sqrt(np.maximum(squares/count-mean*mean, 0))
    assert np.isfinite(std).all() and (std > 0).all()
    return {'mean': mean.tolist(), 'std': std.tolist(), 'negative_pixels': count.tolist()}


def assert_isolation(protocol):
    groups = {s: {v['group'] for v in protocol['human'] if v['split'] == s} for s in SPLITS}
    events = {s: {v['event'] for v in protocol['human'] if v['split'] == s} for s in SPLITS}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert not groups[a] & groups[b] and not events[a] & events[b]
    reserved = set(protocol['reserved_human_pairs'])
    candidates = protocol['candidates']
    assert len({v['key'] for v in candidates}) == len(candidates)
    assert all(v['key'] not in reserved and v['split'] == 'train' for v in candidates)
    assert all(v['group'] not in groups['val'] | groups['test'] for v in candidates)
    assert all(v['event'] not in events['val'] | events['test'] for v in candidates)


def prepare(annotation_root, unlabelled, data, output, *, rounds=3, add_per_round=100):
    """Snapshot labels and cache only selected power inputs; never modify the annotation service."""
    annotation_root, unlabelled, data, output = map(Path, [annotation_root, unlabelled, data, output])
    if (data/'protocol_private.json').exists():
        p = json.loads((data/'protocol_private.json').read_text()); assert_isolation(p)
        assert p['rounds'] == rounds and p['add_per_round'] == add_per_round
        return p
    assert unlabelled.name.startswith(('unlabelled-', 'unlabeled-'))
    assert data.resolve() != annotation_root.resolve() and annotation_root.resolve() not in data.resolve().parents
    assert data.resolve() != unlabelled.resolve() and unlabelled.resolve() not in data.resolve().parents
    assert data.resolve() not in annotation_root.resolve().parents and data.resolve() not in unlabelled.resolve().parents
    data.mkdir(parents=True, exist_ok=True); data.chmod(0o700); output.mkdir(parents=True, exist_ok=True)
    snapshot = data/'human_snapshot'; snapshot.mkdir(exist_ok=True)
    manifest = json.loads((annotation_root/'manifest.json').read_text())
    metadata = {int(v['id']): v for v in manifest['frames']}
    catalog_hash = sha256(unlabelled/'blocks.csv')
    catalog_rows = list(csv.DictReader((unlabelled/'blocks.csv').open()))
    rows = {r['id']: r for r in catalog_rows}
    assert len(rows) == len(catalog_rows), 'Duplicate raw block identifiers.'
    event_dates = {}
    for row in rows.values():
        date = row['utc'][:10]
        assert event_dates.setdefault(row['event'], date) == date
        assert int(row['n_antennas']) == 96
    with sqlite3.connect((annotation_root/'annotations.sqlite3').resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        completed = {int(i): json.loads(a) for i, a in db.execute("SELECT id,annotation FROM frames WHERE status='done'")}
    frames = []; annotation_hashes = {}; decisions = {}
    for id_, stored in sorted(completed.items()):
        file = annotation_root/'annotations'/f'{id_:04d}.json'
        payload = file.read_bytes(); a = json.loads(payload)
        if a != stored:
            raise ValueError('Human export differs from the database; resolve the review discrepancy first.')
        assert a['frame_id'] == id_ and a['width'] == 4096 and a['height'] == 384
        m = metadata[id_]; assert a['provenance'] == m and a['source_sha256'] == m['image_sha256']
        assert sha256(Path(m['image'])) == m['image_sha256']
        assert a['decision'] in ['rfi', 'clean', 'uncertain']
        box_mask=rasterize(a['boxes'])
        assert a['decision'] != 'clean' or not a['boxes']
        assert a['decision'] != 'rfi' or bool(a['boxes'])
        assert a['decision'] != 'rfi' or bool(box_mask.any())
        (snapshot/file.name).write_bytes(payload); annotation_hashes[str(id_)] = hashlib.sha256(payload).hexdigest()
        decisions[a['decision']] = decisions.get(a['decision'], 0) + 1
        if a['decision'] == 'uncertain':
            continue
        row = rows[m['block_id']]
        assert Path(m['source']).resolve() == (unlabelled/(m['block_id']+'.raw.npy')).resolve()
        frames.append(dict(id=id_, block=m['block_id'], antenna=int(m['antenna']), pol=int(m['pol']),
                           group=row['utc'][:10], event=row['event'], decision=a['decision'], boxes=a['boxes']))
    assignment = group_split(frames)
    pairs = {}
    for frame in frames:
        key = pair_key(frame['block'], frame['antenna'])
        item = pairs.setdefault(key, dict(key=key, block=frame['block'], antenna=frame['antenna'],
                    group=frame['group'], event=frame['event'], split=assignment[frame['group']], labels=[]))
        assert not any(v['pol'] == frame['pol'] for v in item['labels'])
        item['labels'].append(frame)
    human = [pairs[k] for k in sorted(pairs)]
    reserved = {pair_key(v['block_id'], int(v['antenna'])) for v in metadata.values()}
    pool = []
    for block, row in sorted(rows.items()):
        group = row['utc'][:10]
        if assignment.get(group, 'train') != 'train':
            continue
        for antenna in range(96):
            key = pair_key(block, antenna)
            if key not in reserved:
                pool.append(dict(key=key, block=block, antenna=antenna, group=group, event=row['event'], split='train'))
    amount = rounds * add_per_round
    if len(pool) < amount:raise ValueError('Insufficient isolated unlabelled pairs for the requested rounds.')
    order = np.random.default_rng(SEED+1).permutation(len(pool))[:amount]
    candidates = [pool[i] for i in order]
    items = human + candidates; by_block = {}
    for item in items:by_block.setdefault(item['block'], []).append(item)
    raw_inventory = {}; cache_inventory = {}
    for number, (block, block_items) in enumerate(sorted(by_block.items()), 1):
        file = unlabelled/(block+'.raw.npy'); before = file.stat(); raw_inventory[block] = sha256(file)
        view = raw_view(file)
        context = Path('cache')/hashlib.sha256(block.encode()).hexdigest()[:20]/'mean.npy'
        (data/context).parent.mkdir(parents=True, exist_ok=True)
        np.save(data/context, antenna_mean(view), allow_pickle=False)
        cache_inventory[str(context)] = sha256(data/context)
        for item in block_items:
            folder = Path('pairs')/item['key']; (data/folder).mkdir(parents=True, exist_ok=True)
            item['power'] = str(folder/'power.npy'); item['context'] = str(context)
            local = local_power(view, item['antenna']); np.save(data/item['power'], local, allow_pickle=False)
            cache_inventory[item['power']] = sha256(data/item['power'])
            if 'labels' in item:
                y = np.zeros((2, *SHAPE), bool); valid = y.copy()
                for f in item['labels']:
                    p = f['pol']; y[p] = rasterize(f['boxes']); valid[p] = True
                    cached = np.load(annotation_root/'power'/f"{f['id']:04d}.npy", allow_pickle=False)
                    assert np.array_equal(local[p], cached)
                    assert hashlib.sha256(local[p].tobytes()).hexdigest() == metadata[f['id']]['power_sha256']
                item['mask'] = str(folder/'human_masks.npz'); pack_masks(data/item['mask'], y, valid)
                cache_inventory[item['mask']] = sha256(data/item['mask'])
        after = file.stat(); assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        if number % 10 == 0:print(f'Cached {number}/{len(by_block)} native blocks.', flush=True)
    normalization = fit_normalization(data, [v for v in human if v['split'] == 'train'])
    assert sha256(unlabelled/'blocks.csv') == catalog_hash, 'Source catalog changed during preparation.'
    protocol = dict(version=1, seed=SEED, rounds=rounds, add_per_round=add_per_round, human=human,
                    candidates=candidates, reserved_human_pairs=sorted(reserved), normalization=normalization,
                    annotation_sha256=annotation_hashes, raw_file_sha256=raw_inventory,
                    cache_file_sha256=cache_inventory, raw_catalog_sha256=catalog_hash)
    assert_isolation(protocol)
    shutil.copyfile(annotation_root/'manifest.json', snapshot/'manifest.json')
    shutil.copyfile(unlabelled/'blocks.csv', data/'blocks.csv')
    write_json(data/'protocol_private.json', protocol)
    counts = {s: dict(paired_inputs=sum(v['split'] == s for v in human),
                       labelled_feeds=sum(len(v['labels']) for v in human if v['split'] == s),
                       dates=len({v['group'] for v in human if v['split'] == s}),
                       rfi_frames=sum(f['decision'] == 'rfi' for v in human if v['split'] == s for f in v['labels'])) for s in SPLITS}
    write_json(output/'data_protocol.json', dict(seed=SEED, split_counts=counts, decisions=decisions,
        candidate_pairs=amount, excluded_reserved_pairs=len(reserved), input_channels=['local_B','local_A','mean96_B','mean96_A'],
        target='Local feed masks; only human-annotated feeds are valid. Filled-box pixel AP is a proxy.',
        annotation_assumption='Completed RFI/clean frames exhaustively boxed; uncertain frames excluded.',
        split='Seeded date-group stratification, targets 60/15/25; all held-out dates excluded from pseudo pool.',
        normalization=normalization, protocol_sha256=sha256(data/'protocol_private.json'),
        source_blocks_hashed=len(raw_inventory), cached_files_hashed=len(cache_inventory),
        human_snapshot='Private external data directory; live annotations are never modified.'))
    return protocol


class HumanDataset(Dataset):
    def __init__(self, data, protocol, split, *, allow_test=False):
        if split == 'test' and not allow_test:raise ValueError('Test access is allowed only in the final frozen evaluation.')
        self.data = Path(data); self.items = [v for v in protocol['human'] if v['split'] == split]
        self.mean = np.asarray(protocol['normalization']['mean'], np.float32)[:, None, None]
        self.std = np.asarray(protocol['normalization']['std'], np.float32)[:, None, None]

    def __len__(self):return len(self.items)

    def input(self, item):
        return torch.from_numpy((features(self.data, item)-self.mean)/self.std)

    def __getitem__(self, index):
        item = self.items[index]; y, valid = unpack_masks(self.data/item['mask'])
        return self.input(item), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(valid)
