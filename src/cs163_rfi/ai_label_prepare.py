"""Build a private native-resolution cache for the automated-label grid on HPC."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from . import ai_label_data, weak_data
from .ai_label_data import normalize_features, split_source_groups
from .real_scaling import sha256, write_json
from .transfer_evaluation import official_decoder_check

HUMAN_PROTOCOL_SHA = '4c270bb343c6d220404f6d5e439e3d8ac0d36d7d820fc420e82f20d4871bfb5a'
SHAPE = (4096, 384)


def automatic_mask(boxes, shape=SHAPE):
    """Rasterize the PNG detector's inclusive integer [x0,y0,x1,y1] boxes.

    x is native time and y is native frequency. Human-box coordinates use a
    different, pixel-centre/exclusive convention; never substitute this helper.
    """
    result = np.zeros(shape, bool)
    for entry in boxes:
        box = entry['box']
        if len(box) != 4 or any(not isinstance(x, int) or isinstance(x, bool) for x in box):
            raise ValueError('Automatic boxes require four integer coordinates.')
        x0, y0, x1, y1 = box
        if not (0 <= x0 <= x1 < shape[0] and 0 <= y0 <= y1 < shape[1]):
            raise ValueError('Automatic box outside native geometry.')
        result[x0:x1 + 1, y0:y1 + 1] = True
    return result


def save_record(output, row, features, target, valid):
    if features.shape != (4, *SHAPE) or target.shape != valid.shape or target.shape != (2, *SHAPE):
        raise ValueError('Native feature/target geometry mismatch.')
    if not valid.any() or (target & ~valid).any():
        raise ValueError('Invalid supervised pixel population.')
    key = row['key']; folder = output / 'records' / key; folder.mkdir(parents=True, exist_ok=True)
    normalized, statistics = normalize_features(features)
    input_file, mask_file = folder / 'input.npy', folder / 'mask.npz'
    with input_file.open('wb') as stream: np.save(stream, normalized, allow_pickle=False)
    weak_data.pack_masks(mask_file, target, valid)
    del normalized
    actual = np.load(input_file, mmap_mode='r', allow_pickle=False)
    y, v = weak_data.unpack_masks(mask_file)
    if actual.dtype != np.float32 or actual.shape != (4, *SHAPE):
        raise ValueError('Saved native input differs.')
    if not np.array_equal(y, target) or not np.array_equal(v, valid):
        raise ValueError('Packed mask round trip differs.')
    return dict(row, input=str(input_file.relative_to(output)), mask=str(mask_file.relative_to(output)),
                input_sha256=sha256(input_file), mask_sha256=sha256(mask_file), normalization=statistics,
                positive_pixels=[int((target[p] & valid[p]).sum()) for p in (0, 1)],
                valid_pixels=[int(valid[p].sum()) for p in (0, 1)])


def prepare(kit_root, human_data, output, *, frames_root=None, annotation_root=None, expected_retained=131):
    kit_root, human_data, output = map(Path, (kit_root, human_data, output))
    if output.exists(): raise FileExistsError('Use a new private cache folder.')
    frames_root = Path(frames_root) if frames_root is not None else kit_root / 'data/unlabelled-200-v2'
    annotation_root = Path(annotation_root) if annotation_root is not None else kit_root / 'data/python-annotated-200'
    manifest_file = frames_root / 'manifest.json'
    boxes_file = annotation_root / 'boxes.json'
    human_file = human_data / 'protocol_private.json'
    if sha256(human_file) != HUMAN_PROTOCOL_SHA: raise ValueError('Frozen human cohort differs.')
    source_files = [manifest_file, boxes_file, human_file,
                    kit_root / 'scripts/annotate_rfi-v1.py', kit_root / 'scripts/make_frames.py']
    source_hashes = {str(p): sha256(p) for p in source_files}
    audit_file = output.parent / 'audit/verification.json'
    render_file = output.parent / 'audit/render_verification.json'
    audit = json.loads(audit_file.read_text()); render = json.loads(render_file.read_text())
    expected_audit = dict(zip(('manifest_sha256', 'boxes_sha256', 'human_protocol_sha256',
                              'generator_sha256', 'frame_generator_sha256'), source_hashes.values()))
    if not audit.get('passed') or not render.get('passed'):
        raise ValueError('Complete native/label/PNG audit must pass before cache preparation.')
    if any(audit.get(k) != v for k, v in expected_audit.items()):
        raise ValueError('Audit source fingerprints differ from supplied data.')
    source_files += [audit_file, render_file]
    source_hashes = {str(p): sha256(p) for p in source_files}
    manifest = json.loads(manifest_file.read_text()); boxes = json.loads(boxes_file.read_text())
    human = json.loads(human_file.read_text()); frames = manifest['frames']
    if len(frames) != 200 or len({f['id'] for f in frames}) != 200:
        raise ValueError('Require the supplied 200 distinct automated-label frames.')
    if set(boxes) != {f"{f['id']:04d}.png" for f in frames}:
        raise ValueError('Automatic labels do not cover the frozen manifest exactly.')
    human_rows = human['human']; human_blocks = {r['block'] for r in human_rows}
    human_events = {r['event'] for r in human_rows}
    human_frames = {(r['block'], r['antenna'], label['pol']) for r in human_rows for label in r['labels']}
    if len(human_rows) != 132 or len(human_frames) != 132: raise ValueError('Require all 132 human frames.')
    retained = [f for f in frames if f['block_id'] not in human_blocks]
    if len(retained) != expected_retained or len({(f['block_id'], f['antenna'], f['pol']) for f in retained}) != expected_retained:
        raise ValueError('Retained block-disjoint paired input count differs from the declared cohort.')
    if {(f['block_id'], f['antenna'], f['pol']) for f in frames} & human_frames:
        raise ValueError('Unexpected exact AI/human frame overlap.')
    records = [dict(frame_id=f"ai_{f['id']:04d}", block=f['block_id'], source_group=f['utc'][:10]) for f in frames]
    split = split_source_groups(records, reserved_blocks=human_blocks)
    output.mkdir(parents=True)
    write_json(output / 'preparing.json', dict(source_hashes=source_hashes, split=split))
    raw_root = kit_root / 'data/unlabelled-v1'
    declared = {}
    for f in retained:
        key = f['block_id']; digest = f['source_raw_bytes_sha256_declared']
        if key in declared and declared[key] != digest: raise ValueError('Conflicting source fingerprints.')
        declared[key] = digest
    for block in human_blocks:
        digest = human['raw_file_sha256'][block]
        declared[block] = digest
    raw_array_hashes = {}
    raw_stats = {}
    for i, (block, digest) in enumerate(sorted(declared.items())):
        file = raw_root / (block + '.raw.npy')
        raw = np.load(file, mmap_mode='r', allow_pickle=False)
        array_hash = hashlib.sha256(raw).hexdigest()
        # New AI manifests hash encoded voltage bytes; the frozen human
        # protocol instead hashes the complete .npy file including its header.
        actual = sha256(file) if block in human_blocks else array_hash
        if actual != digest: raise ValueError('Native source fingerprint differs.')
        raw_array_hashes[block] = array_hash
        stat = file.stat(); raw_stats[block] = (stat.st_size, stat.st_mtime_ns)
        if i % 20 == 0: print('Source hashes verified', i + 1, '/', len(declared), flush=True)
    if {raw_array_hashes[b] for b in human_blocks} & {raw_array_hashes[f['block_id']] for f in retained}:
        raise ValueError('AI source bytes duplicate a human block under another name.')
    decoder_checks = [official_decoder_check(raw_root / (f['block_id'] + '.raw.npy'), f['antenna'])
                      for f in (retained[0], retained[-1])]
    rows = []; means = {}; block_last = None; mean = None
    for i, f in enumerate(sorted(retained, key=lambda x: (x['block_id'], x['antenna']))):
        block = f['block_id']; view = weak_data.raw_view(raw_root / (block + '.raw.npy'))
        if block != block_last: mean = weak_data.antenna_mean(view); block_last = block
        local = weak_data.local_power(view, f['antenna'])
        power_file = frames_root / 'power' / f"{f['id']:04d}.npy"
        power = np.load(power_file, allow_pickle=False)
        if power.dtype != np.uint8 or power.shape != SHAPE or not np.array_equal(power, local[f['pol']]):
            raise ValueError('Automatic frame power/native feed or frequency order differs.')
        if hashlib.sha256(power.tobytes()).hexdigest() != f['power_sha256']:
            raise ValueError('Selected native power fingerprint differs.')
        target = np.zeros((2, *SHAPE), bool); valid = np.zeros_like(target)
        target[f['pol']] = automatic_mask(boxes[f"{f['id']:04d}.png"]); valid[f['pol']] = True
        key = f"ai_{f['id']:04d}"
        row = dict(key=key, split=split['assignments'][key], group=f['utc'][:10],
                   event=block.split('_')[0], block=block, antenna=f['antenna'], annotated_feeds=[f['pol']])
        rows.append(save_record(output, row, np.concatenate([local.astype(np.float32), mean]), target, valid))
        if i % 20 == 0: print('AI inputs cached', i + 1, '/', len(retained), flush=True)
    for i, item in enumerate(human_rows):
        for name in ('power', 'context', 'mask'):
            if sha256(human_data / item[name]) != human['cache_file_sha256'][item[name]]:
                raise ValueError('Frozen human cache differs.')
        view = weak_data.raw_view(raw_root / (item['block'] + '.raw.npy'))
        local = np.load(human_data / item['power'], allow_pickle=False)
        mean = np.load(human_data / item['context'], allow_pickle=False)
        if not np.array_equal(local, weak_data.local_power(view, item['antenna'])):
            raise ValueError('Frozen human local power differs from native decoding.')
        # Each human context block is decoded independently once, not trusted by path alone.
        if item['block'] not in means:
            if not np.array_equal(mean, weak_data.antenna_mean(view)):
                raise ValueError('Frozen human all-96 mean differs from native decoding.')
            means[item['block']] = True
        target, valid = weak_data.unpack_masks(human_data / item['mask'])
        row = dict(key='human_' + item['key'], split='human_test', group=item['group'],
                   event=item['event'], block=item['block'], antenna=item['antenna'],
                   annotated_feeds=[int(v['pol']) for v in item['labels']])
        rows.append(save_record(output, row, np.concatenate([local.astype(np.float32), mean]), target, valid))
        if i % 20 == 0: print('Human inputs cached', i + 1, '/', len(human_rows), flush=True)
    for block, before in raw_stats.items():
        stat = (raw_root / (block + '.raw.npy')).stat()
        if (stat.st_size, stat.st_mtime_ns) != before:
            raise ValueError('Raw source changed during preparation.')
    for p in source_files:
        if sha256(p) != source_hashes[str(p)]: raise ValueError('Source metadata changed during preparation.')
    for name in ('train', 'validation'):
        population = [r for r in rows if r['split'] == name]
        for feed in (0, 1):
            positives = sum(r['positive_pixels'][feed] for r in population)
            negatives = sum(r['valid_pixels'][feed] - r['positive_pixels'][feed] for r in population)
            if min(positives, negatives) <= 0: raise ValueError('Each AI split/feed needs positive and negative pixels.')
    protocol = dict(passed=True, version=1, records=rows, shape=[4, *SHAPE], context_antennas=96,
                    normalization='per_image_per_feature_channel_median_iqr', source_hashes=source_hashes,
                    implementation_sha256={n: sha256(p) for n, p in [('prepare', __file__),
                        ('normalization_split', ai_label_data.__file__), ('native_decoder', weak_data.__file__)]},
                    label_method='Deterministic vertical/horizontal heuristics on rendered RGB PNGs; inclusive boxes.',
                    outside_automatic_boxes='Treated as weak negatives, not independently confirmed clean.',
                    decoder_checks=decoder_checks, split=split,
                    human_frames=132, source_block_disjoint=True,
                    shared_human_source_event_ai_frames=sum(f['block_id'].split('_')[0] in human_events for f in retained),
                    source_event_disjoint_from_human=not any(f['block_id'].split('_')[0] in human_events for f in retained), raw_array_sha256=raw_array_hashes)
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'complete.json', dict(passed=True, protocol_sha256=sha256(output / 'protocol.json'),
               records=len(rows), ai_frames=len(retained), human_frames=132, split_counts=split['frame_counts']))
    print('Cache complete', dict(records=len(rows), split_counts=split['frame_counts']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit-root', type=Path, required=True)
    p.add_argument('--human-data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames-root', type=Path)
    p.add_argument('--annotation-root', type=Path)
    p.add_argument('--expected-retained', type=int, default=131)
    a = p.parse_args(); prepare(a.kit_root, a.human_data, a.output, frames_root=a.frames_root, annotation_root=a.annotation_root, expected_retained=a.expected_retained)
