"""Audit native data, PNG orientation and automated boxes entirely on HPC.

This audits the supplied image-heuristic labels. Raw-byte alias exclusion between
training and human cohorts is checked separately during cache preparation.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

HUMAN_PROTOCOL_SHA = '4c270bb343c6d220404f6d5e439e3d8ac0d36d7d820fc420e82f20d4871bfb5a'
_GENERATOR = None


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def native_path(root, relative):
    """Accept only existing source files inside the provided kit."""
    root = Path(root).resolve(); file = (root / relative).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError('Source path must identify a file inside the kit.')
    return file


def validate_boxes(boxes, shape=(4096, 384)):
    """PIL-style coordinates include both endpoints, unlike the human-box rule."""
    for entry in boxes:
        if entry['type'] not in ('vertical', 'horizontal'):
            raise ValueError('Unknown automated box type.')
        box = entry['box']
        if len(box) != 4 or any(not isinstance(v, int) or isinstance(v, bool) for v in box):
            raise ValueError('Automatic boxes require four integer coordinates.')
        x0, y0, x1, y1 = box
        if not (0 <= x0 <= x1 < shape[0] and 0 <= y0 <= y1 < shape[1]):
            raise ValueError('Automatic box outside native geometry.')


def rendered_power(power, display):
    """Reconstruct the supplied render: time horizontal, native frequency order."""
    from matplotlib import colormaps
    lo, hi = display['lo'], display['hi']
    if not np.isfinite([lo, hi]).all() or hi < lo:
        raise ValueError('Invalid rendering limits.')
    scaled = np.clip((power.T - lo) / max(hi - lo, 1), 0, 1)
    return colormaps[display['cmap']](scaled, bytes=True)[..., :3]


def _initialize_generator(script):
    global _GENERATOR
    spec = importlib.util.spec_from_file_location('rfi_supplied_box_generator', script)
    _GENERATOR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_GENERATOR)


def _regenerate(job):
    source, destination = job
    name, boxes = _GENERATOR.annotate((str(source), str(destination)))
    Path(destination).unlink()  # The equality proof is enough; avoid duplicate PNG storage.
    return name, boxes


def official_checks(kit_root, frames):
    """Check first/last per feed using the supplied decoder, including array means."""
    from dsa110_rfi import domains
    from .weak_data import raw_view, local_power, antenna_mean
    records = []; channels = [0, 191, 383]
    for pol in (0, 1):
        selected = [f for f in frames if f['pol'] == pol]
        if not selected: raise ValueError('Need both polarizations in the supplied manifest.')
        for frame in (selected[0], selected[-1]):
            source = native_path(kit_root, frame['source'])
            raw = np.load(source, mmap_mode='r', allow_pickle=False)
            view = raw_view(source)
            voltage = domains.voltages(raw, channels=channels, device='cpu').numpy()
            reference = voltage.real**2 + voltage.imag**2
            if reference.shape != (4096, 96, len(channels), 2):
                raise ValueError('Unexpected official decoder axes.')
            local, mean = local_power(view, frame['antenna']), antenna_mean(view)
            for feed in (0, 1):
                if not np.array_equal(local[feed][:, channels], reference[:, frame['antenna'], :, feed]):
                    raise ValueError('Native local power differs from the official decoder.')
                if not np.array_equal(mean[feed][:, channels], reference[:, :, :, feed].mean(1)):
                    raise ValueError('All-96-antenna mean differs from the official decoder.')
            records.append(dict(frame_id=frame['id'], manifest_pol=pol,
                                both_feeds_exact=True, all96_exact=True))
    return records, digest(domains.__file__)


def audit(kit_root, human_data, output, *, workers=4, expected_frames=200, frames_root=None, annotation_root=None):
    """Write both audit reports to a new private output folder; never export data."""
    from .weak_data import raw_view, local_power
    kit_root, human_data, output = map(Path, (kit_root, human_data, output))
    if output.exists(): raise FileExistsError('Use a new private audit folder.')
    if workers < 1 or expected_frames < 1: raise ValueError('Positive worker/frame counts required.')
    frames_root = Path(frames_root) if frames_root is not None else kit_root / 'data/unlabelled-200-v2'
    annotation_root = Path(annotation_root) if annotation_root is not None else kit_root / 'data/python-annotated-200'
    manifest_file = frames_root / 'manifest.json'
    boxes_file = annotation_root / 'boxes.json'
    human_file = human_data / 'protocol_private.json'
    generator = kit_root / 'scripts/annotate_rfi-v1.py'
    frame_generator = kit_root / 'scripts/make_frames.py'
    source_files = [manifest_file, boxes_file, human_file, generator, frame_generator]
    hashes = [digest(p) for p in source_files]
    if hashes[2] != HUMAN_PROTOCOL_SHA: raise ValueError('Frozen human cohort differs.')
    manifest, boxes, human = [json.loads(p.read_text()) for p in source_files[:3]]
    frames = manifest['frames']
    if len(frames) != expected_frames or len({f['id'] for f in frames}) != expected_frames:
        raise ValueError('Supplied manifest has an unexpected frame count or duplicate IDs.')
    if set(boxes) != {f"{f['id']:04d}.png" for f in frames}:
        raise ValueError('Automated boxes do not cover the source manifest exactly.')
    human_blocks = {f['block'] for f in human['human']}
    human_events = {f['event'] for f in human['human']}
    human_frames = {(f['block'], f['antenna'], int(label['pol']))
                    for f in human['human'] for label in f['labels']}
    if len(human_frames) != 132: raise ValueError('Require the frozen 132 human frames.')
    retained = [f for f in frames if f['block_id'] not in human_blocks]
    overlap = {(f['block_id'], f['antenna'], f['pol']) for f in frames} & human_frames
    if overlap: raise ValueError('AI manifest contains exact human evaluation frames.')
    output.mkdir(parents=True); start = time.monotonic()
    _initialize_generator(str(generator))
    report = dict(passed=False, **dict(zip(('manifest_sha256', 'boxes_sha256',
        'human_protocol_sha256', 'generator_sha256', 'frame_generator_sha256'), hashes)),
        frames=len(frames), retained_frames=len(retained),
        retained_feed_counts=dict(Counter(f['pol'] for f in retained)),
        retained_events=len({f['block_id'].split('_')[0] for f in retained}),
        retained_dates=len({f['utc'][:10] for f in retained}),
        exact_human_frame_overlap=0, excluded_shared_blocks=len(frames)-len(retained),
        retained_shared_human_events=sum(f['block_id'].split('_')[0] in human_events for f in retained),
        empty_labels=sum(not values for values in boxes.values()),
        box_types=dict(Counter(b['type'] for values in boxes.values() for b in values)),
        label_source='Deterministic image heuristic on mean RGB channels; not LLM/native-power detection.',
        box_convention='Inclusive integer x=time, y=frequency; slices [x0:x1+1,y0:y1+1]. No frequency flip.',
        outside_boxes='Automated negative/weak label, not confirmed human clean.',
        power_sha256_convention='SHA256 of loaded native power array .tobytes(), not the .npy container.',
        raw_hash_alias_audit='Compare actual raw-array hashes for both cohorts during cache preparation; AI and historical human declared hashes use different container conventions.')
    for index, frame in enumerate(frames):
        name = f"{frame['id']:04d}.png"
        power = np.load(frames_root / 'power' / name.replace('.png', '.npy'), allow_pickle=False)
        if power.shape != (4096, 384) or power.dtype != np.uint8:
            raise ValueError('Unexpected native power shape or dtype.')
        if hashlib.sha256(power.tobytes()).hexdigest() != frame['power_sha256']:
            raise ValueError('Native power fingerprint differs.')
        image_file = native_path(kit_root, frame['image'])
        if digest(image_file) != frame['image_sha256']: raise ValueError('Source PNG fingerprint differs.')
        view = raw_view(native_path(kit_root, frame['source']))
        code = np.ascontiguousarray(view[:, frame['antenna'], :, :, frame['pol']]
                                   .transpose(0, 2, 1).reshape(4096, 384))
        if hashlib.sha256(code.tobytes()).hexdigest() != frame['selected_codes_sha256']:
            raise ValueError('Selected native voltage codes differ.')
        if not np.array_equal(power, local_power(view, frame['antenna'])[frame['pol']]):
            raise ValueError('Power is misaligned with its native feed/time/frequency coordinates.')
        with Image.open(image_file) as original:
            source = original.convert('RGB')
        if not np.array_equal(rendered_power(power, frame['display']), np.asarray(source)):
            raise ValueError('Source PNG differs from native power rendering or orientation.')
        validate_boxes(boxes[name]); drawn = source.copy(); painter = ImageDraw.Draw(drawn)
        for box in boxes[name]: painter.rectangle(box['box'], outline=_GENERATOR.RED, width=2)
        with Image.open(annotation_root / name) as annotated:
            if not np.array_equal(np.asarray(annotated.convert('RGB')), np.asarray(drawn)):
                raise ValueError('Annotated image does not match its supplied inclusive boxes.')
        if index % 20 == 0: print('Native power/render/overlay verified', index + 1, flush=True)
    decoder, decoder_sha = official_checks(kit_root, frames)
    regenerated_dir = output / 'regenerated'; regenerated_dir.mkdir()
    jobs = [(str(native_path(kit_root, f['image'])), str(regenerated_dir / f"{f['id']:04d}.png")) for f in frames]
    with multiprocessing.get_context('spawn').Pool(workers, initializer=_initialize_generator,
                                                   initargs=(str(generator),)) as pool:
        generated = {}
        for index, (name, values) in enumerate(pool.imap(_regenerate, jobs)):
            if values != boxes[name]: raise ValueError('Regenerated automated boxes differ.')
            generated[name] = values
            if index % 20 == 0: print('Automated labels reproduced', index + 1, flush=True)
    if generated != boxes: raise ValueError('Regenerated label coverage differs.')
    regenerated_dir.rmdir()
    if any(digest(p) != old for p, old in zip(source_files, hashes)):
        raise ValueError('Supplied source changed during auditing.')
    report.update(passed=True, all200_native_power_and_hashes_exact=True,
        all200_selected_voltage_codes_sha256_exact=True, all200_annotation_overlays_exact=True,
        all200_generator_reproduction_exact=True, human_protocol_expected_sha256_exact=True,
        official_decoder_checks=decoder, official_decoder_sha256=decoder_sha,
        seconds=time.monotonic()-start, audit_sha256=digest(__file__))
    render = dict(passed=True, frames=len(frames), all200_native_power_to_png_exact=True,
                  time_is_horizontal=True, frequency_order_preserved_no_flip=True, manifest_sha256=hashes[0])
    for name, value in [('verification.json', report), ('render_verification.json', render)]:
        (output / name).write_text(json.dumps(value, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit-root', type=Path, required=True)
    parser.add_argument('--human-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames-root', type=Path)
    parser.add_argument('--annotation-root', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    result = audit(args.kit_root, args.human_data, args.output, workers=args.workers, frames_root=args.frames_root, annotation_root=args.annotation_root)
    print('Audit complete:', result['frames'], 'frames; all native/render/label checks passed.', flush=True)
