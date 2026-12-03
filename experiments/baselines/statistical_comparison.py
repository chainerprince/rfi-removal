"""Compare frozen model scores and verified native statistical outputs.

Inputs are exported, aligned per-image NPZ files, not regenerated observations.
Each contains truth, valid, model_probability, sk_mask and bandpass_mask.
Continuous scores are not inferred from binary masks. Binary-score AP is
labelled separately; official continuous outputs require a verified adapter.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BINS = 65536
METHODS = ('sk', 'bandpass')


def inspect_saved_baselines(path):
    """Describe saved official outputs without assuming axis/score semantics."""
    path = Path(path)
    if not path.is_file():
        return dict(available=False, capability='missing', arrays={})
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: dict(shape=list(archive[name].shape), dtype=str(archive[name].dtype),
                    boolean=archive[name].dtype == bool) for name in archive.files}
    binary = all(item['boolean'] for item in arrays.values())
    return dict(available=True, capability='binary_only' if binary else 'nonbinary_requires_official_semantics', arrays=arrays)


def native_baseline_image(recording, *, antenna, pol, flagger, kit_provenance):
    """Adapt verified official v2 saved outputs for one retained antenna/feed.

    ``flagger`` must be the inspected ``dsa110_rfi.flagging.flag_rfi`` callable.
    Its block-to-native expansion is used directly, without guessing axes.
    Missing saved masks never trigger raw recomputation or data regeneration.
    Provenance must contain hashes of the inspected baseline/flagging sources.
    """
    if not kit_provenance or not all(kit_provenance.get(key) for key in
                                   ('baselines_sha256', 'flagging_sha256')):
        raise ValueError('Inspected official baseline/flagging source hashes required')
    metadata = recording.get('metadata', {})
    if metadata.get('version') != '2.0':
        raise ValueError('Only official native v2 recordings are supported')
    if not callable(flagger):
        raise ValueError('Official native flagger callable required')
    if 'baselines' not in recording:
        raise ValueError('No saved official baselines; verified regeneration is required separately')
    power = np.asarray(recording['power'])
    if power.ndim != 4 or not (0 <= antenna < power.shape[1] and 0 <= pol < power.shape[3]):
        raise ValueError('Invalid native antenna/polarization selection')
    arrays = {}
    for method in METHODS:
        if method not in recording['baselines']:
            raise ValueError(f'Official saved {method} mask is missing')
        stored = np.asarray(recording['baselines'][method])
        if stored.dtype != bool:
            raise ValueError(f'{method}: official masks must remain Boolean')
        flags = np.asarray(flagger(recording, method=method))
        if flags.dtype != bool or flags.shape != power.shape:
            raise ValueError('Official flagger output does not match native power geometry')
        arrays[method+'_mask'] = flags[:, antenna, :, pol]
    return dict(arrays=arrays, capability='binary_only', continuous_scores_available=False,
                kit_provenance=dict(kit_provenance), antenna=int(antenna), pol=int(pol))


def verify_regenerated_recording(recording, folder):
    """Require exact saved power/labels/ignore masks before accepting new flags.

    This does not run a generator. Its caller must preserve the original seed,
    generator arguments, retained-antenna count and background/catalog sources.
    Comparing power alone cannot verify the ground-truth alignment.
    """
    folder = Path(folder)
    original = json.loads((folder/'recording.json').read_text())
    metadata = recording['metadata']
    for key in ('version', 'background', 'generator', 'events', 'antenna_index',
                'dt_s', 'frequency_hz', 'label_noise_fraction'):
        if metadata.get(key) != original.get(key):
            raise ValueError(f'Regenerated metadata differs: {key}')
    power = np.load(folder/'power.npy', mmap_mode='r', allow_pickle=False)
    if not np.array_equal(recording['power'], power):
        raise ValueError('Regenerated power differs from frozen dataset')
    for key in ('rfi_mask', 'ignore_mask'):
        packed = np.load(folder/(key+'.npy'), mmap_mode='r', allow_pickle=False)
        saved = np.unpackbits(packed, axis=2, count=power.shape[2]).astype(bool)
        if not np.array_equal(recording[key], saved):
            raise ValueError(f'Regenerated {key} differs from frozen dataset')
    return dict(verified=True, exact_arrays=['power', 'rfi_mask', 'ignore_mask'],
                metadata_keys=['version', 'background', 'generator', 'events',
                    'antenna_index', 'dt_s', 'frequency_hz', 'label_noise_fraction'])


def histogram(probability, truth, valid):
    """Count valid positive/negative pixels at each quantized probability."""
    probability, truth, valid = map(np.asarray, (probability, truth, valid))
    if truth.dtype != bool or valid.dtype != bool or probability.shape != truth.shape or valid.shape != truth.shape:
        raise ValueError('Scores, Boolean truth and Boolean validity must share shape')
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError('Model probabilities must be finite and within [0, 1]')
    q = np.floor(probability.astype(np.float64) * (BINS - 1)).astype(np.int64)
    return np.stack([np.bincount(q[valid & truth], minlength=BINS),
                     np.bincount(q[valid & ~truth], minlength=BINS)])


def average_precision(counts):
    """Step-integrated AP with ties handled together, descending score."""
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[0] != 2 or np.any(counts < 0):
        raise ValueError('Expected nonnegative positive/negative score counts')
    positives = counts[0].sum()
    if positives == 0:
        return None
    tp = np.cumsum(counts[0, ::-1], dtype=np.float64)
    total = np.cumsum(counts[:, ::-1].sum(axis=0), dtype=np.float64)
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    return float(np.dot(counts[0, ::-1], precision) / positives)


def calibrate(validation_histogram, target_fpr):
    """Smallest score cutoff satisfying the validation negative-pixel budget."""
    if not 0 <= target_fpr <= 1:
        raise ValueError('target_fpr must be within [0, 1]')
    negatives = np.asarray(validation_histogram)[1]
    if negatives.sum() == 0:
        raise ValueError('Validation has no valid background pixels')
    tail = np.r_[np.cumsum(negatives[::-1], dtype=np.int64)[::-1], 0]
    return int(np.flatnonzero(tail / negatives.sum() <= target_fpr)[0])


def mask_counts(prediction, truth, valid):
    prediction, truth, valid = map(np.asarray, (prediction, truth, valid))
    if any(a.dtype != bool for a in (prediction, truth, valid)) or not prediction.shape == truth.shape == valid.shape:
        raise ValueError('Prediction/truth/validity must be aligned Boolean arrays')
    return np.array([np.count_nonzero(valid & prediction & truth),
                     np.count_nonzero(valid & prediction & ~truth),
                     np.count_nonzero(valid & ~prediction & truth),
                     np.count_nonzero(valid & ~prediction & ~truth)], dtype=np.int64)


def metrics(counts):
    tp, fp, fn, tn = map(int, counts)
    ratio = lambda a, b: float(a / b) if b else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), false_positive_rate=ratio(fp, fp+tn))


def binary_average_precision(counts):
    tp, fp, fn, tn = counts
    return average_precision(np.array([[fn, tp], [tn, fp]]))


def compare(manifest_path, output, target_fpr=.001):
    """Pool a frozen validation/test export; fail closed on missing evidence.

    Manifest: version=1, baseline_source='dsa110_rfi_native_v2',
    baseline_provenance (nonempty object describing verified generation),
    checkpoint_sha256, rows=[{path, split, feed, image_id}]. Splits are
    validation/test. Every NPZ uses exactly the same truth/validity for all
    methods. Exporters are responsible for mapping official outputs to pixels;
    this module never guesses axes, broadcasts masks, or generates scores.
    """
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('version') != 1 or manifest.get('baseline_source') != 'dsa110_rfi_native_v2':
        raise ValueError('Require a version-1 verified native-v2 export; v1 baselines are incompatible')
    if not manifest.get('baseline_provenance') or len(manifest.get('checkpoint_sha256', '')) != 64:
        raise ValueError('Baseline provenance and frozen checkpoint SHA256 are required')
    rows = manifest.get('rows', [])
    keys = [(r['feed'], r['image_id']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate image/feed, including possible split leakage')
    groups = {}
    for row in rows:
        split = row['split']
        if split not in ('validation', 'test'):
            raise ValueError('Exports must use validation or test splits')
        path = (manifest_path.parent / row['path']).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Missing aligned export: {path}; no synthetic fallback')
        group = groups.setdefault((row['feed'], split), dict(model=np.zeros((2, BINS), np.int64),
                  baselines={m: np.zeros(4, np.int64) for m in METHODS}, images=0))
        with np.load(path, allow_pickle=False) as data:
            required = {'truth', 'valid', 'model_probability', 'sk_mask', 'bandpass_mask'}
            if not required.issubset(data.files):
                raise ValueError(f'{path} missing {sorted(required-set(data.files))}; official saved masks required')
            truth, valid = data['truth'], data['valid']
            group['model'] += histogram(data['model_probability'], truth, valid)
            for method in METHODS:
                group['baselines'][method] += mask_counts(data[method+'_mask'], truth, valid)
            group['images'] += 1
    result = dict(checkpoint_sha256=manifest['checkpoint_sha256'],
        baseline_source=manifest['baseline_source'], baseline_provenance=manifest['baseline_provenance'],
        model_ap='pooled valid-pixel AP; probabilities floored into 65536 bins',
        baseline_capability='binary masks only; continuous AP unavailable',
        threshold_protocol='model cutoff calibrated on validation valid background pixels only',
        target_fpr=target_fpr, feeds={})
    for feed in sorted({key[0] for key in groups}):
        if (feed, 'validation') not in groups or (feed, 'test') not in groups:
            raise ValueError(f'{feed}: both validation and test are required')
        cut = calibrate(groups[feed, 'validation']['model'], target_fpr)
        summary = dict(model_cutoff_bin=cut, splits={})
        for split in ('validation', 'test'):
            g = groups[feed, split]; h = g['model']
            counts = [h[0, cut:].sum(), h[1, cut:].sum(), h[0, :cut].sum(), h[1, :cut].sum()]
            methods = dict(model=dict(pixel_ap=average_precision(h), **metrics(counts)))
            for method in METHODS:
                c = g['baselines'][method]
                if sum(c) != h.sum():
                    raise ValueError('Common validity pixel counts disagree')
                methods[method] = dict(binary_score_ap=binary_average_precision(c),
                    continuous_pixel_ap=None, **metrics(c))
            summary['splits'][split] = dict(images=g['images'], valid_pixels=int(h.sum()), methods=methods)
        result['feeds'][feed] = summary
    if not result['feeds']:
        raise ValueError('Empty manifest')
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temporary.replace(output)
    return result


def compare_prepared_histograms(histogram_manifest, model_histograms, baseline_report,
                                output, target_fpr=.001, baseline_root=None):
    """Join frozen per-image model histograms to verified native Boolean masks.

    Histogram manifest contains checkpoint_sha256 and rows with key, split,
    recording_id, recording_path, antenna and pol. NPZ keys select (2,65536)
    positive/negative model counts. All synthetic validation/test images must
    be present. Pixel class counts are cross-checked against frozen masks.
    Path-redacted preparation reports require an explicit baseline_root.
    The shared model cutoff uses B validation only; official baseline masks
    retain their deployed thresholds. Actual FPRs are reported, not matched.
    """
    import hashlib
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    manifest=json.loads(Path(histogram_manifest).read_text())
    prepared=json.loads(Path(baseline_report).read_text())
    if prepared.get('status')!='complete':
        raise ValueError('Native baseline preparation has not completed successfully')
    if len(manifest.get('checkpoint_sha256',''))!=64:
        raise ValueError('Frozen model checkpoint fingerprint required')
    provenance=prepared.get('provenance',{})
    if not provenance.get('baselines_sha256') or not provenance.get('flagging_sha256'):
        raise ValueError('Official native-kit source fingerprints missing')
    records={int(r['sample_id']):r for r in prepared['records']}
    groups={};identities=set();seen_keys=set();used=set();per_image=[]
    with np.load(model_histograms,allow_pickle=False) as archive:
        for row in manifest['rows']:
            record_id=int(row['recording_id']);antenna=int(row['antenna']);pol=int(row['pol'])
            identity=(record_id,antenna,pol)
            if identity in identities or row['key'] in seen_keys:
                raise ValueError('Duplicate model image identity or histogram key')
            identities.add(identity);seen_keys.add(row['key'])
            if pol not in (0,1):raise ValueError('Expected native B=0/A=1 feed')
            record=records.get(record_id)
            if not record or not record.get('verification',{}).get('verified'):
                raise ValueError('Missing verified native masks for model recording')
            split={'val':'validation','validation':'validation','test':'test'}.get(row['split'])
            if split is None or split != {'val':'validation','test':'test'}.get(record['split']):
                raise ValueError('Model and baseline splits disagree')
            folder=Path(row['recording_path'])
            if sha(folder/'recording.json')!=record['input_recording_metadata_sha256']:
                raise ValueError('Frozen recording metadata fingerprint differs')
            baseline=Path(record['output'])
            if not baseline.is_absolute():
                if baseline_root is None:
                    raise ValueError('Path-redacted baseline report requires --baseline-root')
                baseline=Path(baseline_root)/baseline
            if record_id not in used:
                if sha(baseline)!=record['output_sha256']:
                    raise ValueError('Prepared native mask fingerprint differs')
                used.add(record_id)
            h=archive[row['key']]
            if h.shape!=(2,BINS) or h.dtype.kind not in 'iu' or np.any(h<0):
                raise ValueError('Expected integer positive/negative model histogram')
            power=np.load(folder/'power.npy',mmap_mode='r',allow_pickle=False)
            if not (0<=antenna<power.shape[1]):raise ValueError('Invalid retained antenna index')
            def unpack(name):
                packed=np.load(folder/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                return np.unpackbits(packed[:,antenna,:,pol],axis=1,count=power.shape[2]).astype(bool)
            truth=unpack('rfi_mask');valid=~unpack('ignore_mask')
            expected=np.array([(truth&valid).sum(),((~truth)&valid).sum()])
            if not np.array_equal(h.sum(axis=1),expected):
                raise ValueError('Model and baselines do not share valid positive/negative pixels')
            g=groups.setdefault((pol,split),dict(model=np.zeros((2,BINS),np.int64),
                baselines={m:np.zeros(4,np.int64) for m in METHODS},images=0))
            g['model']+=h;g['images']+=1
            image=dict(recording_id=record_id,antenna=antenna,pol=pol,split=split,
                       positive_pixels=int(expected[0]),negative_pixels=int(expected[1]),baselines={})
            with np.load(baseline,allow_pickle=False) as saved:
                for method in METHODS:
                    block=saved[method]
                    if block.dtype!=bool or block.shape!=(power.shape[1],power.shape[2],power.shape[3]):
                        raise ValueError('Unexpected native compact baseline shape/dtype')
                    prediction=np.broadcast_to(block[antenna,:,pol],truth.shape)
                    counts=mask_counts(prediction,truth,valid)
                    g['baselines'][method]+=counts
                    image['baselines'][method]=metrics(counts)
            per_image.append(image)
        if set(archive.files)!=seen_keys:
            raise ValueError('Unreferenced model histograms; comparison selection must be explicit')
    expected_identities={(int(record['sample_id']),antenna,pol)
        for record in prepared['records'] for antenna in range(len(record['retained_antenna_index']))
        for pol in (0,1)}
    if identities!=expected_identities:
        raise ValueError('Model histogram coverage differs from all prepared validation/test antennas and both feeds')
    result=dict(checkpoint_sha256=manifest['checkpoint_sha256'],baseline_provenance=provenance,
        baseline_capability='binary_only',
        caveat='Binary-score AP of deployed masks is not continuous ranking AP; compare operating-point metrics separately.',
        target_fpr=target_fpr,threshold_protocol='One model cutoff from B-feed synthetic validation valid background pixels; frozen across feeds and test',
        histogram_manifest_sha256=sha(histogram_manifest),model_histograms_sha256=sha(model_histograms),
        baseline_report_sha256=sha(baseline_report),feeds={},images=per_image)
    if (0,'validation') not in groups:
        raise ValueError('B-feed validation histograms required for frozen shared cutoff')
    cut=calibrate(groups[0,'validation']['model'],target_fpr)
    for pol in sorted({p for p,_ in groups}):
        if (pol,'validation') not in groups or (pol,'test') not in groups:
            raise ValueError('Both validation and test model histograms required per feed')
        feed=dict(model_cutoff_bin=cut,cutoff_calibration_feed='B',splits={})
        for split in ('validation','test'):
            g=groups[pol,split];h=g['model']
            counts=[h[0,cut:].sum(),h[1,cut:].sum(),h[0,:cut].sum(),h[1,:cut].sum()]
            methods=dict(model=dict(pixel_ap=average_precision(h),**metrics(counts)))
            for method,c in g['baselines'].items():
                methods[method]=dict(binary_score_ap=binary_average_precision(c),continuous_pixel_ap=None,**metrics(c))
            feed['splits'][split]=dict(images=g['images'],methods=methods)
        result['feeds'][('B','A')[pol]]=feed
    pooled=dict(model_cutoff_bin=cut,cutoff_calibration_feed='B',splits={})
    for split in ('validation','test'):
        selected=[g for (p,s),g in groups.items() if s==split]
        h=sum((g['model'] for g in selected),np.zeros((2,BINS),np.int64))
        counts=[h[0,cut:].sum(),h[1,cut:].sum(),h[0,:cut].sum(),h[1,:cut].sum()]
        methods=dict(model=dict(pixel_ap=average_precision(h),**metrics(counts)))
        for method in METHODS:
            c=sum((g['baselines'][method] for g in selected),np.zeros(4,np.int64))
            methods[method]=dict(binary_score_ap=binary_average_precision(c),continuous_pixel_ap=None,**metrics(c))
        pooled['splits'][split]=dict(images=sum(g['images'] for g in selected),methods=methods)
    result['pooled']=pooled
    if not result['feeds']:raise ValueError('Empty model histogram manifest')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix(output.suffix+'.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temporary.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--manifest', type=Path)
    choice.add_argument('--histogram-manifest',type=Path)
    parser.add_argument('--model-histograms',type=Path)
    parser.add_argument('--baseline-report',type=Path)
    parser.add_argument('--baseline-root',type=Path,help='External masks directory for a path-redacted preparation report')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-fpr', type=float, default=.001)
    args = parser.parse_args()
    if args.histogram_manifest:
        if not args.model_histograms or not args.baseline_report:
            parser.error('--histogram-manifest requires --model-histograms and --baseline-report')
        compare_prepared_histograms(args.histogram_manifest,args.model_histograms,args.baseline_report,args.output,args.target_fpr,args.baseline_root)
    else:
        compare(args.manifest, args.output, args.target_fpr)


if __name__ == '__main__':
    main()
