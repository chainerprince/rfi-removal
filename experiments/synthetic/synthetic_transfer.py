"""Frozen original-v1 Global CNN transfer to injection-test and human-labelled images.

No real-label training, normalization fitting, threshold tuning or resizing occurs.
The original synthetic X feed is not identified as either real receiver feed.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from . import paths, global_cnn, context_models, models, transfer_evaluation, weak_data
from .injection_depth import histogram
from .real_scaling import sha256, write_json
from .transfer_evaluation import protocol_snapshot, raw_context, official_decoder_check, summarize

CHECKPOINT_SHA = 'cf2168d69d151845f0339c25498090e4b781a1f6464d2c9bea05a72f994523eb'
PROTOCOL_SHA = '4c270bb343c6d220404f6d5e439e3d8ac0d36d7d820fc420e82f20d4871bfb5a'
INJECTION_CATALOG_SHA = 'b5674c72be49897b0ad16cc108423e37e26e7125efc5687ddedb8efdb558240a'
NORMALIZATION = dict(local_mean=4.257218322753906, local_std=4.2564571117143295,
                     mean_mean=4.257218322753906, mean_std=1.3458008871206144)


def load_frozen(checkpoint, metadata, device='cpu'):
    """Strictly load the original bare state dictionary and its fixed statistics."""
    if sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Checkpoint fingerprint differs from the original synthetic GlobalCNN.')
    meta=json.loads(Path(metadata).read_text())
    if (meta['checkpoint_sha256'] != CHECKPOINT_SHA or meta['normalization'] != NORMALIZATION
        or meta['dataset'] != 'cs163-rfi-starter-v1.0' or meta['shape_per_recording'] != [4096,10,128,1]):
        raise ValueError('Original model provenance or fixed normalization differs.')
    model=global_cnn.GlobalCNN()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False),strict=True)
    if sum(p.numel() for p in model.parameters()) != 30604 or meta['parameters'] != 30604:
        raise ValueError('Original GlobalCNN parameter count differs.')
    return model.to(device).eval(),meta


def load_results(path=None):
    """Read a locally generated aggregate report, checking model and cohort identity."""
    file=Path(path) if path is not None else paths.RESULTS_DIR/'original_synthetic_transfer/transfer_summary.json'
    if file.is_dir(): file=file/'transfer_summary.json'
    result=json.loads(file.read_text())
    if (not result['passed'] or result['checkpoint_sha256'] != CHECKPOINT_SHA
        or result['protocol_sha256'] != PROTOCOL_SHA or result['normalization'] != NORMALIZATION
        or result['human_frames'] != 132 or result['labelled_images_per_feed'] != {'B':66,'A':66}
        or result['primary_context_antennas'] != 96
        or result['synthetic_reference']['validation_ap'] != 0.8136752436019359
        or result['synthetic_reference']['pixel_ap'] != 0.900366957839281):
        raise ValueError('Original synthetic transfer report failed identity/cohort checks.')
    for name in ['real_external','real_external_matched10_secondary']:
        arm=result[name]
        for key in ['positive_pixels','negative_pixels']:
            if sum(arm['per_feed'][p][key] for p in ['B','A']) != arm['pooled'][key]:
                raise ValueError('Per-feed and pooled populations differ.')
        for v in [*arm['per_feed'].values(),arm['pooled']]:
            if not np.isfinite(v['pixel_ap']) or not 0<=v['pixel_ap']<=1:
                raise ValueError('Invalid reported pixel AP.')
    return result


@torch.inference_mode()
def run(checkpoint,metadata,data,raw_root,output,device='cuda',include_all96=True):
    checkpoint,metadata,data,raw_root,output=map(Path,[checkpoint,metadata,data,raw_root,output])
    if not include_all96:raise ValueError('All96 context is the predeclared primary real condition.')
    if output.exists():raise FileExistsError('Use a new output folder; prior results are immutable.')
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    model,meta=load_frozen(checkpoint,metadata,device)
    protocol,snapshot=protocol_snapshot(data,expected_sha256=PROTOCOL_SHA)
    if snapshot['paired_inputs']!=132 or snapshot['labelled_feed_counts']!={'0':66,'1':66}:
        raise ValueError('Require the frozen 132-image,66/66-feed human cohort.')
    cache_inventory={}
    for item in protocol['human']:
        for name in ['power','mask','context']:
            file=data/item[name];digest=sha256(file)
            if digest!=protocol['cache_file_sha256'][item[name]]:
                raise ValueError('Frozen human cache differs.')
            cache_inventory[item[name]]=digest
    raw_inventory={}
    for item in protocol['human']:
        block=item['block']
        if block not in raw_inventory:
            digest=sha256(raw_root/(block+'.raw.npy'))
            if digest!=protocol['raw_file_sha256'][block]:
                raise ValueError('Raw voltage source differs from the human snapshot.')
            raw_inventory[block]=digest
    raw_stats={block:((raw_root/(block+'.raw.npy')).stat().st_size,
                      (raw_root/(block+'.raw.npy')).stat().st_mtime_ns) for block in raw_inventory}
    decoder=[official_decoder_check(raw_root/(item['block']+'.raw.npy'),item['antenna'])
             for item in [protocol['human'][0],protocol['human'][-1]]]
    for item in [protocol['human'][0],protocol['human'][-1]]:
        native=weak_data.antenna_mean(weak_data.raw_view(raw_root/(item['block']+'.raw.npy')))
        if not np.array_equal(native,np.load(data/item['context'],allow_pickle=False)):
            raise ValueError('Cached all96 mean differs from independent raw decoding.')
    sources={'synthetic_transfer.py':sha256(__file__),**{name:sha256(module.__file__) for name,module in [
        ('global_cnn.py',global_cnn),('context_models.py',context_models),('models.py',models),('transfer_evaluation.py',transfer_evaluation),('weak_data.py',weak_data)]}}
    output.mkdir(parents=True)
    write_json(output/'preflight.json',dict(passed=True,checkpoint_sha256=CHECKPOINT_SHA,
        metadata_sha256=sha256(metadata),protocol_sha256=PROTOCOL_SHA,
        cached_files_sha256=cache_inventory,raw_files_sha256=raw_inventory,decoder_checks=decoder,
        implementation_sha256=sources,runtime=dict(torch=torch.__version__,numpy=np.__version__,
            cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)))
    names=['real_external','real_external_matched10_secondary']
    hist={name:{p:np.zeros((2,65536),np.int64) for p in (0,1)} for name in names}
    counts={0:0,1:0}
    for i,item in enumerate(protocol['human']):
        local=np.load(data/item['power'],allow_pickle=False)
        if local.shape!=(2,4096,384):raise ValueError('Real input must retain native4096x384 resolution.')
        source=raw_root/(item['block']+'.raw.npy')
        if not np.array_equal(local,weak_data.local_power(weak_data.raw_view(source),item['antenna'])):
            raise ValueError('Raw and cached local power differ.')
        truth,valid=weak_data.unpack_masks(data/item['mask'])
        annotated={int(label['pol']) for label in item['labels']}
        secondary=np.load(data/item['context'],allow_pickle=False) if include_all96 else None
        for pol in (0,1):
            if pol not in annotated:
                if valid[pol].any():raise ValueError('Unannotated partner feed must not contribute labels.')
                continue
            counts[pol]+=1
            mean,_=raw_context(source,item['antenna'],pol,count=10)
            means={'real_external_matched10_secondary':mean,'real_external':secondary[pol]}
            for name,mean in means.items():
                x=global_cnn.make_global_features(local[pol],mean,NORMALIZATION)
                if x.shape!=(2,4096,384) or x.dtype!=np.float32 or not np.isfinite(x).all():
                    raise ValueError('Invalid fixed-normalized native input.')
                probability=model(torch.from_numpy(x[None]).to(device)).sigmoid()[0,0].cpu().numpy()
                if probability.shape!=(4096,384) or not np.isfinite(probability).all():
                    raise ValueError('Invalid native model output.')
                hist[name][pol]+=histogram(probability,truth[pol],valid[pol])
        print(f'Frozen original GlobalCNN: {i+1}/132 human frames scored.',flush=True)
    if counts!={0:66,1:66}:raise ValueError('Annotated feed populations differ.')
    for block,stats in raw_stats.items():
        file=raw_root/(block+'.raw.npy')
        if (file.stat().st_size,file.stat().st_mtime_ns)!=stats:raise ValueError('Raw input changed during inference.')
    if sha256(checkpoint)!=CHECKPOINT_SHA:raise ValueError('Checkpoint changed during inference.')
    result=dict(passed=True,checkpoint_sha256=CHECKPOINT_SHA,protocol_sha256=PROTOCOL_SHA,
        normalization=NORMALIZATION,human_frames=132,labelled_images_per_feed={'B':66,'A':66},
        training_dataset='cs163-rfi-starter-v1.0',training_feed='Synthetic single X feed; not identified as real B or A.',
        input_geometry=dict(synthetic=[4096,128],real=[4096,384],resizing=False),
        synthetic_reference=dict(pixel_ap=meta['test_ap'],validation_ap=meta['validation_ap'],
            provenance='Historical same-checkpoint original synthetic scores; no synthetic rescoring in this run.'),
        metric='Pooled native valid-pixel AP,65536 probability bins',
        selection='Frozen original synthetic model; no real-label training,selection or normalization fitting.',
        primary_context_antennas=96,
        context_policy='Primary all96 per the predeclared real-data protocol; deterministic10 including target is secondary because synthetic training used10.',
        label_caveat='Filled human boxes are a coarse proxy, unlike injected synthetic pixel truth; AP gap also changes label definition and prevalence.',
        implementation_sha256=sources,official_decoder_checked=True,
        preflight_sha256=sha256(output/'preflight.json'))
    for name in names:
        result[name]=dict(per_feed={('B','A')[p]:summarize(hist[name][p]) for p in (0,1)},
                          pooled=summarize(hist[name][0]+hist[name][1]))
    write_json(output/'transfer_summary.json',result)
    write_json(output/'complete.json',dict(passed=True,checkpoint_sha256=CHECKPOINT_SHA,
               summary_sha256=sha256(output/'transfer_summary.json'),preflight_sha256=sha256(output/'preflight.json')))
    load_results(output)
    return result


def injection_arrays(power, target, ignored, antenna, pol):
    """Read native [T,antenna,F,feed] arrays; only valid local pixels are scored."""
    power = np.asarray(power)
    if power.ndim != 4 or power.shape[-1] != 2 or power.shape[1] not in (10, 96):
        raise ValueError('Expected ten retained or 96 source antennas and two independent feeds.')
    if not isinstance(antenna, (int, np.integer)) or not 0 <= antenna < power.shape[1] or pol not in (0, 1):
        raise ValueError('Invalid retained antenna or polarization.')
    packed_shape = (power.shape[0], power.shape[1], (power.shape[2]+7)//8, 2)
    if any(v.shape != packed_shape or v.dtype != np.uint8 for v in (target, ignored)):
        raise ValueError('Invalid frequency-packed label/ignore geometry.')
    truth = np.unpackbits(target[:, antenna, :, pol], axis=1, count=power.shape[2]).astype(bool)
    valid = ~np.unpackbits(ignored[:, antenna, :, pol], axis=1, count=power.shape[2]).astype(bool)
    return power[:, antenna, :, pol].astype(np.float32), truth, valid


def controlled_injection_records(dataset, protocol_path):
    """Validate the full-array export and preserve the original physical targets.

    The generation receipt binds the protocol; every test payload is checked
    before inference. Target order follows the old retained axes, while context
    membership comes exclusively from the new recording's good source axes.
    """
    from .run_rfi_levels_experiment import native_index
    dataset, protocol_path = Path(dataset), Path(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    receipt = json.loads((protocol_path.parent/'verification.json').read_text())
    if (protocol.get('passed') is not True or receipt.get('passed') is not True
            or receipt.get('protocol_sha256') != sha256(protocol_path)
            or receipt.get('shape') != [4096,96,384,2]
            or receipt.get('recordings') != 240
            or receipt.get('all_original_targets_byte_exact') is not True
            or receipt.get('all_full_scene_metadata_parity') is not True
            or receipt.get('all_bad_catalog_indices_and_ignore_masks_equal') is not True):
        raise ValueError('Full-array generation receipt or protocol identity failed')
    if (receipt.get('preflight_sha256') != sha256(protocol_path.parent/'preflight.json')
            or protocol.get('preflight_sha256') != receipt['preflight_sha256']):
        raise ValueError('Full-array preflight identity failed')
    records = protocol['records']
    if ([r['recording'] for r in records] != [f'{i:05d}' for i in range(240)]
            or protocol.get('target_views_per_feed') != {'train':2000,'val':200,'test':200}):
        raise ValueError('Controlled recording or target population differs')
    # This metadata/header audit also rejects joint background/template leakage.
    frame = native_index(dataset, pol=0)
    indexed = {(int(row.recording_id), int(row.antenna)): row for row in frame.itertuples()}
    result = []
    for record in records:
        ident = int(record['recording'])
        expected_split = 'train' if ident < 200 else ('val' if ident < 220 else 'test')
        if (record['split'] != expected_split or record['seed'] != [163,ident]
                or record.get('byte_exact') is not True
                or record.get('full_scene_metadata_parity') is not True):
            raise ValueError('Controlled scene, split or parity differs')
        folder = dataset/'recordings'/record['recording']
        if sha256(folder/'recording.json') != record['new_metadata_sha256']:
            raise ValueError('Full-array metadata changed')
        metadata = json.loads((folder/'recording.json').read_text())
        good = [i for i in range(96) if i not in metadata['bad_antennas']]
        if (metadata['shape'] != [4096,96,384,2]
                or record['context_good_axes'] != good
                or sorted(record['bad_physical_axes']) != sorted(metadata['bad_antennas'])
                or metadata['antenna_index'] != list(range(96))):
            raise ValueError('Full-array context membership differs')
        mapping = record['physical_target_mapping']
        if (len(mapping) != 10 or [m['old_axis'] for m in mapping] != list(range(10))
                or len({m['new_axis'] for m in mapping}) != 10):
            raise ValueError('Original physical-target sequence differs')
        for item in mapping:
            axis = item['new_axis']
            if (axis not in good or metadata['antenna_index'][axis] != item['physical_antenna']
                    or (ident,axis) not in indexed):
                raise ValueError('Invalid physical target or bad-antenna target')
        if expected_split != 'test':
            continue
        for name in ('power.npy','rfi_mask.npy','ignore_mask.npy'):
            if sha256(folder/name) != record['array_sha256'][name]['new_sha256']:
                raise ValueError('Full-array test payload changed')
        result.append((folder, metadata, mapping, good))
    if len(result) != 20:
        raise ValueError('Require the original twenty test recordings')
    return result


@torch.inference_mode()
def run_injection_full_array(checkpoint, metadata, dataset, protocol, output, device='cuda'):
    """Same synthetic weights and local test targets; all-good 96-axis context.

    Exact pooled Pixel AP uses every valid raw-logit score. Probability
    histograms are retained solely to compare with the historical evaluator.
    """
    from types import SimpleNamespace
    from . import exact_metrics, run_rfi_levels_experiment, injection_depth, real_scaling
    checkpoint, metadata, dataset, protocol, output = map(
        Path, (checkpoint, metadata, dataset, protocol, output))
    if output.exists():
        raise FileExistsError('Use a new output folder; prior results are immutable.')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source_paths = [Path(__file__), *[Path(module.__file__) for module in
        (global_cnn,context_models,models,exact_metrics,run_rfi_levels_experiment,
         injection_depth,transfer_evaluation,real_scaling)]]
    source_hashes = {str(path):sha256(path) for path in source_paths}
    model, model_meta = load_frozen(checkpoint, metadata, device)
    kit = injection_depth.configure_kit()
    source_hashes.update({str(path):sha256(path) for path in
        (Path(kit.__file__),Path(inspect.getsourcefile(kit.load_sample)))})
    records = controlled_injection_records(dataset, protocol)
    bound = {str(p): sha256(p) for p in (checkpoint,metadata,protocol,
              protocol.parent/'verification.json',dataset/'dataset.csv')}
    output.mkdir(parents=True)
    negatives = output/'negative_scores'; negatives.mkdir()
    positive = {pol: [] for pol in (0,1)}
    negative_files = {pol: [] for pol in (0,1)}
    hist = {pol: np.zeros((2,65536),np.int64) for pol in (0,1)}
    populations = {pol: dict(total=0, ignored=0) for pol in (0,1)}
    for folder, info, mapping, good in records:
        power, target, ignored = [np.load(folder/name,mmap_mode='r',allow_pickle=False)
            for name in ('power.npy','rfi_mask.npy','ignore_mask.npy')]
        mean = np.zeros((power.shape[0],power.shape[2],2),np.float32)
        for axis in good:
            mean += power[:,axis]
        mean /= len(good)
        for item in mapping:
            axis = item['new_axis']
            for pol in (0,1):
                local, truth, valid = injection_arrays(power,target,ignored,axis,pol)
                official = injection_depth.read_arrays(SimpleNamespace(
                    dataset_root=str(dataset),recording_path=str(folder),
                    recording_id=int(folder.name),antenna=axis,pol=pol,
                    n_time=4096,sample_id=f'{folder.name}_a{axis}_p{pol}'))
                if any(not np.array_equal(a,b) for a,b in zip((local,truth,valid),official)):
                    raise ValueError('Full-array target differs from the official decoder')
                x = global_cnn.make_global_features(local,mean[:,:,pol],NORMALIZATION)
                logits = model(torch.from_numpy(x[None]).to(device))[0,0]
                scores = logits.cpu().numpy()
                if scores.shape != local.shape or not np.isfinite(scores).all():
                    raise ValueError('Invalid native model output')
                positive[pol].append(scores[truth & valid].copy())
                file = negatives/f'{folder.name}_old{item["old_axis"]:02d}_p{pol}.npy'
                np.save(file,scores[(~truth) & valid],allow_pickle=False)
                negative_files[pol].append(file)
                hist[pol] += histogram(logits.sigmoid().cpu().numpy(),truth,valid)
                populations[pol]['total'] += valid.size
                populations[pol]['ignored'] += int((~valid).sum())
        print(f'Full-array context: injection test recording {folder.name} scored.',flush=True)
    exact = {}
    for key, feeds in [('B',[0]),('A',[1]),('pooled',[0,1])]:
        accumulator = exact_metrics.StreamingAveragePrecision.from_positive_chunks(
            [part for pol in feeds for part in positive[pol]],device=device)
        for pol in feeds:
            for file in negative_files[pol]:
                accumulator.update_negative(np.load(file,mmap_mode='r',allow_pickle=False))
        exact[key] = dict(pixel_ap=float(accumulator.finalize().item()),
                          positive_pixels=accumulator.positive_pixels,
                          negative_pixels=accumulator.negative_pixels)
    for pol, name in enumerate(('B','A')):
        # Identical original local targets must preserve truth/ignore populations.
        if (exact[name]['positive_pixels'] != (1087134,1088542)[pol]
                or exact[name]['positive_pixels']+exact[name]['negative_pixels'] != 311009160
                or populations[pol] != dict(total=20*10*4096*384,ignored=3563640)):
            raise ValueError('Controlled original test-pixel population changed')
    if any(sha256(Path(path)) != digest for path,digest in bound.items()):
        raise ValueError('Frozen model, protocol or dataset catalog changed')
    if any(sha256(Path(path)) != digest for path,digest in source_hashes.items()):
        raise ValueError('Model, loader or metric implementation changed')
    # Recheck input payload hashes after the complete inference pass.
    controlled_injection_records(dataset,protocol)
    result = dict(passed=True,experiment='original_synthetic_to_injection_full_array_context',
        checkpoint_sha256=CHECKPOINT_SHA,normalization=NORMALIZATION,
        training_dataset='cs163-rfi-starter-v1.0',evaluated_split='test',
        recordings=20,images=400,images_per_feed={'B':200,'A':200},
        target_population='Frozen original ten physical antennas per recording',
        source_antennas=96,context_policy='All good source axes; exclude metadata bad_antennas',
        context_counts=[len(good) for _,_,_,good in records],native_shape=[4096,384],
        no_training=True,no_calibration=True,resizing=False,
        metric='Exact pooled Pixel AP from raw logits, all valid pixels',
        per_feed={name:exact[name] for name in ('B','A')},pooled=exact['pooled'],
        probability_histogram_comparison={**{name:summarize(hist[pol]) for pol,name in enumerate(('B','A'))},
                                          'pooled':summarize(hist[0]+hist[1])},
        synthetic_reference=dict(validation_ap=model_meta['validation_ap'],pixel_ap=model_meta['test_ap']),
        frozen_files_sha256=bound,implementation_sha256=source_hashes,
        runtime=dict(torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
                     cudnn=torch.backends.cudnn.version(),
                     device=torch.cuda.get_device_name() if str(device).startswith('cuda') else str(device)))
    np.savez_compressed(output/'injection_histograms.npz',B=hist[0],A=hist[1])
    write_json(output/'transfer_summary.json',result)
    write_json(output/'complete.json',dict(passed=True,summary_sha256=sha256(output/'transfer_summary.json')))
    return result


@torch.inference_mode()
def run_injection_test(checkpoint, metadata, dataset, output, device='cuda'):
    """Transfer the original single-X model to each feed of the injection test split.

    Preserve weights, fixed training normalization and native spatial resolution.
    The injected export contains ten retained antennas, so all ten form context.
    No validation/test-dependent fitting, threshold calibration or resizing occurs.
    """
    from types import SimpleNamespace
    from . import injection_depth
    checkpoint, metadata, dataset, output = map(Path, (checkpoint, metadata, dataset, output))
    if output.exists(): raise FileExistsError('Use a new output folder.')
    torch.set_num_threads(1); torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    model, meta = load_frozen(checkpoint, metadata, device)
    catalog = dataset/'dataset.csv'; catalog_sha = sha256(catalog)
    if catalog_sha != INJECTION_CATALOG_SHA: raise ValueError('Frozen injection catalog differs.')
    frame = injection_depth.native_index(dataset, pol=0)
    test = frame[frame.split == 'test'].copy()
    if set(test.recording_id) != set(range(220, 240)) or len(test) != 200:
        raise ValueError('Require the frozen 20-recording, ten-antenna injection test split.')
    if set(test.recording_id) & set(frame[frame.split != 'test'].recording_id):
        raise ValueError('Test recording leakage.')
    output.mkdir(parents=True)
    sources = {'synthetic_transfer.py': sha256(__file__), **{name: sha256(module.__file__) for name, module in (
        ('global_cnn.py', global_cnn), ('context_models.py', context_models),
        ('models.py', models), ('injection_depth.py', injection_depth))}}
    hist = {p: np.zeros((2, 65536), np.int64) for p in (0, 1)}
    images = []; inventory = {}; populations = {p: dict(total=0, ignored=0) for p in (0, 1)}
    for recording_id, group in test.groupby('recording_id', sort=True):
        folder = Path(group.iloc[0].recording_path)
        files = [folder/name for name in ('recording.json', 'power.npy', 'rfi_mask.npy', 'ignore_mask.npy')]
        for file in files: inventory[str(file.relative_to(dataset))] = sha256(file)
        info = json.loads(files[0].read_text())
        power, target, ignored = [np.load(file, mmap_mode='r', allow_pickle=False) for file in files[1:]]
        if power.shape != (4096, 10, 384, 2) or power.dtype != np.uint8 or info['bad_antennas']:
            raise ValueError('Require native 4096x384, ten retained good antennas and both feeds.')
        if set(group.antenna) != set(range(10)) or len(group) != 10:
            raise ValueError('Test antenna population differs.')
        mean = power.astype(np.float32).mean(axis=1, dtype=np.float32)
        for original in group.itertuples(index=False):
            for pol in (0, 1):
                local, truth, valid = injection_arrays(power, target, ignored, int(original.antenna), pol)
                row = dict(original._asdict(), pol=pol)
                official = injection_depth.read_arrays(SimpleNamespace(**row))
                if any(not np.array_equal(a, b) for a, b in zip((local, truth, valid), official)):
                    raise ValueError('Native power/truth/ignore differs from the official loader.')
                x = global_cnn.make_global_features(local, mean[:, :, pol], NORMALIZATION)
                if x.shape != (2, 4096, 384): raise ValueError('Feature dimensions changed.')
                probability = model(torch.from_numpy(x[None]).to(device)).sigmoid()[0, 0].cpu().numpy()
                if probability.shape != local.shape or not np.isfinite(probability).all():
                    raise ValueError('Invalid native output.')
                h = histogram(probability, truth, valid)
                if int(h.sum()) != int(valid.sum()): raise ValueError('Valid-pixel population differs.')
                hist[pol] += h; populations[pol]['total'] += valid.size
                populations[pol]['ignored'] += int((~valid).sum())
                images.append(dict(recording_id=int(recording_id), retained_antenna=int(original.antenna),
                    physical_antenna=info['antenna_index'][int(original.antenna)], feed=('B','A')[pol], **summarize(h)))
        print(f'Original synthetic Global CNN: injection test recording {len(images)//20}/20 scored.', flush=True)
    for relative, digest in inventory.items():
        if sha256(dataset/relative) != digest: raise ValueError('Injection source changed during evaluation.')
    if sha256(catalog) != catalog_sha or sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Dataset catalog or original checkpoint changed.')
    for pol in (0, 1):
        if sum(x['feed'] == ('B','A')[pol] for x in images) != 200:
            raise ValueError('Expected 200 images per feed.')
        if populations[pol]['total'] != 20*10*4096*384:
            raise ValueError('Incomplete test image population.')
        if int(hist[pol].sum()) != 311009160 or int(hist[pol][0].sum()) != (1087134, 1088542)[pol]:
            raise ValueError('Valid/truth populations differ from the independently audited frozen test set.')
        if populations[pol]['ignored'] != 3563640:
            raise ValueError('Ignored pixel population differs.')
    result = dict(passed=True, experiment='original_synthetic_to_injection_test',
        checkpoint_sha256=CHECKPOINT_SHA, metadata_sha256=sha256(metadata),
        training_dataset='cs163-rfi-starter-v1.0', target_dataset='injected-two-pol-joint-v2',
        evaluated_split='test', recordings=20, images=400, images_per_feed={'B':200,'A':200},
        normalization=NORMALIZATION, context_antennas=10, native_shape=[4096,384], resizing=False,
        no_training=True, no_calibration=True, catalog_sha256=catalog_sha,
        training_feed='Synthetic X; applied independently to real B and A, without identifying X as B/A.',
        synthetic_reference=dict(validation_ap=meta['validation_ap'], pixel_ap=meta['test_ap']),
        per_feed={('B','A')[p]: dict(**summarize(hist[p]), **populations[p]) for p in (0,1)},
        pooled=summarize(hist[0]+hist[1]), implementation_sha256=sources,
        source_files_sha256=inventory, images_detail=images,
        runtime=dict(torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                     cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name() if str(device).startswith('cuda') else str(device)))
    np.savez_compressed(output/'injection_histograms.npz', B=hist[0], A=hist[1])
    write_json(output/'transfer_summary.json', result)
    write_json(output/'complete.json', dict(passed=True, checkpoint_sha256=CHECKPOINT_SHA,
        summary_sha256=sha256(output/'transfer_summary.json'), histograms_sha256=sha256(output/'injection_histograms.npz')))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','metadata','data','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--raw-root',type=Path)
    parser.add_argument('--injection-test',action='store_true',help='Evaluate the injection test split using the original synthetic checkpoint.')
    parser.add_argument('--full-array-protocol',type=Path,help='Verified original-target/full96-context protocol for the corrected injection test.')
    parser.add_argument('--device',default='cuda');parser.add_argument('--include-all96',action='store_true',default=True,help='All96 is always the primary real-data context; matched10 is also reported.')
    args=parser.parse_args()
    if args.injection_test:
        if args.full_array_protocol:
            run_injection_full_array(args.checkpoint,args.metadata,args.data,
                                     args.full_array_protocol,args.output,args.device)
        else:
            run_injection_test(args.checkpoint,args.metadata,args.data,args.output,args.device)
    else:
        if args.full_array_protocol: parser.error('--full-array-protocol requires --injection-test.')
        if args.raw_root is None: parser.error('--raw-root is required for human transfer.')
        run(args.checkpoint,args.metadata,args.data,args.raw_root,args.output,args.device,args.include_all96)
