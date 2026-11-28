"""Frozen original-v1 GlobalCNN on all 132 human-labelled native real images.

No real-label training, normalization fitting, threshold tuning or resizing occurs.
The original synthetic X feed is not identified as either real receiver feed.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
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


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint','metadata','data','raw-root','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda');parser.add_argument('--include-all96',action='store_true',default=True,help='All96 is always the primary real-data context; matched10 is also reported.')
    args=parser.parse_args()
    run(args.checkpoint,args.metadata,args.data,args.raw_root,args.output,args.device,args.include_all96)
