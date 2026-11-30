"""Reusable posthoc primitives for controlled injection reports.

The evaluation controller supplies frozen score stores, inputs and validation
selection gates. Data and score stores remain on the compute host.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys
import numpy as np
import torch
from cs163_rfi import exact_metrics


def require(condition,message):
    if not condition:raise ValueError(message)


def file_sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def load_pinned_backend(path,expected_sha):
    """Import a reviewed metric runtime only after its exact file SHA matches."""
    require(file_sha(path)==expected_sha,'Metric runtime SHA differs')
    name='controlled_posthoc_'+expected_sha
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path)
        require(spec is not None and spec.loader is not None,'Invalid metric module')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module
        spec.loader.exec_module(module)
    return sys.modules[name]


def family_dataset(arm,frames,normalization,flat_parameters):
    """Use the training loader unchanged; separate family manifest identities."""
    from cs163_rfi import controlled_injection as controlled
    from cs163_rfi import run_rfi_levels_experiment as levels
    if arm['family']=='encoder_levels':return levels.Images(frames['levels'],normalization)
    require(arm['family']=='full_resolution_convolutions','Unknown model family')
    return controlled.FlatImages(frames['flat'],flat_parameters)


def frozen_model(arm,state,device):
    """Caller verifies checkpoint SHA BEFORE deserialization; no factory clones."""
    from cs163_rfi import controlled_injection as controlled
    require(state['arm']==arm,'Checkpoint arm differs')
    controlled.seed(arm)
    model=controlled.build_model(arm).to(device)
    model.load_state_dict(state['model'],strict=True)
    require(all(value.dtype==torch.float32 for value in model.parameters()),'Non-FP32 weights')
    return model.eval()


@torch.inference_mode()
def collect_masked(model,dataset,offsets,truth,logits,device,probability=None):
    """One static eval pass; stores use the SAME family/cohort manifest order.

    Offsets/truth are caller-owned frozen memmaps. No pooling across ignored
    pixels; no transpose or sigmoid conversion of the primary score. Workspace
    is one image. Probability storage is optional for validation fidelity only.
    """
    offsets=np.asarray(offsets)
    require(len(offsets)==len(dataset)+1 and offsets[0]==0,'Wrong offset inventory')
    require(np.all(offsets[1:]>=offsets[:-1]),'Offsets not monotonic')
    require(len(truth)==len(logits)==int(offsets[-1]),'Store size mismatch')
    require(np.asarray(truth).dtype==np.bool_ and np.asarray(logits).dtype==np.float32,'Wrong store dtype')
    if probability is not None:require(len(probability)==len(truth) and probability.dtype==np.float32,'Probability store mismatch')
    histogram=np.zeros((2,65536),dtype=np.int64);model.eval()
    for index in range(len(dataset)):
        x,y,valid=dataset[index]
        require(y.ndim==3 and y.shape[0]==1 and tuple(valid.shape)==tuple(y.shape),'Mask geometry differs')
        require(tuple(x.shape[1:])==tuple(y.shape[1:]),'Input orientation differs')
        value=model(x[None].to(device))
        require(value.dtype==torch.float32 and tuple(value.shape)==(1,*y.shape),'Output dtype/shape differs')
        score=value[0,0].cpu().numpy();p=value.sigmoid()[0,0].cpu().numpy()
        target=y[0].numpy().astype(bool);keep=valid[0].numpy().astype(bool)
        require(np.isfinite(score).all(),'Nonfinite logits')
        lo,hi=int(offsets[index]),int(offsets[index+1])
        require(hi-lo==int(keep.sum()) and np.array_equal(truth[lo:hi],target[keep]),'Truth/offset alignment differs')
        logits[lo:hi]=score[keep]
        if probability is not None:probability[lo:hi]=p[keep]
        bins=np.floor(np.clip(p,0,1).astype(np.float64)*65535).astype(np.int64)
        histogram[0]+=np.bincount(bins[keep & target],minlength=65536)
        histogram[1]+=np.bincount(bins[keep & ~target],minlength=65536)
    require(int(histogram.sum())==len(truth),'Not every valid pixel was collected')
    return histogram


def streaming_ap(truth,scores,chunk_size=4_000_000,device='cpu',stream_class=None):
    """ALL-pixel exact unweighted AP; no full negative vector or N-element sort.

    Use the pinned native-tested StreamingAveragePrecision as stream_class in
    deployment. Positive scores occupy O(P), negative chunks O(chunk_size).
    """
    require(len(truth)==len(scores) and len(truth)>0 and chunk_size>0,'Invalid score store')
    require(np.asarray(truth).dtype==np.bool_,'Truth must be Boolean')
    cls=stream_class or exact_metrics.StreamingAveragePrecision
    def positives():
        for lo in range(0,len(truth),chunk_size):
            hi=min(lo+chunk_size,len(truth));yield np.asarray(scores[lo:hi])[truth[lo:hi]]
    state=cls.from_positive_chunks(positives(),device=device)
    for lo in range(0,len(truth),chunk_size):
        hi=min(lo+chunk_size,len(truth));state.update_negative(np.asarray(scores[lo:hi])[~truth[lo:hi]])
    require(state.positive_pixels+state.negative_pixels==len(truth),'Pixel coverage incomplete')
    return dict(pixel_ap=float(state.finalize().item()),valid_pixels=len(truth),positive_pixels=state.positive_pixels,all_pixels_processed=True)


def event_draws(group_pixels,seed=163,repeats=1000):
    counts=np.asarray(group_pixels)
    require(counts.ndim==1 and np.issubdtype(counts.dtype,np.integer) and (counts>=0).all(),'Invalid event support')
    nonempty=counts>0;n=int(nonempty.sum());require(n>0 and repeats>0,'No nonempty events')
    return np.random.default_rng(seed).multinomial(n,np.where(nonempty,1/n,0),size=repeats).astype(np.int64)


def event_intervals(stats_by_arm,points,group_pixels,group_positives,draws,*,backend=None,min_events=10,min_positive_events=2,min_finite=950):
    """Shared caller draws across arms; explicit all-pixel support counts.

    Do not infer nonempty events from threshold statistics: negative-only
    events below the smallest positive score can have zero threshold counts.
    """
    backend=backend or exact_metrics;pixels=np.asarray(group_pixels);positive=np.asarray(group_positives)
    require(pixels.shape==positive.shape and (positive>=0).all() and (positive<=pixels).all(),'Invalid positive event support')
    require(draws.ndim==2 and draws.shape[1]==len(pixels) and np.issubdtype(draws.dtype,np.integer) and (draws>=0).all(),'Invalid shared draws')
    n=int((pixels>0).sum());np_events=int((positive>0).sum())
    require((draws[:,pixels==0]==0).all() and (draws.sum(1)==n).all(),'Draws do not sample nonempty events')
    require(set(stats_by_arm)==set(points),'Missing point/arm')
    output={}
    for arm,stats in stats_by_arm.items():
        result=dict(pixel_ap=float(points[arm]),source_events=n,positive_events=np_events,requested_draws=len(draws),valid_bootstrap_draws=0,undefined_draws=None,low95=None,high95=None,point_reproduction_error=None,ci_limitation=None)
        require(stats.tp.shape[0]==len(pixels),'Group dimension differs')
        if int(positive.sum())>0:
            ones=torch.ones((1,len(pixels)),dtype=torch.int64,device=stats.tp.device)
            reproduced=float(backend.threshold_bootstrap(stats,ones,undefined_nan=True)[0].item())
            error=abs(reproduced-points[arm]);require(np.isfinite(error) and error<1e-12,'Exact grouped AP disagrees with point AP')
            result['point_reproduction_error']=error
        if n<min_events or np_events<min_positive_events:result['ci_limitation']='Insufficient nonempty or positive source events'
        else:
            weights=torch.as_tensor(draws,dtype=torch.int64,device=stats.tp.device)
            values=backend.threshold_bootstrap(stats,weights,undefined_nan=True).cpu().numpy()
            finite=values[np.isfinite(values)];result.update(valid_bootstrap_draws=len(finite),undefined_draws=len(draws)-len(finite))
            if len(finite)>=min_finite:result['low95'],result['high95']=(float(x) for x in np.quantile(finite,[.025,.975]))
            else:result['ci_limitation']='Too many undefined AP draws; interval suppressed'
        output[arm]=result
    return output


def validation_winners(rows,allowed_states=('best',)):
    """Exactly 11 arms/22 saved states; human/test fields never affect ranking.

    Original monitored best stays the default candidate state. A reviewed
    state policy may explicitly include last after the saved-state fidelity
    audit. This function returns proposals and never changes any checkpoint.
    """
    require(len(rows)==22 and len({(r['arm'],r['state']) for r in rows})==22,'Need all best/last records')
    by={}
    for row in rows:
        require(row['split']=='validation' and row['state'] in ('best','last'),'Non-validation state')
        require(np.isfinite(row['logit_ap']),'Nonfinite validation AP')
        by.setdefault(row['arm'],[]).append(row)
    require(len(by)==11 and all({r['state'] for r in pair}=={'best','last'} for pair in by.values()),'Missing saved state')
    require(set(allowed_states)<= {'best','last'} and len(allowed_states)>0,'Unreviewed state policy')
    eligible=[r for r in rows if r['state'] in allowed_states]
    families={'encoder_levels':8,'full_resolution_convolutions':3};winners={}
    for family,count in families.items():
        subset=[r for r in eligible if r['family']==family]
        require(len({r['arm'] for r in subset})==count,'Incomplete model family')
        def key(row):return (-row['logit_ap'],row['levels'] if family=='encoder_levels' else row['depth'],row['parameters'],row['arm'],0 if row['state']=='best' else 1)
        winners[family]=dict(min(subset,key=key))
    return dict(winners=winners,allowed_states=list(allowed_states),selection_metric='exact raw-logit injection-validation pixel AP',human_used_for_selection=False,proposal_only=True)


HUMAN_INPUT_KEYS={'run_config','evaluation_inventory','exact_validation_report','validation_selection','source_verification','source_overlap_receipt','human132_manifest','strict27_manifest','human_levels_preprocessing','human_flat_preprocessing','family_target_layouts'}
HUMAN_CODE_KEYS={'evaluation','controlled_controller','controlled_inputs','model_sources','point_ap','stream_ap','human_protocol','runtime_policy'}


def verify_human_gate(gate,inputs,codes,checkpoints):
    require(HUMAN_INPUT_KEYS<=set(inputs) and HUMAN_CODE_KEYS<=set(codes),'Incomplete human identity schema')
    require(gate.get('approved') is True,'Human evaluation approval missing')
    require(gate.get('input_hashes')==inputs,'Human inputs/validation selection changed')
    require(gate.get('code_hashes')==codes,'Scorer/factory/runtime code changed')
    require(gate.get('checkpoint_hashes')==checkpoints and len(checkpoints)==22,'All 22 best/last hashes must be frozen')
    require(all(isinstance(value,str) and len(value)==64 and set(value)<=set('0123456789abcdef') for value in checkpoints.values()),'Invalid checkpoint digest')
    require(gate.get('human_used_for_selection') is False,'Human-based selection forbidden')
    return True


def plan():
    return dict(validation=dict(models=11,saved_states=22,images_per_family=200,score='exact raw logits; exact probabilities + legacy histogram fidelity',human_access=False),train=dict(models=11,images_per_family=2000,score='all-pixel streaming raw-logit AP',human_access=False),freeze=dict(all_checkpoint_hashes=22,family_winners='one flat depth and one encoder configuration; validation only',requires_saved_state_review=True),human=dict(model_rule='eight encoders plus validation-selected flat depth plus new eight-layer flat reference; deduplicate if selected depth is eight',models=[9,10],cohorts=[132,27],queries=[54,60],weights_and_preprocessing_frozen=True,shared_seed=163,event_draws=1000,min_nonempty_events=10,min_positive_events=2,min_finite_draws=950,point_parity_checked_before_ci_support_guard=True,source_overlap_limitation_retained=True,requires_separate_evaluation_approval=True),injection_test=dict(model_rule='validation-selected flat depth plus new eight-layer flat reference; deduplicate if identical',models=[1,2],images_per_feed=200,feeds=['B','A'],target_rule='unchanged original physical targets in the twenty held-out injection recordings',human_selection=False))
