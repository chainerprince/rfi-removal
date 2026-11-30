"""Static exact-AP orchestration for frozen controlled injection checkpoints.

Run on the compute host. This file remains outside the numerical source package.
No phase performs training or changes validation selection implicitly.
"""
from pathlib import Path
import argparse,fcntl,gc,hashlib,importlib.util,json,sys,time
import numpy as np
import pandas as pd
import torch
from cs163_rfi import controlled_injection as controlled,run_rfi_levels_experiment as levels
if not __debug__:raise RuntimeError('Evaluation requires non-optimized Python')

from cs163_rfi import exact_metrics
METRIC_PATH=Path(exact_metrics.__file__).resolve()
POINT_SHA=STREAM_SHA=hashlib.sha256(METRIC_PATH.read_bytes()).hexdigest()


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):return levels.file_hash(path)
def read(path):return json.loads(Path(path).read_text())
def write(path,value):levels.write_json(path,value)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def primitives(path):
    spec=importlib.util.spec_from_file_location('controlled_posthoc_primitives',path);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);return module


def metric_oracle(device='cuda',pixels=4096*384):
    """Native-sized synthetic score oracle; never reads observations or weights."""
    from sklearn.metrics import average_precision_score
    rng=np.random.default_rng(163);truth=rng.random(pixels)<.018
    require(truth.any() and (~truth).any(),'Oracle support is undefined')
    base=(rng.normal(size=pixels)+truth.astype(np.float32)).astype(np.float32)
    errors=[]
    for raw in [np.round(base,2).astype(np.float32),(-110+base).astype(np.float32)]:
        labels=torch.as_tensor(truth,device=device);score=torch.as_tensor(raw,device=device);probability=score.sigmoid()
        for value in [score,probability]:
            expected=float(average_precision_score(truth,value.cpu().numpy()));direct=float(exact_metrics.average_precision(exact_metrics.prepare_ap(value,labels)).item())
            stream=exact_metrics.StreamingAveragePrecision(value[labels],device=device)
            negatives=value[~labels]
            for start in range(0,len(negatives),65536):stream.update_negative(negatives[start:start+65536])
            streamed=float(stream.finalize().item());require(stream.positive_pixels+stream.negative_pixels==pixels,'Oracle did not cover all pixels')
            errors.extend([abs(direct-expected),abs(streamed-expected)])
        groups=torch.arange(pixels,device=device,dtype=torch.int64)%11;stats=exact_metrics.prepare_group_threshold_ap(score,labels,groups,11)
        draws=rng.multinomial(11,np.full(11,1/11),size=12).astype(np.int64)
        values=exact_metrics.threshold_bootstrap(stats,torch.as_tensor(draws,device=device),undefined_nan=True).cpu().numpy()
        for weights,actual in zip(draws,values):
            expected=average_precision_score(truth,raw,sample_weight=weights[np.arange(pixels)%11]);errors.append(abs(float(actual)-float(expected)))
        del score,labels,probability,stats,groups,negatives;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    require(max(errors)<1e-12,'Metric backend disagrees with sklearn')
    return dict(passed=True,fixtures=2,pixels_per_fixture=pixels,oracle_comparisons=len(errors),maximum_absolute_error=max(errors))


def metric_preflight(output,expected_metric_sha256):
    require(expected_metric_sha256==POINT_SHA,'Declared metric source SHA differs')
    require(torch.cuda.is_available(),'Native metric preflight requires a GPU allocation')
    require(not output.exists(),'Use a new metric receipt')
    controlled.seed();result=metric_oracle()
    result.update(expected_metric_sha256=expected_metric_sha256,metric_backend_sha256=POINT_SHA,evaluation_helper_sha256=sha(__file__),gpu_environment=controlled.gpu_environment(),environment=controlled.environment(),synthetic_only=True,observations_or_weights_loaded=False)
    write(output,result)


def configuration(root,output,primitive_path,point_path,stream_path,metric_receipt,expected_metric_sha256):
    require(expected_metric_sha256==POINT_SHA,'Declared metric source SHA differs')
    point_path=point_path or METRIC_PATH;stream_path=stream_path or METRIC_PATH
    require(Path(point_path).resolve()==METRIC_PATH and Path(stream_path).resolve()==METRIC_PATH,'Use the repository exact_metrics backend')
    native=read(metric_receipt);require(native['passed'] is True and native['metric_backend_sha256']==POINT_SHA and native['expected_metric_sha256']==expected_metric_sha256 and native['evaluation_helper_sha256']==sha(__file__) and native['environment']==controlled.environment() and native['pixels_per_fixture']==4096*384 and native['maximum_absolute_error']<1e-12,'Native metric parity receipt differs')
    config,frames,_=controlled.inputs(root);inventory=read(root/'evaluation_models.json')
    require(native['gpu_environment']==read(root/'native_preflight.json')['gpu_environment'],'Metric and model GPU/runtime profiles differ')
    require(len(inventory['models'])==11 and inventory['run_config_sha256']==sha(root/'run_config.json'),'Weights are not frozen')
    require(sha(point_path)==POINT_SHA and sha(stream_path)==STREAM_SHA,'Metric backend is not approved')
    require(not output.exists(),'Use a new evaluation namespace');output.mkdir(parents=True)
    snapshot={str(metric_receipt):sha(metric_receipt),str(root/'run_config.json'):sha(root/'run_config.json'),str(root/'evaluation_models.json'):sha(root/'evaluation_models.json')}
    for model in inventory['models']:
        for key in ['checkpoint','last_checkpoint']:
            path=root/model[key];expected=model[key+'_sha256'];require(sha(path)==expected,'Frozen checkpoint differs');snapshot[str(path)]=expected
        folder=root/model['checkpoint'];folder=folder.parent
        for path in [folder/'metrics.json',folder/'history.csv',folder.parent/'complete.json' if model['family']=='encoder_levels' else folder/'complete.json']:
            require(path.is_file(),'Authoritative monitor artifact missing');snapshot[str(path)]=sha(path)
        if model['family']=='encoder_levels':
            path=folder/'validation/score_histograms.npz';require(path.is_file(),'Authoritative histogram missing');snapshot[str(path)]=sha(path)
    preparation=read(Path(config['prepared'])/'preparation.json');data=Path(frames['levels'].dataset_root.iloc[0])
    metadata=next((base for base in [data,data.parent] if (base/'verification.json').is_file() and sha(base/'verification.json')==preparation['verification_sha256']),None)
    require(metadata is not None,'Generated verification artifact missing')
    for name in ['verification.json','target_context_protocol.json']:
        snapshot[str(metadata/name)]=sha(metadata/name)
    spec=dict(expected_metric_sha256=expected_metric_sha256,source_verification=str(metadata/'verification.json'),source_protocol=str(metadata/'target_context_protocol.json'),root=str(root),output=str(output),primitives=str(primitive_path),point_backend=str(point_path),stream_backend=str(stream_path),helper_sha256=sha(__file__),primitives_sha256=sha(primitive_path),point_sha256=POINT_SHA,stream_sha256=STREAM_SHA,snapshot=snapshot,controlled_sources=controlled.sources(),environment=controlled.environment(),train_images=2000,validation_images=200,validation_saved_states=22,
              human_scope='All8 encoder models plus validation-selected flat and new8-layer flat reference, deduplicated',injection_test_scope='Validation-selected flat and new8-layer flat reference, deduplicated',human_selection_allowed=False)
    write(output/'evaluation_config.json',spec)


def load(output):
    spec=read(output/'evaluation_config.json');require(spec['expected_metric_sha256']==POINT_SHA,'Declared metric source changed');require(spec['helper_sha256']==sha(__file__),'Evaluation source changed; use a new namespace')
    require(spec['primitives_sha256']==sha(spec['primitives']),'Primitive source changed')
    require(sha(spec['point_backend'])==spec['point_sha256'] and sha(spec['stream_backend'])==spec['stream_sha256'],'Metric source changed')
    for path,expected in spec['snapshot'].items():require(sha(path)==expected,'Frozen artifact changed')
    require(spec['controlled_sources']==controlled.sources() and spec['environment']==controlled.environment(),'Numerical sources/runtime changed')
    root=Path(spec['root']);config,frames,parameters=controlled.inputs(root);inventory=read(root/'evaluation_models.json');api=primitives(spec['primitives'])
    return spec,config,frames,parameters,inventory,api


def select_frame(frames,family,split):
    key='levels' if family=='encoder_levels' else 'flat';frame=frames[key];selected=frame[frame.split==split].copy()
    require(len(selected)==(2000 if split=='train' else 200),'Wrong complete cohort')
    require(set(selected.pol)=={0} and (selected.feed=='B').all(),'Wrong feed')
    return selected


def state_info(checkpoint,arm,config,state):
    if state=='best':
        require(checkpoint['arm']==arm,'Best arm identity differs')
        require(checkpoint.get('data_config',checkpoint.get('config'))==config,'Best recipe differs')
        if arm['family']=='encoder_levels':require(checkpoint['normalization']==config['normalization'] and checkpoint['seed']==163,'Best input/seed metadata differs')
        legacy=float(checkpoint['validation_ap'] if arm['family']=='encoder_levels' else checkpoint['validation']['ap'])
        return int(checkpoint['epoch']),legacy
    require(checkpoint['identity']['arm']==arm and checkpoint['identity']['config']==config,'Last recipe differs')
    if arm['family']=='encoder_levels':require(checkpoint['identity']['normalization']==config['normalization'] and checkpoint['identity']['seed']==163,'Last input/seed metadata differs')
    history=checkpoint['history'];require(len(history)==checkpoint['epoch'] and history[-1]['epoch']==checkpoint['epoch'],'Last history differs')
    return int(checkpoint['epoch']),float(history[-1]['validation_ap'])


def target_store(folder,frame):
    folder.mkdir(parents=True,exist_ok=True);frame_hash=hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    lengths=[];geometry=hashlib.sha256()
    for row in frame.itertuples():
        _,truth,valid=levels.read_arrays(row);require(truth.shape==valid.shape==(4096,384),'Native truth orientation differs')
        lengths.append(int(valid.sum()));geometry.update(np.asarray(valid.shape,dtype=np.int64).tobytes());geometry.update(np.packbits(valid.ravel()).tobytes())
    offsets=np.r_[0,np.cumsum(lengths,dtype=np.int64)];path=folder/'truth.npy';truth=np.lib.format.open_memmap(path,mode='w+',dtype=np.bool_,shape=(int(offsets[-1]),))
    for i,row in enumerate(frame.itertuples()):
        _,target,valid=levels.read_arrays(row);truth[offsets[i]:offsets[i+1]]=target[valid]
    truth.flush();require(int(truth.sum())>0,'Undefined AP: no positive pixels')
    identity=dict(manifest_sha256=frame_hash,truth_sha256=sha(path),valid_geometry_sha256=geometry.hexdigest(),images=len(frame),valid_pixels=len(truth),positive_pixels=int(truth.sum()))
    np.save(folder/'offsets.npy',offsets,allow_pickle=False);write(folder/'identity.json',identity)
    return truth,offsets,identity


def exact_point(api,backend,truth,score):
    labels=torch.as_tensor(np.asarray(truth),dtype=torch.bool,device='cuda');values=torch.as_tensor(np.asarray(score),dtype=torch.float32,device='cuda')
    prepared=backend.prepare_ap(values,labels);value=float(backend.average_precision(prepared).item())
    del prepared,labels,values;gc.collect();torch.cuda.empty_cache();return value


def score_saved_states(output,split):
    spec,config,frames,parameters,inventory,api=load(output);root=Path(spec['root']);phase=output/('training' if split=='train' else 'validation');phase.mkdir(exist_ok=True)
    lock=(phase/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    controlled.gate(root,'launch_gate.json');require(torch.cuda.is_available(),'Use a GPU allocation')
    point=api.load_pinned_backend(spec['point_backend'],POINT_SHA);stream=api.load_pinned_backend(spec['stream_backend'],STREAM_SHA)
    datasets={};stores={}
    for family in ['encoder_levels','full_resolution_convolutions']:
        frame=select_frame(frames,family,split)
        datasets[family]=api.family_dataset(dict(family=family),{'levels':frame,'flat':frame},config['normalization'],parameters)
        stores[family]=target_store(phase/'targets'/family,frame)
    reports=[]
    for entry in inventory['models']:
        arm=entry['model_config'];family=arm['family'];truth,offsets,target_identity=stores[family]
        for state in (['best'] if split=='train' else ['best','last']):
            path=root/entry['checkpoint' if state=='best' else 'last_checkpoint'];checkpoint_sha=entry['checkpoint_sha256' if state=='best' else 'last_checkpoint_sha256'];require(sha(path)==checkpoint_sha,'Checkpoint changed before inference')
            folder=phase/arm['name']/state;folder.mkdir(parents=True,exist_ok=True);report_path=folder/'report.json'
            identity=dict(evaluation_config_sha256=sha(output/'evaluation_config.json'),checkpoint_sha256=checkpoint_sha,target=target_identity,state=state,family=family,split=split)
            if report_path.exists():
                saved=read(report_path);require(saved['identity']==identity,'Saved score identity differs; use a new namespace')
                require(sha(folder/'logits.npy')==saved['logits_sha256'],'Saved logits changed')
                if split!='train':require(sha(folder/'probability.npy')==saved['probability_sha256'],'Saved probabilities changed')
                reports.append(saved);continue
            started=time.perf_counter();checkpoint=torch.load(path,map_location='cpu',weights_only=False);epoch,legacy_validation=state_info(checkpoint,arm,config,state)
            normalized=dict(checkpoint,arm=checkpoint['arm'] if state=='best' else checkpoint['identity']['arm']);model=api.frozen_model(arm,normalized,'cuda');parameters_count=sum(parameter.numel() for parameter in model.parameters())
            logits=np.lib.format.open_memmap(folder/'logits.npy',mode='w+',dtype=np.float32,shape=(len(truth),))
            probability=None if split=='train' else np.lib.format.open_memmap(folder/'probability.npy',mode='w+',dtype=np.float32,shape=(len(truth),))
            histogram=api.collect_masked(model,datasets[family],offsets,truth,logits,'cuda',probability);logits.flush()
            if probability is not None:probability.flush()
            legacy=levels.histogram_ap(histogram) if family=='encoder_levels' else controlled.real_scaling.average_precision(histogram[0],histogram[1])
            if split=='validation':expected=legacy_validation
            else:
                metrics=read(path.parent/'metrics.json');expected=metrics['train_ap'] if family=='encoder_levels' else metrics['train']['ap']
            require(abs(float(legacy)-float(expected))<1e-12,'Original monitor/static AP does not reproduce')
            full_histogram_equal=None
            if split=='validation' and state=='best' and family=='encoder_levels':
                with np.load(path.parent/'validation/score_histograms.npz',allow_pickle=False) as old:require(np.array_equal(histogram,old['pooled']),'Complete validation histogram differs')
                require(levels.calibrate(histogram,config['target_fpr'])==checkpoint['cut'],'Validation calibration differs');full_histogram_equal=True
            del model,checkpoint,normalized;torch.cuda.empty_cache()
            if split=='train':
                result=api.streaming_ap(truth,logits,device='cuda',stream_class=stream.StreamingAveragePrecision);exact=result['pixel_ap'];probability_ap=None
            else:exact=exact_point(api,point,truth,logits);probability_ap=exact_point(api,point,truth,probability)
            report=dict(arm=arm['name'],family=family,state=state,split=split,levels=arm.get('levels'),depth=arm.get('depth'),parameters=parameters_count,checkpoint_epoch=epoch,checkpoint_sha256=checkpoint_sha,
                        logit_ap=exact,probability_ap=probability_ap,histogram_ap=float(legacy),histogram_minus_logit=float(legacy)-exact,images=target_identity['images'],valid_pixels=len(truth),positive_pixels=target_identity['positive_pixels'],all_pixels_processed=True,legacy_ap_reproduced=True,full_histogram_equal=full_histogram_equal,identity=identity,logits_sha256=sha(folder/'logits.npy'),probability_sha256=None if probability is None else sha(folder/'probability.npy'),seconds=time.perf_counter()-started)
            write(report_path,report);reports.append(report);print(json.dumps({k:report[k] for k in ['arm','state','split','logit_ap','images','valid_pixels']}),flush=True)
            del logits,probability;gc.collect();torch.cuda.empty_cache()
    load(output)
    require(len(reports)==(11 if split=='train' else 22),'Incomplete exact evaluation')
    result=dict(models=reports,metric='Exact raw-logit Pixel AP',sources_and_checkpoints_unchanged=True,human_data_accessed=False)
    if split=='validation':result['selection_proposals']=api.validation_winners(reports)
    write(phase/'report.json',result)


def check_human_membership(frame,strict):
    require(len(frame)==132 and len(strict)==27 and frame.sample_id.is_unique and strict.sample_id.is_unique,'Human cohort identity differs')
    require(set(frame.columns)==set(strict.columns) and set(strict.sample_id)<=set(frame.sample_id),'Strict cohort is not a unique subset')
    required={'sample_id','event','pol','feed','power_path','power_sha256','mask_path','mask_sha256','antenna_mean_path','antenna_mean_sha256','linear_cache'}
    require(required<=set(frame),'Missing human source identities')
    require(frame[list(required)].notna().all().all() and strict[list(required)].notna().all().all(),'Missing human identity values')
    require(((frame.pol==0)&(frame.feed=='B') | (frame.pol==1)&(frame.feed=='A')).all(),'Human feed mapping differs')
    require(frame.pol.value_counts().to_dict()=={0:66,1:66},'Human feed cohort differs')
    require(strict.pol.value_counts().to_dict()=={1:14,0:13},'Strict feed cohort differs')
    indexed=frame.set_index('sample_id',drop=False)
    for item in strict.to_dict('records'):
        base=indexed.loc[item['sample_id']]
        for key,value in item.items():require((pd.isna(value) and pd.isna(base[key])) or value==base[key],'Strict source row differs: '+key)
    return set(strict.sample_id)


def human_assets(frame):
    assets={}
    for _,row in frame.iterrows():
        for column in ['power_path','mask_path','antenna_mean_path']:
            path=str(row[column]);expected=str(row[column.replace('_path','_sha256')]);require(path not in assets or assets[path]==expected,'Conflicting human source hashes');assets[path]=expected
    for path,expected in assets.items():require(sha(path)==expected,'Frozen human source checksum differs')
    return assets


def prepare_human_inputs(output,human132,strict27,old_overlap,context_transition):
    spec,config,_,_,_,_=load(output);folder=output/'human_inputs';require(not folder.exists(),'Use a new human-input namespace');folder.mkdir()
    frame=pd.read_csv(human132,dtype={'sample_id':str});strict=pd.read_csv(strict27,dtype={'sample_id':str});strict_ids=check_human_membership(frame,strict)
    overlap=read(old_overlap);require(overlap['manifests']=={'human132':sha(human132),'unseen_event27':sha(strict27)},'Historical cohort SHA differs')
    assets=human_assets(frame);frame['use_antenna_mean']=True
    level_locations=[];level_scales=[];flat_locations=[];flat_scales=[];signatures=[]
    for row in frame.itertuples():
        require(bool(row.linear_cache),'Expected original raw-linear human cache')
        raw=np.load(row.power_path,allow_pickle=False);context=np.load(row.antenna_mean_path,allow_pickle=False)
        require(raw.shape==context.shape==(2,4096,384) and raw.dtype==np.uint8 and context.dtype==np.float32,'Human source geometry/type differs')
        features=np.stack([raw[int(row.pol)].astype(np.float32),context[int(row.pol)]])
        require(np.isfinite(features).all() and (features>=0).all(),'Invalid human power')
        q=np.percentile(features,[25,50,75],axis=(1,2),method='linear');location=q[1];scale=np.maximum((q[2]-q[0])/1.3489795003921634,1.)
        level_locations.append(json.dumps(location.astype(np.float32).tolist()));level_scales.append(json.dumps(scale.astype(np.float32).tolist()))
        flat_locations.append(json.dumps(location.tolist()));flat_scales.append(json.dumps(scale.tolist()));signatures.append(levels.feature_source_signature(row))
    paths={};layouts={}
    for family,locations,scales in [('encoder_levels',level_locations,level_scales),('full_resolution_convolutions',flat_locations,flat_scales)]:
        destination=folder/family;destination.mkdir();prepared=frame.copy();prepared['normalization_location']=locations;prepared['normalization_scale']=scales;prepared['normalization_source_signature']=signatures
        subgroup=prepared.set_index('sample_id',drop=False).loc[strict.sample_id].reset_index(drop=True);check_human_membership(prepared,subgroup)
        prepared.to_csv(destination/'human132.csv',index=False);subgroup.to_csv(destination/'unseen_event27.csv',index=False)
        paths[family]={name:dict(path=str(destination/(name+'.csv')),sha256=sha(destination/(name+'.csv'))) for name in ['human132','unseen_event27']}
        layouts[family]=dict(primary_ids=prepared.sample_id.tolist(),strict_ids=subgroup.sample_id.tolist(),feed_map=dict(zip(prepared.sample_id,prepared.feed)),event_map=dict(zip(prepared.sample_id,prepared.event.astype(str))),shape=[4096,384],normalization=('Float32 stored parameters' if family=='encoder_levels' else 'Python scalar parameters applied to float32 features'))
    require(human_assets(frame)==assets,'Human sources changed during preparation')
    generated=read(spec['source_verification']);require(generated['all_full_scene_metadata_parity'] is True,'Source event identities changed')
    transition=read(context_transition);require({item['role'] for item in transition['matches']}=={'selected_flat','eight_layer_reference'} and all(item['context_count']==10 and item['human_count']==132 for item in transition['matches']),'Historical human context transition differs')
    overlap_receipt=dict(historical_overlap_sha256=sha(old_overlap),source_generation_verification_sha256=sha(spec['source_verification']),unchanged_injection_scenes_verified=True,context_transition_receipt_sha256=sha(context_transition),primary_benchmark='Historical shared-source132; eight exact template-block exposures',strict_definition=overlap['strict_definition'],strict_source_events=int(strict.event.nunique()),strict_A_events=int(strict[strict.feed=='A'].event.nunique()),strict_B_events=int(strict[strict.feed=='B'].event.nunique()))
    write(folder/'source_overlap.json',overlap_receipt);write(folder/'layouts.json',dict(manifests=paths,layouts=layouts))
    write(folder/'preparation.json',dict(passed=True,source_manifests={'human132':dict(path=str(human132),sha256=sha(human132)),'unseen_event27':dict(path=str(strict27),sha256=sha(strict27))},manifests=paths,assets=assets,old_overlap=dict(path=str(old_overlap),sha256=sha(old_overlap)),context_transition=dict(path=str(context_transition),sha256=sha(context_transition)),layouts_sha256=sha(folder/'layouts.json'),source_overlap_sha256=sha(folder/'source_overlap.json'),model_weights_loaded=False,labels_decoded=False,predictions_computed=False))
    load(output)


class HumanFlatImages(torch.utils.data.Dataset):
    def __init__(self,frame):self.rows=list(frame.itertuples())
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];require(levels.feature_source_signature(row)==row.normalization_source_signature,'Human input changed')
        local,truth,valid=levels.read_arrays(row);mean=levels.antenna_mean_power(row)
        location=json.loads(row.normalization_location);scale=json.loads(row.normalization_scale)
        features=np.stack([((local-float(location[0]))/float(scale[0])).astype(np.float32),((mean-float(location[1]))/float(scale[1])).astype(np.float32)])
        return torch.from_numpy(features),torch.from_numpy(truth.astype(np.float32)[None]),torch.from_numpy(valid[None])


def scoring_scope(inventory,selection):
    require(selection.get('approved') is True and selection.get('human_used_for_selection') is False,'Validation selection approval missing')
    require(selection.get('allowed_states')==['best'],'This study reports original saved-best states only')
    selected=selection['winners']['full_resolution_convolutions']['arm'];entries={item['arm']:item for item in inventory['models']}
    require(selected in entries and entries[selected]['family']=='full_resolution_convolutions','Selected flat model differs')
    reference=[item['arm'] for item in inventory['models'] if item['family']=='full_resolution_convolutions' and item['model_config']['depth']==8];require(len(reference)==1,'New eight-layer reference missing')
    roles={item['arm']:['encoder_grid'] for item in inventory['models'] if item['family']=='encoder_levels'};require(len(roles)==8,'Encoder family incomplete')
    roles.setdefault(selected,[]).append('selected_flat');roles.setdefault(reference[0],[]).append('new8_reference')
    human=[dict(entries[name],roles=role) for name,role in roles.items()];injection=[item for item in human if item['family']=='full_resolution_convolutions']
    require(len(human) in (9,10) and len(injection) in (1,2),'Unexpected predeclared evaluation scope')
    return human,injection


def native_test_features(base,cache,shape=(4096,384)):
    """Same physical targets on B/A; each feed gets its own context and scalar stats."""
    cache.mkdir(parents=True,exist_ok=False);contexts={}
    for recording,group in base.groupby('recording_id',sort=False):
        row=next(group.itertuples());folder=Path(row.recording_path);metadata=read(folder/'recording.json')
        require(sha(folder/'recording.json')==row.native_context_metadata_sha256 and sha(folder/'power.npy')==row.native_context_power_sha256,'Test input source differs')
        raw=np.load(folder/'power.npy',mmap_mode='r',allow_pickle=False);require(raw.dtype==np.uint8 and raw.shape==(shape[0],96,shape[1],2),'Native test geometry differs')
        good=[index for index in range(96) if index not in metadata['bad_antennas']]
        require(len(good)>0 and set(group.antenna)<=set(good),'Bad test targets')
        for pol in [0,1]:
            mean=np.zeros(shape,dtype=np.float32)
            for index in good:mean+=raw[:,index,:,pol]
            mean/=len(good);path=cache/f'{int(recording):05d}_p{pol}.npy';np.save(path,mean,allow_pickle=False)
            for start in range(0,shape[0],64):
                stop=min(start+64,shape[0]);expected=raw[start:stop,:,:,pol][:,good,:].mean(axis=1,dtype=np.float32)
                require(np.array_equal(mean[start:stop],expected),'Independent feed context differs')
            q=np.percentile(mean,[25,50,75],method='linear');contexts[(int(recording),pol)]=dict(path=str(path),sha256=sha(path),location=float(q[1]),scale=max(float((q[2]-q[0])/1.3489795003921634),1.))
    rows=[]
    for original in base.to_dict('records'):
        raw=np.load(Path(original['recording_path'])/'power.npy',mmap_mode='r',allow_pickle=False)
        for pol,feed in [(0,'B'),(1,'A')]:
            context=contexts[(int(original['recording_id']),pol)];local=raw[:,int(original['antenna']),:,pol].astype(np.float32)
            q=np.percentile(local,[25,50,75],method='linear');location=float(q[1]);scale=max(float((q[2]-q[0])/1.3489795003921634),1.)
            row=dict(original,sample_id=f"{original['sample_id']}_eval_p{pol}",historical_sample_id=str(original['sample_id']),pol=pol,feed=feed,native_context_pol=pol,native_context_path=context['path'],native_context_sha256=context['sha256'],normalization_location=json.dumps([location,context['location']]),normalization_scale=json.dumps([scale,context['scale']]))
            rows.append(row)
    frame=pd.DataFrame(rows);frame['normalization_source_signature']=[levels.feature_source_signature(row) for row in frame.itertuples()]
    require(frame.sample_id.is_unique and not frame.duplicated(['recording_id','station_index','pol']).any(),'Duplicated injection target')
    return frame


def protocol_test_frame(spec,frames):
    """Held-out targets come from the separate frozen protocol, never development rows."""
    data=Path(frames['levels'].dataset_root.iloc[0]);native=levels.native_index(data,pol=0);native=native[native.split=='test']
    lookup={(int(row.recording_id),int(row.antenna)):row._asdict() for row in native.itertuples(index=False)}
    protocol=read(spec['source_protocol']);records={int(item['recording']):item for item in protocol['records'] if item['split']=='test'}
    require(len(records)==20,'Held-test recording protocol differs');rows=[]
    for recording in pd.unique(native.recording_id):
        receipt=records[int(recording)]
        for item in sorted(receipt['physical_target_mapping'],key=lambda value:value['old_axis']):
            key=(int(recording),int(item['new_axis']));require(key in lookup,'Held-test target is bad or unavailable')
            row=dict(lookup[key]);require(int(row['station_index'])==item['physical_antenna'],'Held-test physical identity differs')
            row.update(sample_id=f"{int(recording)}_a{item['old_axis']:02d}_p0",old_antenna_axis=item['old_axis'],physical_antenna_id=item['physical_antenna'],source_axis_count=96,use_antenna_mean=True,native_context_power_sha256=receipt['array_sha256']['power.npy']['new_sha256'],native_context_metadata_sha256=receipt['new_metadata_sha256'])
            rows.append(row)
    frame=pd.DataFrame(rows);require(len(frame)==200 and not frame.duplicated(['recording_id','station_index','pol']).any(),'Held-test target inventory differs')
    return frame


def prepare_injection_inputs(output):
    spec,config,frames,_,_,_=load(output);base=protocol_test_frame(spec,frames)
    require(len(base)==200 and base.recording_id.nunique()==20 and (base.groupby('recording_id').size()==10).all(),'Original test physical targets differ')
    folder=output/'injection_inputs';require(not folder.exists(),'Use a new test-input namespace');folder.mkdir()
    frame=native_test_features(base,folder/'context');require(frame.feed.value_counts().to_dict()=={'B':200,'A':200},'Incomplete feed inventory')
    frame.to_csv(folder/'test.csv',index=False)
    write(folder/'preparation.json',dict(passed=True,manifest_sha256=sha(folder/'test.csv'),source_physical_test_rows_sha256=hashlib.sha256(base.to_csv(index=False).encode()).hexdigest(),images=400,recordings=20,normalization='Independent per-image/feed and feature scalar median/IQR; float32 features',labels_decoded=False,predictions_computed=False,helper_sha256=sha(__file__)))
    load(output)


def validation_fidelity(rows):
    pairs={name:{row['state']:row for row in rows if row['arm']==name} for name in sorted({row['arm'] for row in rows})}
    def sign(value):return -1 if value<0 else 1 if value>0 else 0
    differences=[];rankings={}
    for name,pair in pairs.items():
        require(set(pair)=={'best','last'},'Missing saved-state comparison')
        signs={metric:sign(pair['best'][metric]-pair['last'][metric]) for metric in ['logit_ap','probability_ap','histogram_ap']}
        if len(set(signs.values()))>1:differences.append(dict(kind='within_arm_saved_state_order',arm=name,signs=signs))
    for family in ['encoder_levels','full_resolution_convolutions']:
        eligible=[row for row in rows if row['family']==family and row['state']=='best']
        def rank(item,metric):return (-item[metric],item['levels'] if family=='encoder_levels' else item['depth'],item['parameters'],item['arm'])
        order={metric:[row['arm'] for row in sorted(eligible,key=lambda item:rank(item,metric))] for metric in ['logit_ap','probability_ap','histogram_ap']}
        rankings[family]=order
        if any(value!=order['logit_ap'] for value in order.values()):differences.append(dict(kind='cross_arm_order',family=family,rankings=order))
    errors=[dict(arm=row['arm'],state=row['state'],histogram_minus_logit=row['histogram_minus_logit'],probability_minus_logit=row['probability_ap']-row['logit_ap']) for row in rows if max(abs(row['histogram_minus_logit']),abs(row['probability_ap']-row['logit_ap']))>.001]
    return dict(order_differences=differences,material_score_differences=errors,rankings=rankings)


def validated_selection(output,inventory,api):
    selection=read(output/'validation_selection.json');report=read(output/'validation/report.json')
    require(selection['approved'] is True and selection['validation_report_sha256']==sha(output/'validation/report.json'),'Validation selection approval changed')
    require(selection['evaluation_inventory_sha256']==sha(Path(read(output/'evaluation_config.json')['root'])/'evaluation_models.json'),'Selected inventory changed')
    expected=api.validation_winners(report['models'])
    for key in ['winners','allowed_states','selection_metric','human_used_for_selection']:require(selection[key]==expected[key],'Approved winner differs from validation-only ranking')
    require(selection['fidelity_review']==validation_fidelity(report['models']),'Validation fidelity review differs')
    return selection


def approve_validation(output,accept_fidelity=False):
    spec,_,_,_,inventory,api=load(output);report=read(output/'validation/report.json');rows=report['models']
    require(len(rows)==22 and all(row['legacy_ap_reproduced'] for row in rows),'Validation audit incomplete')
    review=validation_fidelity(rows)
    require(not (review['order_differences'] or review['material_score_differences']) or accept_fidelity,'Saved-state score ordering/fidelity requires explicit review')
    selection=api.validation_winners(rows);selection.update(approved=True,proposal_only=False,validation_report_sha256=sha(output/'validation/report.json'),evaluation_inventory_sha256=sha(Path(spec['root'])/'evaluation_models.json'),fidelity_review=review,retain_original_monitored_best=True)
    write(output/'validation_selection.json',selection);scoring_scope(inventory,selection)


def human_snapshot(output):
    spec,config,_,_,inventory,api=load(output);folder=output/'human_inputs';prepared=read(folder/'preparation.json');selection=validated_selection(output,inventory,api)
    require(prepared['passed'] is True and prepared['labels_decoded'] is False and prepared['predictions_computed'] is False,'Human input-only preparation differs')
    require(selection['validation_report_sha256']==sha(output/'validation/report.json') and selection['evaluation_inventory_sha256']==sha(Path(spec['root'])/'evaluation_models.json'),'Validation selection changed')
    require(sha(folder/'layouts.json')==prepared['layouts_sha256'] and sha(folder/'source_overlap.json')==prepared['source_overlap_sha256'],'Human layout/overlap changed')
    frames={};strict={}
    for family in ['encoder_levels','full_resolution_convolutions']:
        paths=prepared['manifests'][family]
        for item in paths.values():require(sha(item['path'])==item['sha256'],'Human canonical manifest changed')
        frames[family]=pd.read_csv(paths['human132']['path'],dtype={'sample_id':str});strict[family]=pd.read_csv(paths['unseen_event27']['path'],dtype={'sample_id':str});check_human_membership(frames[family],strict[family]);require(human_assets(frames[family])==prepared['assets'],'Human raw sources changed')
    for source in prepared['source_manifests'].values():require(sha(source['path'])==source['sha256'],'Original human cohort changed')
    for key in ['old_overlap','context_transition']:require(sha(prepared[key]['path'])==prepared[key]['sha256'],'Human source-policy receipt changed')
    inputs=dict(run_config=sha(Path(spec['root'])/'run_config.json'),evaluation_inventory=sha(Path(spec['root'])/'evaluation_models.json'),exact_validation_report=sha(output/'validation/report.json'),validation_selection=sha(output/'validation_selection.json'),source_verification=sha(spec['source_verification']),source_overlap_receipt=sha(folder/'source_overlap.json'),human132_manifest=prepared['source_manifests']['human132']['sha256'],strict27_manifest=prepared['source_manifests']['unseen_event27']['sha256'],human_levels_preprocessing=digest(prepared['manifests']['encoder_levels']),human_flat_preprocessing=digest(prepared['manifests']['full_resolution_convolutions']),family_target_layouts=sha(folder/'layouts.json'),human_input_preparation=sha(folder/'preparation.json'))
    codes=dict(evaluation=sha(__file__),controlled_controller=sha(controlled.__file__),controlled_inputs=sha(controlled.controlled_injection_data.__file__),model_sources=digest(controlled.sources()),point_ap=POINT_SHA,stream_ap=STREAM_SHA,human_protocol=sha(spec['primitives']),runtime_policy=digest(dict(environment=controlled.environment(),precision=config['precision_by_family'])))
    checkpoints={item['arm']+':'+state:item['checkpoint_sha256' if state=='best' else 'last_checkpoint_sha256'] for item in inventory['models'] for state in ['best','last']}
    human_scope,injection_scope=scoring_scope(inventory,selection)
    return spec,config,api,frames,strict,human_scope,inputs,codes,checkpoints


def approve_human(output):
    spec,_,_,_,_,scope,inputs,codes,checkpoints=human_snapshot(output)
    write(output/'human_gate.json',dict(approved=True,input_hashes=inputs,code_hashes=codes,checkpoint_hashes=checkpoints,human_used_for_selection=False,allowed_arms=[item['arm'] for item in scope],predeclared_scope='8encoder plus selectedflat andnew8ref, deduplicated'))


def subset(array,indices,offsets,all_images):
    return array if len(indices)==all_images and indices==list(range(all_images)) else np.concatenate([array[int(offsets[i]):int(offsets[i+1])] for i in indices])


def histogram_chunks(truth,probability):
    histogram=np.zeros((2,65536),dtype=np.int64)
    for start in range(0,len(truth),4_000_000):
        stop=min(start+4_000_000,len(truth));target=np.asarray(truth[start:stop]);histogram+=levels.histogram(np.asarray(probability[start:stop]),target,np.ones(len(target),dtype=bool))
    return histogram


def score_human(output):
    spec,config,api,frames,strict,scope,inputs,codes,checkpoints=human_snapshot(output);approval=read(output/'human_gate.json');api.verify_human_gate(approval,inputs,codes,checkpoints)
    require(approval['allowed_arms']==[item['arm'] for item in scope],'Human scoring scope changed')
    controlled.gate(Path(spec['root']),'launch_gate.json');require(torch.cuda.is_available(),'GPU allocation required')
    backend=api.load_pinned_backend(spec['point_backend'],POINT_SHA);phase=output/'human';phase.mkdir(exist_ok=True);lock=(phase/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stores={};datasets={};queries={};draw_hashes={}
    for family,frame in frames.items():
        stores[family]=target_store(phase/'targets'/family,frame);truth,offsets,identity=stores[family]
        require(identity['valid_pixels']==207618048 and identity['positive_pixels']==3713447,'Human truth support differs')
        datasets[family]=levels.Images(frame,config['normalization']) if family=='encoder_levels' else HumanFlatImages(frame)
        strict_ids=set(strict[family].sample_id)
        for cohort in ['human132','unseen_event27']:
            for feed in ['Pooled','A','B']:
                indices=[i for i,row in enumerate(frame.itertuples()) if (cohort=='human132' or row.sample_id in strict_ids) and (feed=='Pooled' or row.feed==feed)]
                events=sorted(set(frame.iloc[indices].event.astype(str)));mapping={event:i for i,event in enumerate(events)}
                ids=np.concatenate([np.full(int(offsets[i+1]-offsets[i]),mapping[str(frame.iloc[i].event)],dtype=np.int64) for i in indices]);target=subset(truth,indices,offsets,len(frame))
                pixels=np.bincount(ids,minlength=len(events));positive=np.bincount(ids[target],minlength=len(events));draws=api.event_draws(pixels)
                path=phase/f'{cohort}_{feed}_draws.npy'
                if path.exists():require(np.array_equal(np.load(path,allow_pickle=False),draws),'Paired event draws differ across families/models')
                else:np.save(path,draws,allow_pickle=False)
                draw_hashes[(cohort,feed)]=sha(path);queries[(family,cohort,feed)]=dict(indices=indices,events=events,pixels=pixels,positive=positive,draws=draws)
                del ids,target;gc.collect()
    points=[];intervals=[]
    for entry in scope:
        arm=entry['model_config'];family=entry['family'];frame=frames[family];truth,offsets,target_identity=stores[family];folder=phase/entry['arm'];folder.mkdir(exist_ok=True);report_path=folder/'report.json'
        identity=dict(gate_sha256=sha(output/'human_gate.json'),input_hashes=inputs,code_hashes=codes,checkpoint_sha256=entry['checkpoint_sha256'],target=target_identity)
        if report_path.exists():
            old=read(report_path);require(old['identity']==identity,'Human score cache identity differs')
            require(sha(folder/'logits.npy')==old['logits_sha256'] and sha(folder/'probability.npy')==old['probability_sha256'],'Human score array changed');points.extend(old['points']);intervals.extend(old['intervals']);continue
        path=Path(spec['root'])/entry['checkpoint'];require(sha(path)==entry['checkpoint_sha256'],'Human checkpoint changed')
        checkpoint=torch.load(path,map_location='cpu',weights_only=False);state_info(checkpoint,arm,config,'best');model=api.frozen_model(arm,checkpoint,'cuda')
        logits=np.lib.format.open_memmap(folder/'logits.npy',mode='w+',dtype=np.float32,shape=(len(truth),));probability=np.lib.format.open_memmap(folder/'probability.npy',mode='w+',dtype=np.float32,shape=(len(truth),))
        api.collect_masked(model,datasets[family],offsets,truth,logits,'cuda',probability);logits.flush();probability.flush();del model,checkpoint;torch.cuda.empty_cache();model_points=[];model_intervals=[]
        for cohort in ['human132','unseen_event27']:
            for feed in ['Pooled','A','B']:
                query=queries[(family,cohort,feed)];indices=query['indices'];target=subset(truth,indices,offsets,len(frame));score=subset(logits,indices,offsets,len(frame));p=subset(probability,indices,offsets,len(frame))
                value=exact_point(api,backend,target,score);probability_ap=exact_point(api,backend,target,p);histogram=histogram_chunks(target,p)
                point=dict(arm=entry['arm'],family=family,roles=entry['roles'],cohort=cohort,feed=feed,pixel_ap=value,probability_ap=probability_ap,histogram_ap=levels.histogram_ap(histogram),images=len(indices),valid_pixels=len(target),positive_pixels=int(target.sum()),checkpoint_sha256=entry['checkpoint_sha256'])
                events=query['events'];mapping={event:i for i,event in enumerate(events)};ids=np.concatenate([np.full(int(offsets[i+1]-offsets[i]),mapping[str(frame.iloc[i].event)],dtype=np.int64) for i in indices])
                values=torch.as_tensor(score,dtype=torch.float32,device='cuda');labels=torch.as_tensor(target,dtype=torch.bool,device='cuda');groups=torch.as_tensor(ids,dtype=torch.int64,device='cuda');stats=backend.prepare_group_threshold_ap(values,labels,groups,len(events))
                interval=api.event_intervals({entry['arm']:stats},{entry['arm']:value},query['pixels'],query['positive'],query['draws'],backend=backend)[entry['arm']]
                interval.update(arm=entry['arm'],family=family,cohort=cohort,feed=feed,draws_sha256=draw_hashes[(cohort,feed)])
                model_points.append(point);model_intervals.append(interval);del target,score,p,ids,values,labels,groups,stats;gc.collect();torch.cuda.empty_cache()
        report=dict(identity=identity,points=model_points,intervals=model_intervals,logits_sha256=sha(folder/'logits.npy'),probability_sha256=sha(folder/'probability.npy'));write(report_path,report);points.extend(model_points);intervals.extend(model_intervals);del logits,probability;gc.collect()
        print(json.dumps(dict(arm=entry['arm'],human_queries=len(model_points),complete=True)),flush=True)
    _,_,_,_,_,current_scope,current_inputs,current_codes,current_checkpoints=human_snapshot(output);api.verify_human_gate(approval,current_inputs,current_codes,current_checkpoints)
    require(len(points)==len(intervals)==6*len(scope),'Human scope incomplete')
    write(phase/'point_report.json',dict(models=points,input_hashes=inputs,code_hashes=codes,checkpoint_hashes=checkpoints,human_used_for_selection=False));write(phase/'ci_report.json',dict(models=intervals,input_hashes=inputs,code_hashes=codes,draws_paired_across_models=True))
    pd.DataFrame(points).to_csv(phase/'pixel_ap.csv',index=False);pd.DataFrame(intervals).to_csv(phase/'pixel_ap_ci.csv',index=False)

def injection_snapshot(output):
    spec,config,frames,_,inventory,api=load(output)
    selection=validated_selection(output,inventory,api)
    _,scope=scoring_scope(inventory,selection);folder=output/'injection_inputs';prepared=read(folder/'preparation.json')
    require(prepared['passed'] and prepared['helper_sha256']==sha(__file__) and prepared['manifest_sha256']==sha(folder/'test.csv'),'Test-input identity changed')
    frame=pd.read_csv(folder/'test.csv',dtype={'sample_id':str});require(len(frame)==400 and frame.feed.value_counts().to_dict()=={'B':200,'A':200},'Test inventory differs')
    original=protocol_test_frame(spec,frames)
    expected={(int(row.recording_id),int(row.antenna),pol) for row in original.itertuples() for pol in [0,1]}
    require(set(zip(frame.recording_id.astype(int),frame.antenna.astype(int),frame.pol.astype(int)))==expected,'Test physical targets differ')
    protocol=read(spec['source_protocol']);source={int(item['recording']):item for item in protocol['records']}
    for recording,group in frame.groupby('recording_id',sort=False):
        recording_folder=Path(group.recording_path.iloc[0]);receipt=source[int(recording)]
        require(sha(recording_folder/'recording.json')==receipt['new_metadata_sha256'],'Test source metadata changed')
        for name,item in receipt['array_sha256'].items():require(sha(recording_folder/name)==item['new_sha256'],'Test power/label/ignore asset changed')
    for row in frame.itertuples():require(levels.feature_source_signature(row)==row.normalization_source_signature,'Test source or context changed')
    inputs=dict(config=sha(output/'evaluation_config.json'),validation=sha(output/'validation/report.json'),selection=sha(output/'validation_selection.json'),preparation=sha(folder/'preparation.json'),test_manifest=sha(folder/'test.csv'))
    codes=dict(helper=sha(__file__),primitives=sha(spec['primitives']),sources=digest(controlled.sources()),environment=digest(controlled.environment()),point_backend=POINT_SHA)
    return spec,config,api,frame,scope,inputs,codes


def approve_injection(output):
    _,_,_,_,scope,inputs,codes=injection_snapshot(output)
    write(output/'injection_gate.json',dict(approved=True,input_hashes=inputs,code_hashes=codes,checkpoint_hashes={item['arm']:item['checkpoint_sha256'] for item in scope},test_used_for_selection=False))


def score_injection(output):
    spec,config,api,frame,scope,inputs,codes=injection_snapshot(output);gate=read(output/'injection_gate.json')
    require(gate==dict(approved=True,input_hashes=inputs,code_hashes=codes,checkpoint_hashes={item['arm']:item['checkpoint_sha256'] for item in scope},test_used_for_selection=False),'Injection-test approval differs')
    require(torch.cuda.is_available(),'GPU allocation required');controlled.gate(Path(spec['root']),'launch_gate.json')
    phase=output/'injection_test';phase.mkdir(exist_ok=True);lock=(phase/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    truth,offsets,target_identity=target_store(phase/'targets',frame);dataset=HumanFlatImages(frame);backend=api.load_pinned_backend(spec['point_backend'],POINT_SHA);points=[]
    expected={'B':(311009160,1087134),'A':(311009160,1088542),'Pooled':(622018320,2175676)}
    for feed in ['B','A','Pooled']:
        indices=[i for i,row in enumerate(frame.itertuples()) if feed=='Pooled' or row.feed==feed];target=subset(truth,indices,offsets,len(frame))
        require((len(target),int(target.sum()))==expected[feed],'Held-test pixel support differs')
    for entry in scope:
        folder=phase/entry['arm'];folder.mkdir(exist_ok=True);report_path=folder/'report.json'
        identity=dict(gate_sha256=sha(output/'injection_gate.json'),input_hashes=inputs,code_hashes=codes,checkpoint_sha256=entry['checkpoint_sha256'],target=target_identity)
        if report_path.exists():
            saved=read(report_path);require(saved['identity']==identity and saved['logits_sha256']==sha(folder/'logits.npy') and saved['probability_sha256']==sha(folder/'probability.npy'),'Test score-cache differs');points.extend(saved['points']);continue
        checkpoint_path=Path(spec['root'])/entry['checkpoint'];require(sha(checkpoint_path)==entry['checkpoint_sha256'],'Test checkpoint differs');checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        state_info(checkpoint,entry['model_config'],config,'best');model=api.frozen_model(entry['model_config'],checkpoint,'cuda')
        logits=np.lib.format.open_memmap(folder/'logits.npy',mode='w+',dtype=np.float32,shape=(len(truth),));probability=np.lib.format.open_memmap(folder/'probability.npy',mode='w+',dtype=np.float32,shape=(len(truth),))
        api.collect_masked(model,dataset,offsets,truth,logits,'cuda',probability);logits.flush();probability.flush();del model,checkpoint;torch.cuda.empty_cache();model_points=[]
        for feed in ['B','A','Pooled']:
            indices=[i for i,row in enumerate(frame.itertuples()) if feed=='Pooled' or row.feed==feed];target=subset(truth,indices,offsets,len(frame));score=subset(logits,indices,offsets,len(frame));p=subset(probability,indices,offsets,len(frame))
            model_points.append(dict(arm=entry['arm'],family=entry['family'],roles=entry['roles'],domain='injection_test',feed=feed,pixel_ap=exact_point(api,backend,target,score),probability_ap=exact_point(api,backend,target,p),histogram_ap=levels.histogram_ap(histogram_chunks(target,p)),images=len(indices),valid_pixels=len(target),positive_pixels=int(target.sum()),checkpoint_sha256=entry['checkpoint_sha256']))
            del target,score,p;gc.collect();torch.cuda.empty_cache()
        write(report_path,dict(identity=identity,points=model_points,logits_sha256=sha(folder/'logits.npy'),probability_sha256=sha(folder/'probability.npy')));points.extend(model_points);del logits,probability;gc.collect()
    *_,current_inputs,current_codes=injection_snapshot(output);require(current_inputs==inputs and current_codes==codes,'Test provenance changed during inference')
    require(len(points)==3*len(scope),'Injection-test scope incomplete');write(phase/'report.json',dict(models=points,input_hashes=inputs,code_hashes=codes,test_used_for_selection=False));pd.DataFrame(points).to_csv(phase/'pixel_ap.csv',index=False)


def verify_final_aggregates(output):
    """Recheck all gates, saved reports, support and paired draws before publication."""
    spec,config,frames,parameters,inventory,api=load(output);selection=validated_selection(output,inventory,api)
    _,_,_,human_frames,strict,scope,inputs,codes,checkpoints=human_snapshot(output);gate=read(output/'human_gate.json');api.verify_human_gate(gate,inputs,codes,checkpoints)
    require(gate['allowed_arms']==[item['arm'] for item in scope],'Final human scope differs')
    human_report=read(output/'human/point_report.json');ci_report=read(output/'human/ci_report.json')
    for report in [human_report,ci_report]:require(report['input_hashes']==inputs and report['code_hashes']==codes,'Final human provenance differs')
    require(human_report['checkpoint_hashes']==checkpoints and human_report['human_used_for_selection'] is False and ci_report['draws_paired_across_models'] is True,'Human selection/draw policy differs')
    points=human_report['models'];intervals=ci_report['models'];key=lambda item:(item['arm'],item['cohort'],item['feed'])
    require(len(points)==len(intervals)==6*len(scope) and len({key(item) for item in points})==len(points) and {key(item) for item in points}=={key(item) for item in intervals},'Final query inventory differs')
    ci={key(item):item for item in intervals};expected_support={('human132','A'):(66,103809024,1525820,46,21),('human132','B'):(66,103809024,2187627,41,20),('human132','Pooled'):(132,207618048,3713447,66,34),('unseen_event27','A'):(14,22020096,381973,9,5),('unseen_event27','B'):(13,20447232,365335,10,5),('unseen_event27','Pooled'):(27,42467328,747308,15,8)}
    for entry in scope:
        report=read(output/'human'/entry['arm']/'report.json')
        require(report['identity']['gate_sha256']==sha(output/'human_gate.json') and report['identity']['input_hashes']==inputs and report['identity']['code_hashes']==codes and report['identity']['checkpoint_sha256']==entry['checkpoint_sha256'],'Individual human provenance differs')
        require(report['points']==[item for item in points if item['arm']==entry['arm']] and report['intervals']==[item for item in intervals if item['arm']==entry['arm']],'Human aggregate differs from source report')
        for name in ['logits','probability']:require(report[name+'_sha256']==sha(output/'human'/entry['arm']/(name+'.npy')),'Human score bytes changed')
    for point in points:
        require(point['checkpoint_sha256']==next(item['checkpoint_sha256'] for item in scope if item['arm']==point['arm']),'Human point weight differs')
        interval=ci[key(point)];expected=expected_support[(point['cohort'],point['feed'])]
        require((point['images'],point['valid_pixels'],point['positive_pixels'],interval['source_events'],interval['positive_events'])==expected,'Canonical human support differs')
        require(np.isfinite(point['pixel_ap']) and 0<=point['pixel_ap']<=1 and interval['pixel_ap']==point['pixel_ap'] and interval['point_reproduction_error'] is not None and np.isfinite(interval['point_reproduction_error']) and 0<=interval['point_reproduction_error']<1e-12,'Human point/CI reproduction differs')
        frame=human_frames[point['family']];ids=set(strict[point['family']].sample_id);selected=frame[(frame.sample_id.isin(ids) if point['cohort']=='unseen_event27' else np.ones(len(frame),dtype=bool)) & ((frame.feed==point['feed']) if point['feed']!='Pooled' else np.ones(len(frame),dtype=bool))]
        events=sorted(set(selected.event.astype(str)));require(len(events)==expected[3],'Source-event count differs from canonical metadata');draws=api.event_draws(np.ones(len(events),dtype=np.int64));draw_path=output/'human'/f"{point['cohort']}_{point['feed']}_draws.npy"
        require(np.array_equal(np.load(draw_path,allow_pickle=False),draws) and interval['draws_sha256']==sha(draw_path),'Paired event draws changed')
        require(interval['requested_draws']==1000,'Bootstrap budget changed')
        require(0<=interval['valid_bootstrap_draws']<=1000,'Invalid finite bootstrap count')
        if expected[3]>=10 and expected[4]>=2:require(interval['undefined_draws']==1000-interval['valid_bootstrap_draws'],'Undefined draw count differs')
        else:require(interval['valid_bootstrap_draws']==0 and interval['undefined_draws'] is None,'Suppressed sparse scope unexpectedly computed')
        eligible=expected[3]>=10 and expected[4]>=2 and interval['valid_bootstrap_draws']>=950
        require((interval['low95'] is not None and interval['high95'] is not None)==eligible,'Sparse-event interval policy differs')
        if eligible:require(0<=interval['low95']<=interval['high95']<=1 and interval['undefined_draws']==1000-interval['valid_bootstrap_draws'],'Invalid event interval')
        else:require(interval['ci_limitation'] is not None,'Suppressed interval lacks support explanation')
    _,_,_,test_frame,test_scope,test_inputs,test_codes=injection_snapshot(output);test_gate=read(output/'injection_gate.json')
    require(test_gate==dict(approved=True,input_hashes=test_inputs,code_hashes=test_codes,checkpoint_hashes={item['arm']:item['checkpoint_sha256'] for item in test_scope},test_used_for_selection=False),'Final test gate differs')
    test_report=read(output/'injection_test/report.json');require(test_report['input_hashes']==test_inputs and test_report['code_hashes']==test_codes and test_report['test_used_for_selection'] is False,'Final test report provenance differs')
    expected_test={'A':(200,311009160,1088542),'B':(200,311009160,1087134),'Pooled':(400,622018320,2175676)}
    require(len(test_report['models'])==3*len(test_scope) and {(item['arm'],item['feed']) for item in test_report['models']}=={(item['arm'],feed) for item in test_scope for feed in ['B','A','Pooled']},'Test query inventory differs')
    for entry in test_scope:
        report=read(output/'injection_test'/entry['arm']/'report.json');require(report['identity']['gate_sha256']==sha(output/'injection_gate.json') and report['identity']['input_hashes']==test_inputs and report['identity']['code_hashes']==test_codes and report['identity']['checkpoint_sha256']==entry['checkpoint_sha256'],'Test per-model provenance differs')
        require(report['points']==[item for item in test_report['models'] if item['arm']==entry['arm']],'Test aggregate differs')
        for name in ['logits','probability']:require(report[name+'_sha256']==sha(output/'injection_test'/entry['arm']/(name+'.npy')),'Test score bytes changed')
        for point in report['points']:require((point['images'],point['valid_pixels'],point['positive_pixels'])==expected_test[point['feed']] and point['checkpoint_sha256']==entry['checkpoint_sha256'] and 0<=point['pixel_ap']<=1,'Test support or weights differ')
    for phase,expected_count in [('training',11),('validation',22)]:
        report=read(output/phase/'report.json');require(report['sources_and_checkpoints_unchanged'] is True and report['human_data_accessed'] is False and len(report['models'])==expected_count,'Development audit incomplete')
        require({(item['arm'],item['state']) for item in report['models']}=={(entry['arm'],state) for entry in inventory['models'] for state in (['best'] if phase=='training' else ['best','last'])},'Development state inventory differs')
        for item in report['models']:
            entry=next(entry for entry in inventory['models'] if entry['arm']==item['arm']);state=item['state'];saved=read(output/phase/item['arm']/state/'report.json')
            require(saved==item and item['checkpoint_sha256']==entry['checkpoint_sha256' if state=='best' else 'last_checkpoint_sha256'] and item['all_pixels_processed'] and item['legacy_ap_reproduced'] and item['images']==(2000 if phase=='training' else 200),'Development model audit differs')
            require(item['identity']['evaluation_config_sha256']==sha(output/'evaluation_config.json'),'Development evaluation identity differs')
            require(item['logits_sha256']==sha(output/phase/item['arm']/state/'logits.npy'),'Development score bytes changed')
            if phase=='validation':require(item['probability_sha256']==sha(output/phase/item['arm']/state/'probability.npy'),'Validation probability bytes changed')
    load(output)
    return dict(passed=True,all_human_queries_verified=len(points),all_point_reproduction_errors_below=1e-12,paired_event_draws_verified=True,all_development_models_verified=33,all_test_queries_verified=len(test_report['models']))


def export_reports(output):
    verification=verify_final_aggregates(output)
    spec,_,_,_,inventory,api=load(output);selection=validated_selection(output,inventory,api);scope,test_scope=scoring_scope(inventory,selection)
    train=read(output/'training/report.json')['models'];validation=read(output/'validation/report.json')['models'];human=read(output/'human/point_report.json')['models'];intervals=read(output/'human/ci_report.json')['models'];test=read(output/'injection_test/report.json')['models']
    require(len(train)==11 and len(validation)==22 and len(human)==len(intervals)==6*len(scope) and len(test)==3*len(test_scope),'Final result scope incomplete')
    rows=[];selected={item['arm'] for item in selection['winners'].values()}
    for entry in inventory['models']:
        arm=entry['arm'];recipe=entry['model_config'];t=next(item for item in train if item['arm']==arm);v=next(item for item in validation if item['arm']==arm and item['state']=='best')
        row=dict(arm=arm,family=entry['family'],levels=recipe.get('levels'),use_skips=recipe.get('use_skips'),depth=recipe.get('depth'),train_ap=t['logit_ap'],validation_ap=v['logit_ap'],selected=arm in selected)
        for item in human:
            if item['arm']==arm:row[item['cohort']+'_'+item['feed']]=item['pixel_ap']
        rows.append(row)
    transfers=[]
    for item in test+[dict(item,domain='human132') for item in human if item['cohort']=='human132']:
        for role in item['roles']:
            if role in ['selected_flat','new8_reference']:transfers.append(dict(domain=item['domain'],feed=item['feed'],modelrole=role,arm=item['arm'],pixel_ap=item['pixel_ap']))
    folder=output/'reports';folder.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(folder/'model_ap.csv',index=False);pd.DataFrame(intervals).to_csv(folder/'pixel_ap_ci.csv',index=False);pd.DataFrame(transfers).to_csv(folder/'selected_transfer.csv',index=False)
    files=['training/report.json','validation/report.json','validation_selection.json','human_gate.json','human/point_report.json','human/ci_report.json','injection_gate.json','injection_test/report.json']
    write(folder/'final_verification.json',dict(verification=verification,passed=True,all_pixels_processed=True,human_used_for_selection=False,test_used_for_selection=False,checkpoint_hashes={entry['arm']:{state:entry['checkpoint_sha256' if state=='best' else 'last_checkpoint_sha256'] for state in ['best','last']} for entry in inventory['models']},selected_arms=sorted(selected),report_hashes={name:sha(output/name) for name in files},csv_hashes={path.name:sha(path) for path in folder.glob('*.csv')},human_models=len(scope),human_queries=len(human),injection_test_models=len(test_scope)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['metric-preflight','configure','validation-ap','training-ap','prepare-human','prepare-injection','approve-validation','approve-human','approve-injection','human-ap','injection-ap','export'])
    parser.add_argument('--root',type=Path);parser.add_argument('--output',type=Path,required=True)
    for name in ['primitives','point-backend','stream-backend','human132','strict27','old-overlap','context-transition']:parser.add_argument('--'+name,type=Path)
    parser.add_argument('--metric-receipt',type=Path);parser.add_argument('--expected-metric-sha256')
    parser.add_argument('--accept-score-fidelity',action='store_true');args=parser.parse_args()
    if args.command=='metric-preflight':metric_preflight(args.output,args.expected_metric_sha256)
    elif args.command=='configure':configuration(args.root,args.output,args.primitives or Path(__file__).with_name('controlled_evaluation_metrics.py'),args.point_backend,args.stream_backend,args.metric_receipt,args.expected_metric_sha256)
    elif args.command in ['validation-ap','training-ap']:score_saved_states(args.output,'train' if args.command=='training-ap' else 'validation')
    elif args.command=='prepare-human':prepare_human_inputs(args.output,args.human132,args.strict27,args.old_overlap,args.context_transition)
    elif args.command=='prepare-injection':prepare_injection_inputs(args.output)
    elif args.command=='approve-validation':approve_validation(args.output,args.accept_score_fidelity)
    elif args.command=='approve-human':approve_human(args.output)
    elif args.command=='approve-injection':approve_injection(args.output)
    elif args.command=='human-ap':score_human(args.output)
    elif args.command=='injection-ap':score_injection(args.output)
    else:export_reports(args.output)
if __name__=='__main__':main()
