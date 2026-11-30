"""Prepare corrected contexts for frozen physical targets; never train or score humans."""
from pathlib import Path
import argparse,json,hashlib,inspect
import numpy as np
import pandas as pd
from cs163_rfi import run_rfi_levels_experiment as levels
from cs163_rfi.depth_ablation import robust_parameters
if not __debug__:raise RuntimeError('Verification requires non-optimized Python')


def require(condition,message):
    if not condition:raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_contract(root):
    protocol_path=root/'target_context_protocol.json';verification_path=root/'verification.json'
    protocol=json.loads(protocol_path.read_text());verified=json.loads(verification_path.read_text())
    require(protocol['passed'] is True and verified['passed'] is True,'Dataset gate did not pass')
    require(verified['protocol_sha256']==levels.file_hash(protocol_path),'Protocol checksum differs')
    require(verified['shape']==[4096,96,384,2] and verified['recordings']==240,'Wrong dataset geometry')
    require(verified['target_views_per_feed']=={'train':2000,'val':200,'test':200},'Wrong physical population')
    for flag in ['all_original_targets_byte_exact','all_full_scene_metadata_parity','all_bad_catalog_indices_and_ignore_masks_equal','all_source_catalog_original_metadata_hashes_unchanged','no_voltage_export']:
        require(verified[flag] is True,'Dataset gate failed: '+flag)
    require(verified['byte_exact_axis_array_comparisons']==7200,'Incomplete original-target parity')
    preflight_path=root/'preflight.json';require(levels.file_hash(preflight_path)==verified['preflight_sha256']==protocol['preflight_sha256'],'Generator preflight differs')
    preflight=json.loads(preflight_path.read_text())
    records={int(item['recording']):item for item in protocol['records']}
    require(len(records)==len(protocol['records'])==240,'Duplicate or missing recording receipt')
    return protocol,verified,preflight,records


def map_frame(old,old_data,new_data,records):
    rows=[];old_identity=[];new_identity=[]
    for row in old.to_dict('records'):
        receipt=records[int(row['recording_id'])];old_folder=Path(row['recording_path'])
        relative=old_folder.relative_to(old_data);folder=new_data/relative
        old_meta=json.loads((old_folder/'recording.json').read_text());meta=json.loads((folder/'recording.json').read_text())
        require(levels.file_hash(old_folder/'recording.json')==receipt['old_metadata_sha256'],'Old metadata changed')
        require(levels.file_hash(folder/'recording.json')==receipt['new_metadata_sha256'],'New metadata changed')
        require(meta['shape']==[4096,96,384,2] and len(set(meta['antenna_index']))==96,'New native geometry differs')
        matches=[item for item in receipt['physical_target_mapping'] if item['old_axis']==int(row['antenna'])]
        require(len(matches)==1,'Historical target missing or duplicated');mapping=matches[0]
        physical=mapping['physical_antenna'];axis=mapping['new_axis']
        require(old_meta['antenna_index'][int(row['antenna'])]==physical==meta['antenna_index'][axis],'Physical target mismatch')
        require(int(row['station_index'])==physical,'Historical physical ID differs')
        good=receipt['context_good_axes'];require(good==[i for i in range(96) if i not in meta['bad_antennas']],'Context membership differs')
        require(axis in good and receipt['byte_exact'] is True and receipt['full_scene_metadata_parity'] is True,'Bad target or incomplete parity')
        split='val' if row['split']=='validation' else row['split'];require(split==receipt['split'],'Historical split differs')
        identity=[int(row['recording_id']),physical,int(row['pol']),row['split'],str(row['sample_id'])]
        old_identity.append(identity)
        row.update(historical_recording_path=str(old_folder),old_antenna_axis=int(row['antenna']),
                   antenna=axis,station_index=physical,physical_antenna_id=physical,
                   recording_path=str(folder),dataset_root=str(new_data),context_good_count=len(good),
                   source_axis_count=96,use_antenna_mean=True)
        if 'power_identity' in row:row['power_identity']=str(folder/'power.npy')
        for key in ['normalization_location','normalization_scale','normalization_source_signature']:row.pop(key,None)
        new_identity.append([int(row['recording_id']),meta['antenna_index'][row['antenna']],int(row['pol']),row['split'],str(row['sample_id'])])
        rows.append(row)
    frame=pd.DataFrame(rows)
    require(old_identity==new_identity,'Target order differs')
    require(not frame.duplicated(['recording_id','station_index','pol']).any(),'Duplicate physical target')
    return frame,digest(old_identity)


def development_rows(frame):
    """Accept either historical layout; never add held-out rows to development."""
    require(frame.split.notna().all(),'Missing historical split')
    counts=frame.groupby('split').size().to_dict()
    require(len(frame)==sum(counts.values()),'Uncounted historical rows')
    require(set(counts)<= {'train','validation','test'} and counts.get('train')==2000 and counts.get('validation')==200 and counts.get('test',0) in (0,200),'Wrong historical target counts')
    return frame[frame.split.isin(['train','validation'])].copy(),counts


def prepare(old_manifest,old_flat_manifest,source_root,output):
    require(not output.exists(),'Use a new preparation namespace')
    original=pd.read_csv(old_manifest,dtype={'sample_id':str});old,original_counts=development_rows(original)
    original_flat=pd.read_csv(old_flat_manifest,dtype={'sample_id':str});old_flat,original_flat_counts=development_rows(original_flat)
    protocol,verified,preflight,records=load_contract(source_root)
    old_data=Path(preflight['old_data']);new_data=source_root/'data' if (source_root/'data'/'dataset.csv').exists() else source_root
    frame,identity=map_frame(old,old_data,new_data,records)
    flat_frame,flat_identity=map_frame(old_flat,old_data,new_data,records)
    for split in ['train','validation']:
        require(set(map(tuple,frame[frame.split==split][['recording_id','station_index','pol']].to_numpy()))==set(map(tuple,flat_frame[flat_frame.split==split][['recording_id','station_index','pol']].to_numpy())),'Historical model families have different physical target membership')
    require(set(frame.pol)=={0} and (frame.feed=='B').all() and set(flat_frame.pol)=={0} and (flat_frame.feed=='B').all(),'Require frozen B-feed development targets')
    counts=frame.groupby('split').size().to_dict();require(counts=={'train':2000,'validation':200},'Wrong development targets')
    output.mkdir(parents=True)
    # One complete payload checksum pass binds the generated byte-parity receipt to actual immutable inputs.
    source_stats={}
    for record in records.values():
        relative=Path('recordings')/record['recording']
        for name,pair in record['array_sha256'].items():
            for base,key in [(new_data,'new_sha256'),(old_data,'old_sha256')]:
                path=base/relative/name;before=path.stat();require(levels.file_hash(path)==pair[key],'Payload checksum differs');after=path.stat()
                require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Payload changed while hashing')
                source_stats[str(path)]=[before.st_size,before.st_mtime_ns]
    native=levels.native_index(new_data,pol=0)  # Joint source isolation covers every generated split.
    require(len(native.recording_id.unique())==240,'Canonical source inventory incomplete')
    norm=levels.normalization_config(frame,'per-image-robust');locations={};scales={};local_parameters={};context_parameters={};context_files={}
    cache=output/'context';cache.mkdir()
    local_by_identity={}
    old_rows={str(row.sample_id):row for row in old.itertuples()}
    for recording,group in frame.groupby('recording_id',sort=False):
        row=next(group.itertuples());folder=Path(row.recording_path);entry=records[int(recording)]
        for name in ['power.npy','rfi_mask.npy','ignore_mask.npy','recording.json']:
            path=folder/name;stat=path.stat()
            if str(path) in source_stats:require(source_stats[str(path)]==[stat.st_size,stat.st_mtime_ns],'Verified source changed before preparation')
            else:source_stats[str(path)]=[stat.st_size,stat.st_mtime_ns]
        raw=np.load(folder/'power.npy',mmap_mode='r',allow_pickle=False)
        require(raw.dtype==np.uint8 and raw.shape==(4096,96,384,2),'Native power differs')
        mean=np.zeros((4096,384),dtype=np.float32)
        for axis in entry['context_good_axes']:mean+=raw[:,axis,:,0]
        mean/=len(entry['context_good_axes'])
        path=cache/f'{int(recording):05d}_p0.npy';np.save(path,mean,allow_pickle=False)
        saved=np.load(path,mmap_mode='r',allow_pickle=False)
        for start in range(0,4096,64):
            stop=min(start+64,4096)
            independent=raw[start:stop,:,:,0][:,entry['context_good_axes'],:].mean(axis=1,dtype=np.float32)
            require(np.array_equal(saved[start:stop],independent),'Cached mean differs from independent full-good mean')
        context_files[int(recording)]=dict(path=str(path),sha256=levels.file_hash(path),power_sha256=entry['array_sha256']['power.npy']['new_sha256'],metadata_sha256=entry['new_metadata_sha256'])
        q=np.percentile(mean,[25,50,75],method='linear');context_parameters[str(int(recording))]=dict(mean=float(q[1]),std=max(float((q[2]-q[0])/norm['iqr_divisor']),norm['scale_floor']))
        for target in group.itertuples():
            params=robust_parameters(raw[:,int(target.antenna),:,0]);local_parameters[str(target.sample_id)]=params
            local_by_identity[(int(target.recording_id),int(target.station_index),int(target.pol))]=params
            previous=old_rows[str(target.sample_id)]
            if hasattr(previous,'normalization_location'):
                require(np.float32(params['mean'])==np.float32(json.loads(previous.normalization_location)[0]),'Local location changed')
                require(np.float32(params['std'])==np.float32(json.loads(previous.normalization_scale)[0]),'Local scale changed')
            context=context_parameters[str(int(recording))]
            locations[str(target.sample_id)]=json.dumps(np.asarray([params['mean'],context['mean']],dtype=np.float32).tolist())
            scales[str(target.sample_id)]=json.dumps(np.asarray([params['std'],context['std']],dtype=np.float32).tolist())
    for key,column in [('path','native_context_path'),('sha256','native_context_sha256'),('power_sha256','native_context_power_sha256'),('metadata_sha256','native_context_metadata_sha256')]:frame[column]=frame.recording_id.map(lambda rid:context_files[int(rid)][key])
    frame['native_context_pol']=0;frame['normalization_location']=frame.sample_id.map(locations);frame['normalization_scale']=frame.sample_id.map(scales)
    frame['normalization_source_signature']=[levels.feature_source_signature(row) for row in frame.itertuples()]
    for key,column in [('path','native_context_path'),('sha256','native_context_sha256'),('power_sha256','native_context_power_sha256'),('metadata_sha256','native_context_metadata_sha256')]:flat_frame[column]=flat_frame.recording_id.map(lambda rid:context_files[int(rid)][key])
    flat_frame['native_context_pol']=0
    flat_frame['normalization_source_signature']=[levels.feature_source_signature(row) for row in flat_frame.itertuples()]
    flat_local={str(row.sample_id):local_by_identity[(int(row.recording_id),int(row.station_index),int(row.pol))] for row in flat_frame.itertuples()}
    for path,before in source_stats.items():
        stat=Path(path).stat();require([stat.st_size,stat.st_mtime_ns]==before,'Native source changed during preparation')
    frame.to_csv(output/'resolved_manifest.csv',index=False)
    flat_frame.to_csv(output/'flat_manifest.csv',index=False)
    levels.write_json(output/'normalization.json',norm)
    levels.write_json(output/'flat_parameters.json',dict(parameters=flat_local,context_parameters=context_parameters,context_files=context_files,normalization='Original depth_ablation median/IQR arithmetic; all-good source context'))
    levels.write_json(output/'preparation.json',dict(passed=True,target_counts=counts,original_target_counts=original_counts,original_flat_target_counts=original_flat_counts,flat_target_counts=flat_frame.groupby('split').size().to_dict(),target_physical_sequence_sha256=identity,flat_target_physical_sequence_sha256=flat_identity,old_flat_manifest_sha256=levels.file_hash(old_flat_manifest),flat_manifest_sha256=levels.file_hash(output/'flat_manifest.csv'),old_manifest_sha256=levels.file_hash(old_manifest),protocol_sha256=levels.file_hash(source_root/'target_context_protocol.json'),verification_sha256=levels.file_hash(source_root/'verification.json'),manifest_sha256=levels.file_hash(output/'resolved_manifest.csv'),normalization_sha256=levels.file_hash(output/'normalization.json'),flat_parameters_sha256=levels.file_hash(output/'flat_parameters.json'),source_stats=source_stats,helper_sha256=levels.file_hash(__file__),normalization_function_sha256=hashlib.sha256(inspect.getsource(robust_parameters).encode()).hexdigest(),model_source_sha256=levels.file_hash(levels.__file__),actual_payload_hashes_verified=True,joint_source_isolation_verified=True,context_caches_independently_equal_all_development_records=True,context_cache_recordings=len(context_files),training_launched=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--old-manifest',type=Path,required=True);parser.add_argument('--old-flat-manifest',type=Path,required=True);parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();prepare(args.old_manifest,args.old_flat_manifest,args.source_root,args.output)
if __name__=='__main__':main()
