"""Correct real-data feed/time context without retraining or recomputing valid synthetic scores."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from cs163_rfi import paths,context_depth,transfer_evaluation as transfer
from cs163_rfi.real_scaling import sha256,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--depth',type=int,choices=[2,4,8],required=True)
    p.add_argument('--real-data',type=Path,required=True)
    p.add_argument('--raw-root',type=Path,required=True)
    p.add_argument('--decoder-check',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--include-all96',action='store_true')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Use a new correction output; preserve previous results.')
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    previous=json.loads((a.previous/'complete.json').read_text())
    old=json.loads((a.previous/'preflight.json').read_text())
    if not previous['passed'] or sha256(a.previous/'preflight.json')!=previous['preflight_sha256']:
        raise ValueError('Prior synthetic provenance is incomplete.')
    expected=previous['checkpoint_sha256']
    if expected!=sha256(a.checkpoint) or old['checkpoint']['sha256']!=expected:
        raise ValueError('Checkpoint differs from the valid synthetic evaluation.')
    if sha256(a.previous/'synthetic_test.json')!=previous['synthetic_sha256']:
        raise ValueError('Prior synthetic test results changed.')
    model,checkpoint=transfer.frozen_model(a.checkpoint,'cuda',expected,factory=lambda:context_depth.model(a.depth))
    native_val=json.loads((a.previous/'synthetic_validation.json').read_text())
    if abs(native_val['per_feed']['B']['pixel_ap']-checkpoint['frozen_validation']['ap'])>1e-10:
        raise ValueError('Prior native validation does not reproduce the selected checkpoint.')
    protocol,snapshot=transfer.protocol_snapshot(a.real_data)
    proof=json.loads(a.decoder_check.read_text())
    if (snapshot['protocol_sha256']!=old['real_snapshot']['protocol_sha256'] or not proof['passed']
        or proof['protocol_sha256']!=snapshot['protocol_sha256']
        or len(proof['checks'])!=2
        or any(not c['passed'] or c['adapter_source_sha256']!=sha256(transfer.__file__) for c in proof['checks'])):
        raise ValueError('Frozen human cohort or official-decoder proof differs.')
    for item in protocol['human']:
        for name in ['power','mask','context']:
            if sha256(a.real_data/item[name])!=protocol['cache_file_sha256'][item[name]]:
                raise ValueError('Frozen human cache changed.')
    raw_files=sorted({item['block']+'.raw.npy' for item in protocol['human']})
    inventory={name:sha256(a.raw_root/name) for name in raw_files}
    for item in protocol['human']:
        if inventory[item['block']+'.raw.npy']!=protocol['raw_file_sha256'][item['block']]:
            raise ValueError('Raw source differs from the original frozen human protocol.')
    for i,index in enumerate([0,-1]):
        if proof['checks'][i]['raw_sha256']!=inventory[protocol['human'][index]['block']+'.raw.npy']:
            raise ValueError('Official decoder proof belongs to a different raw input.')
    stats={name:((a.raw_root/name).stat().st_size,(a.raw_root/name).stat().st_mtime_ns) for name in raw_files}
    a.output.mkdir(parents=True)
    for name in ['synthetic_test.json','synthetic_validation.json']:
        shutil.copy2(a.previous/name,a.output/name)
    correction=dict(reason='Packed raw axes are integration,antenna,frequency,time_sample,feed; select final feed axis before time reconstruction.',
        previous_preflight_sha256=sha256(a.previous/'preflight.json'),decoder_check_sha256=sha256(a.decoder_check),
        no_retraining=True,synthetic_results_reused=True,local_preprocessing='Float32 before normalization, matching the official training loader.')
    preflight=dict(passed=True,checkpoint=checkpoint,real_snapshot=snapshot,source_overlap=old['source_overlap'],
        manifest_sha256=old['manifest_sha256'],correction=correction,raw_sources_sha256=inventory,requested_depth=a.depth,
        implementation_sha256={'transfer_evaluation.py':sha256(transfer.__file__),'context_depth.py':sha256(context_depth.__file__),
                               'rescore_real_context.py':sha256(__file__)})
    write_json(a.output/'preflight.json',preflight)
    selections={}
    def context(item,pol):
        file=a.raw_root/(item['block']+'.raw.npy')
        # Verify cached local feeds independently of the context reconstruction.
        from cs163_rfi.weak_data import raw_view,local_power
        stored=np.load(a.real_data/item['power'],allow_pickle=False)
        if not np.array_equal(local_power(raw_view(file),item['antenna']),stored):
            raise ValueError('Raw/cached local power differ.')
        mean,ants=transfer.raw_context(file,item['antenna'],pol,count=10)
        selections[f"{item['key']}_p{pol}"]=ants.tolist()
        return mean
    kwargs=dict(cohort='all_human',approve_all_human=True,device='cuda',
        source_groups={v['key']:'source_event_seen' if v['event_overlap'] else 'source_event_unseen' for v in old['source_overlap']['items']})
    real=transfer.evaluate_real(model,a.real_data,protocol,context,**kwargs)
    write_json(a.output/'real_external.json',dict(**real,physical_context_antennas=selections))
    if a.include_all96:
        secondary=transfer.evaluate_real(model,a.real_data,protocol,
            lambda item,pol:np.load(a.real_data/item['context'],allow_pickle=False)[pol],**kwargs)
        write_json(a.output/'real_external_all96_secondary.json',secondary)
    for name,stat in stats.items():
        f=a.raw_root/name
        if (f.stat().st_size,f.stat().st_mtime_ns)!=stat:raise ValueError('Raw source changed during inference.')
    if sha256(a.checkpoint)!=expected:raise ValueError('Checkpoint changed during inference.')
    write_json(a.output/'complete.json',dict(passed=True,checkpoint_sha256=expected,
        preflight_sha256=sha256(a.output/'preflight.json'),synthetic_sha256=sha256(a.output/'synthetic_test.json'),
        real_sha256=sha256(a.output/'real_external.json'),correction=correction))
    print('Corrected real transfer complete:',a.depth,real['pooled']['pixel_ap'],flush=True)


if __name__=='__main__':main()
