"""Evaluate the validation-selected contextual depth, with immutable weights."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from cs163_rfi import paths, transfer_evaluation
from cs163_rfi.real_scaling import sha256, write_json
from cs163_rfi.transfer_evaluation import protocol_snapshot


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--real-data',type=Path,required=True)
    p.add_argument('--raw-root',type=Path,required=True)
    p.add_argument('--transfer-output',type=Path,help='Verified transfer folder; defaults to the corrected axes-v2 namespace.')
    a=p.parse_args()
    private=paths.CHECKPOINT_DIR/'context_depth_v1'
    public=paths.RESULTS_DIR/'context_depth_v1'
    selected=json.loads((private/'selection.json').read_text())
    if selected['selected_on']!='synthetic_validation_only' or selected['test_used_for_selection']:
        raise ValueError('Selection must be frozen without human or synthetic test metrics.')
    if selected['recipe_sha256']!=sha256(public/'recipe.json'):
        raise ValueError('Selection recipe changed.')
    recipe=json.loads((public/'recipe.json').read_text())
    if sha256(a.manifest)!=recipe['manifest_sha256']:
        raise ValueError('Transfer manifest differs from the selected training recipe.')
    _,snapshot=protocol_snapshot(a.real_data)
    reference=json.loads((paths.RESULTS_DIR/'publication_v1/transfer_summary.json').read_text())
    if snapshot['protocol_sha256']!=reference['cohort']['protocol_sha256']:
        raise ValueError('Human protocol differs from the original frozen 132-frame snapshot.')
    checkpoint=Path(selected['checkpoint'])
    if sha256(checkpoint)!=selected['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed.')
    subprocess.run([sys.executable,str(paths.REPO_ROOT/'scripts/plot_context_depth.py')],check=True)
    output=a.transfer_output if a.transfer_output is not None else private/'selected_transfer_axes_v2'
    complete=output/'complete.json'
    if not output.exists():
        subprocess.run([sys.executable,str(paths.REPO_ROOT/'scripts/verify_context_depth.py')],check=True)
        verification=json.loads((public/'verification.json').read_text())
        if not verification['passed'] or verification['recipe_sha256']!=selected['recipe_sha256']:
            raise ValueError('Independent depth verification failed.')
        subprocess.run([sys.executable,str(paths.REPO_ROOT/'scripts/publication_transfer.py'),
            '--checkpoint',str(checkpoint),'--checkpoint-sha256',selected['checkpoint_sha256'],
            '--context-depth',str(selected['selected_depth']),'--manifest',str(a.manifest),
            '--real-data',str(a.real_data),'--raw-root',str(a.raw_root),'--output',str(output),
            '--approve-all-human'],check=True,cwd=paths.REPO_ROOT)
    if not complete.is_file():
        raise ValueError('Incomplete prior transfer exists; inspect it before a new attempt.')
    gate=json.loads(complete.read_text()); preflight=json.loads((output/'preflight.json').read_text())
    if not gate['passed'] or sha256(output/'preflight.json')!=gate['preflight_sha256']:
        raise ValueError('Transfer completion/provenance failed.')
    if (preflight['checkpoint']['sha256']!=selected['checkpoint_sha256']
        or preflight['manifest_sha256']!=sha256(a.manifest)
        or preflight['real_snapshot']['protocol_sha256']!=snapshot['protocol_sha256']):
        raise ValueError('Completed transfer belongs to different inputs/weights.')
    if preflight.get('implementation_sha256',{}).get('transfer_evaluation.py')!=sha256(transfer_evaluation.__file__):
        raise ValueError('Completed transfer uses a stale real-data adapter; rerun in a new corrected output folder.')
    verification=json.loads((public/'verification.json').read_text())
    if (not verification['passed'] or verification['recipe_sha256']!=selected['recipe_sha256']
        or verification['implementation_sha256']!=sha256(paths.REPO_ROOT/'scripts/verify_context_depth.py')):
        raise ValueError('Independent verification source or recipe differs.')
    rows=[]; summary={}
    for domain,file in [('synthetic','synthetic_test.json'),('real','real_external.json')]:
        if sha256(output/file)!=gate[domain+'_sha256']:
            raise ValueError('Transfer metrics changed after verification.')
        v=json.loads((output/file).read_text())
        summary[domain]={k:v[k] for k in ('per_feed','pooled','source_strata','label_caveat','A_interpretation') if k in v}
        for feed in ['B','A','pooled']:
            metrics=v['pooled'] if feed=='pooled' else v['per_feed'][feed]
            rows.append(dict(domain=domain,feed=feed,**metrics))
    safe_selection={k:v for k,v in selected.items() if k!='checkpoint'}
    write_json(public/'selected_transfer.json',dict(passed=True,selection=safe_selection,
        verification_sha256=sha256(public/'verification.json'),
        correction={k:v for k,v in preflight.get('correction',{}).items() if k in {
            'reason','previous_preflight_sha256','decoder_check_sha256','no_retraining',
            'synthetic_results_reused','local_preprocessing'}},
        synthetic=summary['synthetic'],real=summary['real'],
        human_frames=preflight['real_snapshot']['paired_inputs'],real_images_per_feed=66,
        synthetic_test_images_per_feed=200,
        source_overlap={k:v for k,v in preflight['source_overlap'].items() if k!='items'},
        caveat='Human filled-box proxy versus injected pixel truth; B-trained weights applied to A separately. Primary context10; no test-based model selection.'))
    table=pd.DataFrame(rows);table.to_csv(public/'selected_transfer.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,3.7),layout='constrained')
    table.pivot(index='feed',columns='domain',values='pixel_ap').reindex(['B','A','pooled']).plot.bar(ax=ax,rot=0)
    ax.set(ylim=(0,1),ylabel='Valid-pixel AP',title=f"Validation-selected contextual depth {selected['selected_depth']}")
    fig.savefig(public/'selected_transfer.png',dpi=180);plt.close(fig)
    print('Selected frozen-model transfer verified and summarized.',flush=True)


if __name__=='__main__':main()
