"""Verify frozen-model batch benchmarks and plot latency, throughput and memory."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cs163_rfi.inference_benchmark import file_sha256

root=Path(__file__).resolve().parents[1]/'results/publication_v1'
sizes=[1,20,50,100,200,500]
names={'p100':'P100','v100':'V100','nvidia_l40s':'L40S','nvidia_h200':'H200'}
rows=[]; reports=[]
for folder,label in names.items():
    base=root/'batch_runtime'/folder
    gate=json.loads((base/'complete.json').read_text())
    if not gate['passed'] or gate['batch_sizes']!=sizes:
        raise ValueError('Incomplete sweep: '+folder)
    for batch in sizes:
        r=json.loads((base/f'batch_{batch:04d}.json').read_text())
        if r['batch_size']!=batch or label.lower() not in r['gpu'].lower():
            raise ValueError('GPU or batch mismatch')
        if r['status'] not in ['passed','out_of_memory']:
            raise ValueError('Unknown benchmark status')
        if r['warmup']!=20 or r['iterations']!=100:
            raise ValueError('Timing protocol changed')
        if r['source_sha256']!=file_sha256(root.parents[1]/'src/cs163_rfi/batch_inference_benchmark.py'):
            raise ValueError('Benchmark source changed')
        if r['checkpoint_sha256']!=gate['checkpoint_sha256'] or r['input_sha256']!=gate['input_sha256']:
            raise ValueError('Completion fingerprint mismatch')
        if r['input_shape'] != [batch,2,4096,384] or r['output_shape'] != [batch,1,4096,384]:
            raise ValueError('Native shape changed')
        reports.append(r)
        row=dict(gpu=label,batch_size=batch,status=r['status'],device_memory_gib=r['device_memory_bytes']/2**30,
                 peak_allocated_gib=r['peak_allocated_bytes']/2**30)
        if r['status']=='passed':
            if not r['correctness']['all_images_checked'] or len(r['samples_ms'])!=100:
                raise ValueError('Missing numerical/timing verification')
            median=float(np.median(r['samples_ms']))
            if (not np.isfinite(r['samples_ms']).all() or min(r['samples_ms'])<=0
                or median!=r['batch_latency']['median_ms']
                or not np.isclose(median/batch,r['amortized_ms_per_image'])
                or not np.isclose(1000*batch/median,r['images_per_second'])):
                raise ValueError('Latency units disagree')
            row.update(median_batch_ms=median,p95_batch_ms=r['batch_latency']['p95_ms'],
                       amortized_ms_per_image=r['amortized_ms_per_image'],images_per_second=r['images_per_second'])
        rows.append(row)
for key in ['checkpoint_sha256','input_sha256','source_sha256','precision','deterministic_algorithms','cudnn_benchmark']:
    if len({r[key] for r in reports})!=1:
        raise ValueError('Protocol mismatch: '+key)
historical=json.loads(next((root/'runtime').glob('*.json')).read_text())
for key in ['checkpoint_sha256','input_sha256']:
    if reports[0][key] != historical[key]:
        raise ValueError('Differs from original batch-one benchmark: '+key)
table=pd.DataFrame(rows)
table.to_csv(root/'batch_runtime_table.csv',index=False)
proof=dict(passed=True,requested_batch_sizes=sizes,hardware=list(names.values()),
    measured_configurations=sum(r['status']=='passed' for r in reports),
    out_of_memory_configurations=sum(r['status']=='out_of_memory' for r in reports),
    checkpoint_sha256=reports[0]['checkpoint_sha256'],input_sha256=reports[0]['input_sha256'],
    source_sha256=reports[0]['source_sha256'],
    artifacts={str(p.relative_to(root)):file_sha256(p) for p in sorted((root/'batch_runtime').glob('*/*.json'))},
    model_sources={name:file_sha256(root.parents[1]/'src/cs163_rfi'/name) for name in ['depth_ablation.py','context_models.py','inference_benchmark.py']})
(root/'batch_runtime_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
fig,axes=plt.subplots(1,3,figsize=(13.5,4.8))
for gpu in names.values():
    arm=table[(table.gpu==gpu)&(table.status=='passed')]
    for ax,column in zip(axes,['amortized_ms_per_image','images_per_second','peak_allocated_gib']):
        ax.plot([sizes.index(int(b)) for b in arm.batch_size],arm[column],marker='o',label=gpu)
for ax,title,ylabel in zip(axes,['Time per image','Throughput','Peak allocated GPU memory'],
        ['Median batch time / batch size (ms)','Images / second','GiB']):
    ax.set(title=title,xlabel='Batch size',ylabel=ylabel,xticks=range(len(sizes)),xticklabels=sizes)
    ax.grid(alpha=.2)
axes[0].set_yscale('log')
axes[0].set_yticks([5,10,20,30], labels=['5','10','20','30'])
axes[0].set_ylim(4.8,30)
axes[0].minorticks_off()
axes[1].legend(fontsize=8)
oom=[]
for gpu in names.values():
    values=table[(table.gpu==gpu)&(table.status=='out_of_memory')].batch_size.tolist()
    if values:oom.append(gpu+': '+', '.join(map(str,values)))
fig.suptitle('Frozen eight-layer CNN: FP32 native-resolution batch scaling')
fig.text(.06,.06,'Out of memory (no timing): '+'; '.join(oom),fontsize=8)
fig.text(.06,.02,'Repeated frozen input; forward only; excludes preprocessing, transfers and batching wait. Each batch checked against batch-one logits.',fontsize=8)
fig.tight_layout(rect=(0,.12,1,.95))
fig.savefig(root/'batch_runtime.png',dpi=180)
print(table.to_string(index=False))

# A single-panel version keeps labels readable in the presentation outline.
fig,ax=plt.subplots(figsize=(8,4.8))
for gpu in names.values():
    arm=table[(table.gpu==gpu)&(table.status=='passed')]
    ax.plot([sizes.index(int(b)) for b in arm.batch_size],arm.images_per_second,marker='o',label=gpu)
ax.set(title='CNN batching: throughput changes little',xlabel='Batch size',ylabel='Images / second (higher is faster)',
       xticks=range(len(sizes)),xticklabels=sizes,ylim=(0,190))
ax.legend(loc='lower right',fontsize=9)
ax.grid(alpha=.2)
fig.text(.1,.06,'Largest successful requested batch: P100/V100 20; L40S 50; H200 200.\n'
         'Batch 500: out of memory on every GPU. FP32, forward only; repeated frozen input.',fontsize=9)
fig.subplots_adjust(left=.11,right=.98,bottom=.25,top=.88)
fig.savefig(root/'batch_runtime_outline.png',dpi=180)
