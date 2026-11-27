"""Summarize native statistical latencies separately from CNN batch-one timing."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from cs163_rfi import paths


def main():
    root=paths.RESULTS_DIR/'publication_v1'
    files=sorted((root/'baseline_runtime').glob('*.json'))
    if len(files)!=5:raise ValueError('Require CPU and all four GPU reports.')
    reports=[json.loads(p.read_text()) for p in files]
    if {v['device'] for v in reports}!={'cpu','cuda'}:raise ValueError('Missing CPU or GPU results.')
    if sum(v['device']=='cuda' for v in reports)!=4:raise ValueError('Require four GPU models.')
    if len({v['gpu'] for v in reports if v['device']=='cuda'})!=4:
        raise ValueError('GPU models must be distinct.')
    for key in ['raw_sha256','cnn_input_sha256','recording_metadata_sha256','dataset_catalog_sha256']:
        if len({v['input_provenance'][key] for v in reports})!=1:raise ValueError('Inputs differ: '+key)
    for key in ['baseline_source_sha256','implementation_sha256']:
        if len({v[key] for v in reports})!=1:raise ValueError('Implementation differs: '+key)
    for method in ['sk','bandpass']:
        if len({v['mask_parity_with_cpu'][method]['output_sha256'] for v in reports})!=1:
            raise ValueError('Baseline flags differ across hardware.')
    cnn=[json.loads(p.read_text()) for p in (root/'runtime').glob('*.json')]
    if len(cnn)!=4 or {v['input_sha256'] for v in cnn}!={reports[0]['input_provenance']['cnn_input_sha256']}:
        raise ValueError('CNN and statistical benchmark observations differ.')
    rows=[]
    for v in reports:
        if not v['passed'] or not all(x['exact'] for x in v['mask_parity_with_cpu'].values()):
            raise ValueError('Unverified baseline mask parity.')
        if v['native_images_per_block']!=192 or v['iterations']!=20 or v['warmup']!=5:
            raise ValueError('Timing protocol differs.')
        backend=v['gpu'] if v['device']=='cuda' else 'CPU (one thread)'
        for stage,stats in v['stages'].items():
            t=stats['full_block']
            rows.append(dict(backend=backend,stage=stage,median_block_ms=t['median_ms'],
                p95_block_ms=t['p95_ms'],amortized_ms_per_feed_image=stats['amortized_ms_per_polarized_image'],
                native_images_per_block=192,samples=t['samples'],cpu=v['cpu']))
    table=pd.DataFrame(rows);table.to_csv(root/'baseline_runtime_table.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for ax,stages,title in [(axes[0],['raw_to_sk','raw_to_bandpass'],'Host raw block → compact host flags'),
                            (axes[1],['sk_rules','bandpass_rules'],'Prepared moments → compact host flags')]:
        view=table[table.stage.isin(stages)].pivot(index='backend',columns='stage',values='median_block_ms')
        view.plot.barh(ax=ax,logx=True)
        ax.set(title=title,xlabel='Median wall time per 192-feed-image block (ms)',ylabel='')
        ax.legend(['Bandpass','SK'],fontsize=8)
    fig.suptitle('Official statistical baselines; CNN batch-one forward latency is reported separately')
    fig.savefig(root/'baseline_runtime.png',dpi=180);plt.close(fig)
    print('Five verified runtime reports summarized.',flush=True)


if __name__=='__main__':main()
