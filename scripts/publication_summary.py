"""Build concise publication tables and figures from verified aggregate results."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from cs163_rfi import paths


def main():
    root=paths.RESULTS_DIR/'publication_v1'
    transfer=json.loads((root/'transfer_summary.json').read_text())
    baseline=json.loads((root/'baseline_comparison.json').read_text())
    if baseline['checkpoint_sha256']!=transfer['verification']['checkpoint_sha256']:
        raise ValueError('Baseline and transfer weights differ.')
    rows=[]
    for feed,section in [('B',baseline['feeds']['B']),('A',baseline['feeds']['A']),('pooled',baseline['pooled'])]:
        for method,values in section['splits']['test']['methods'].items():
            rows.append(dict(feed=feed,method={'model':'Global CNN','sk':'Spectral kurtosis','bandpass':'Bandpass'}[method],
                pixel_ap=values.get('pixel_ap',values.get('binary_score_ap')),
                score_source='probability scores' if method=='model' else 'flag outputs',
                precision=values['precision'],recall=values['recall'],false_positive_rate=values['false_positive_rate']))
    b=pd.DataFrame(rows);b.to_csv(root/'synthetic_baseline_table.csv',index=False)
    rows=[]
    for dataset,key in [('Injection test','synthetic_test'),('Real external, matched10','real_external'),
                        ('Real external, all96 secondary','real_external_all96_secondary')]:
        for feed in ['B','A','pooled']:
            v=transfer[key]['pooled'] if feed=='pooled' else transfer[key]['per_feed'][feed]
            rows.append(dict(dataset=dataset,feed=feed,**v))
    t=pd.DataFrame(rows);t.to_csv(root/'transfer_table.csv',index=False)
    runtimes=[]
    for file in sorted((root/'runtime').glob('*.json')):
        v=json.loads(file.read_text())
        if v['checkpoint_sha256']!=baseline['checkpoint_sha256']:raise ValueError('Runtime weights differ.')
        runtimes.append(dict(gpu=v['gpu'],median_ms=v['latency']['median_ms'],p95_ms=v['latency']['p95_ms'],
            images_per_second=1000/v['latency']['median_ms'],peak_memory_mib=v['peak_allocated_bytes']/2**20))
    r=pd.DataFrame(runtimes).sort_values('median_ms');r.to_csv(root/'runtime_table.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    pooled=b[b.feed=='pooled']
    for ax,metric,title in zip(axes,['precision','recall'],['Precision','Recall']):
        ax.bar(pooled.method,pooled[metric],color=['#2577a9','#d68b35','#709467'])
        ax.set(ylim=(0,1),title=title,ylabel=metric);ax.tick_params(axis='x',rotation=15)
    fig.suptitle('Injection test: operating points (different FPRs)')
    fig.savefig(root/'synthetic_baselines.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
    primary=t[t.dataset!='Real external, all96 secondary'].pivot(index='feed',columns='dataset',values='pixel_ap').reindex(['B','A','pooled'])
    primary.plot.bar(ax=ax,color=['#c77c45','#2577a9'],rot=0)
    ax.set(ylim=(0,1),ylabel='Pixel AP',xlabel='Feed',title='Global CNN: identical weights on injection and real data')
    ax.legend(title=None);fig.savefig(root/'sim2real.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
    ax.barh(r.gpu,r.median_ms,color='#2577a9');ax.set(xlabel='Median forward latency per polarized image (ms)',title='Batch 1, FP32, TF32 disabled')
    ax.invert_yaxis();fig.savefig(root/'gpu_runtime.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
