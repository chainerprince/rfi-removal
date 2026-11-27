"""Plot completed scaling results; never fills unfinished sizes with invented scores."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import pandas as pd
from cs163_rfi import paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=paths.RESULTS_DIR/'real_polarisation_scaling')
    args=parser.parse_args();rows=[]
    for size in [100,200,500,1000,2000]:
        file=args.results/f'n_{size:04d}'/'result.json'
        if not file.exists():continue
        result=json.loads(file.read_text())
        row={'training_images':size,'best_epoch':result['best_epoch'],'epochs':result['epochs'],
             'validation_ap':result['validation_ap'],'status':result['status'],
             **{'test_'+k:v for k,v in result['test_pooled'].items()}}
        for pol,value in enumerate(result['test_per_polarisation']):
            row[f'test_ap_pol{pol}']=value['ap']
        rows.append(row)
    if not rows:raise SystemExit('No completed results yet.')
    table=pd.DataFrame(rows).sort_values('training_images')
    table.to_csv(args.results/'completed_results.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for column,label,style in [('test_ap','Pooled AP','o-'),('test_ap_pol0','Feed B AP','.--'),('test_ap_pol1','Feed A AP','.--')]:
        axes[0].plot(table.training_images,table[column],style,label=label)
    for column,label in [('test_precision','Precision'),('test_recall','Recall'),('test_f1','F1')]:
        axes[1].plot(table.training_images,table[column],'o-',label=label)
    for ax in axes:
        ax.set_xscale('log');ax.set_xticks(table.training_images,table.training_images.astype(str))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('Training images (two feeds per image)');ax.set_ylim(0,1);ax.grid(alpha=.25);ax.legend()
    axes[0].set_ylabel('Injected-test average precision');axes[1].set_ylabel('Injected-test score')
    fig.suptitle('Fixed 100-image injected test; validation-selected checkpoints and cutoffs; one seed',fontsize=10)
    fig.savefig(args.results/'scaling_scores.png',dpi=180)
    print(table.to_string(index=False))


if __name__=='__main__':main()
