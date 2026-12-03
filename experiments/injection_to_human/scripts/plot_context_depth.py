"""Plot the completed controlled depth comparison and recorded epoch curves."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from cs163_rfi import paths


def main():
    root=paths.RESULTS_DIR/'context_depth_v1'
    gate=json.loads((root/'complete.json').read_text())
    if not gate['passed'] or gate['test_used']:
        raise ValueError('A completed validation-only comparison is required.')
    table=pd.read_csv(root/'comparison.csv').sort_values('depth')
    if table.depth.tolist()!=[2,4,8]:raise ValueError('Incomplete depth comparison.')
    fig,ax=plt.subplots(figsize=(6,3.7),layout='constrained')
    table.set_index('depth')[['train_ap','validation_ap']].plot.bar(ax=ax,rot=0)
    ax.set(ylim=(0,1),ylabel='Valid-pixel AP',xlabel='3×3 convolution depth')
    fig.suptitle('Fixed robust normalization + axial/antenna context')
    ax.legend(['Static training AP','Validation AP'],loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    fig.savefig(root/'depth_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(9,8),layout='constrained',sharex='col',sharey='col')
    for row,depth in enumerate([2,4,8]):
        folder=root/f'depth_{depth}' if depth!=8 else paths.RESULTS_DIR/'injection_depth_ablation_v1/robust_context'
        h=pd.read_csv(folder/'history.csv')
        axes[row,0].plot(h.epoch,h.validation_ap)
        axes[row,0].set(title=f'Depth {depth}: validation AP',ylim=(0,1),xlabel='Epoch',ylabel='Pixel AP')
        axes[row,1].plot(h.epoch,h.online_train_bce,label='Online training')
        axes[row,1].plot(h.epoch,h.validation_bce,label='Epoch-end validation')
        axes[row,1].set(title=f'Depth {depth}: BCE',xlabel='Epoch',ylabel='BCE',yscale='log')
        axes[row,1].legend(fontsize=8)
    fig.suptitle('One seed; training BCE uses changing weights within each epoch')
    fig.savefig(root/'learning_curves.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
