"""Plot published runtime measurements with explicit timing boundaries."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / 'results/publication_v1'
cnn = pd.read_csv(root / 'runtime_table.csv')
baseline = pd.read_csv(root / 'baseline_runtime_table.csv')
gpus = ['P100', 'V100', 'L40S', 'H200']

def values(frame, column, gpu_column):
    return [float(frame.loc[frame[gpu_column].str.contains(gpu), column].item()) for gpu in gpus]

series = [values(cnn, 'median_ms', 'gpu')]
for stage in ['raw_to_sk', 'raw_to_bandpass']:
    series.append(values(baseline[baseline.stage == stage], 'amortized_ms_per_feed_image', 'backend'))
fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(4)
for offset, y, label, color in zip([-0.25, 0, 0.25], series,
        ['CNN: forward latency, batch 1', 'SK: block time / 192', 'Bandpass: block time / 192'],
        ['#377eb8', '#e68632', '#4a9b63']):
    bars = ax.bar(x + offset, y, width=0.24, label=label, color=color)
    ax.bar_label(bars, labels=[f'{v:.2f}' if v >= 1 else f'{v:.3f}' for v in y], padding=3, fontsize=9)
ax.set(xticks=x, xticklabels=gpus, yscale='log', ylim=(0.04, 70),
       ylabel='Milliseconds per image / image equivalent (log scale)',
       title='CNN and statistical runtime measurements\nDifferent timing boundaries; lower is faster')
ax.legend(loc='upper right', fontsize=9)
ax.grid(axis='y', alpha=0.2)
ax.set_axisbelow(True)
fig.text(0.08, 0.055, 'CNN: prepared GPU input → dense logits; excludes preprocessing/transfers.\n'
         'SK / bandpass: raw host block → channel flags, including transfers; 192-image amortized throughput.\n'
         'Not a controlled end-to-end speed ranking. V100 measurements use different board variants.', fontsize=9)
fig.subplots_adjust(bottom=0.25, top=0.84, left=0.09, right=0.98)
fig.savefig(root / 'runtime_comparison.png', dpi=180)
