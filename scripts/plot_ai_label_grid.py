"""Rebuild concise architecture and transfer figures from private verified reports."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def name(candidate):
    model, width, depth = candidate.split('_')
    return f'{"U-Net" if model == "unet" else "CNN"} {width[1:]}/{depth[1:]}'


def plot(run):
    run = Path(run); selection = json.loads((run/'selection_frozen.json').read_text())
    finalists = json.loads((run/'finalists.json').read_text())
    rows = [json.loads(p.read_text()) for p in sorted(run.glob('*/screen_result.json'))]
    if len(rows) != 8 or any(r['identity'] != selection['identity'] for r in rows):
        raise ValueError('Need eight matching screened candidates.')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    x = np.arange(len(rows)); width = .38
    for offset, split in [(-.5, 'train'), (.5, 'validation')]:
        ax.bar(x+offset*width, [r[split]['pixel_ap'] for r in rows], width, label=split.capitalize())
    ax.set(xticks=x, xticklabels=[name(r['candidate']) for r in rows], ylabel='Pixel AP', ylim=(0, 1), title='Architecture grid')
    ax.tick_params(axis='x', labelrotation=30); ax.legend(frameon=False)
    fig.savefig(run/'architecture_grid.png', dpi=180); plt.close(fig)
    names = finalists['candidates']; fig, axes = plt.subplots(2, len(names), figsize=(10, 6), squeeze=False, layout='constrained')
    histories = {}
    for candidate in names:
        with (run/candidate/'history.csv').open() as stream: histories[candidate] = list(csv.DictReader(stream))
    maximum_epoch = max(int(row['epoch']) for history in histories.values() for row in history)
    losses = [float(row[split+'_bce']) for history in histories.values() for row in history for split in ('train', 'validation')]
    for column, candidate in enumerate(names):
        history = histories[candidate]
        for row, (metric, label) in enumerate([('pixel_ap', 'Pixel AP'), ('bce', 'BCE (log scale)')]):
            ax = axes[row, column]
            for split in ['train', 'validation']:
                ax.plot([int(r['epoch']) for r in history], [float(r[split+'_'+metric]) for r in history], label=split.capitalize())
            ax.set(xlabel='Epoch', ylabel=label, xlim=(0, maximum_epoch))
            if row == 0: ax.set(title=name(candidate), ylim=(0, 1))
            else:
                ax.set_yscale('log'); ax.set_ylim(min(losses)*.8, max(losses)*1.2)
            ax.legend(frameon=False)
    fig.suptitle('Training and validation'); fig.savefig(run/'learning_curves.png', dpi=180); plt.close(fig)
    candidate = selection['candidates'][0]
    result = json.loads((run/candidate/'final_result.json').read_text())
    human = json.loads((run/'human_test_result.json').read_text())
    if human['identity'] != selection['identity'] or human['candidate'] != candidate:
        raise ValueError('Human results do not match the frozen winner.')
    labels = ['AI train', 'AI validation', 'Human B', 'Human A', 'Human pooled']
    values = [result['train']['pixel_ap'], result['validation']['pixel_ap'],
              human['per_feed'][0]['ap'], human['per_feed'][1]['ap'], human['pooled']['pixel_ap']]
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained'); bars = ax.bar(labels, values)
    ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set(title='Selected-model performance', ylabel='Pixel AP', ylim=(0, 1.08))
    fig.savefig(run/'selected_model.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', type=Path, required=True)
    plot(parser.parse_args().run)
