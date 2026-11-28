"""Plot the verified original-synthetic checkpoint transfer aggregates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import json
from cs163_rfi import paths
from cs163_rfi.synthetic_transfer import load_results

root=paths.RESULTS_DIR/'original_synthetic_transfer'
s=load_results(root)
train=json.loads((root/'training_evaluation.json').read_text())
if (not train['passed'] or not train['no_training'] or train['images']!=1000
    or train['checkpoint_sha256']!=s['checkpoint_sha256']):
    raise ValueError('Training AP is not from the same frozen Global CNN.')
rows=[dict(dataset='Synthetic train',feed='X',context_antennas=10,pixel_ap=train['pixel_ap']),dict(dataset='Synthetic validation',feed='X',context_antennas=10,pixel_ap=s['synthetic_reference']['validation_ap']),
      dict(dataset='Synthetic test',feed='X',context_antennas=10,pixel_ap=s['synthetic_reference']['pixel_ap'])]
for key,count,label in [('real_external',96,'Real'),('real_external_matched10_secondary',10,'Real, matched10')]:
    for feed in ['B','A','pooled']:
        value=s[key]['pooled'] if feed=='pooled' else s[key]['per_feed'][feed]
        rows.append(dict(dataset=label,feed=feed,context_antennas=count,pixel_ap=value['pixel_ap']))
pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False)
fig,ax=plt.subplots(figsize=(6.4,3.8))
values=[train['pixel_ap'],s['synthetic_reference']['validation_ap'],s['synthetic_reference']['pixel_ap'],s['real_external']['pooled']['pixel_ap']]
bars=ax.bar(['Synthetic\ntrain','Synthetic\nvalidation','Synthetic\ntest','Real'],values,color=['#377eb8','#377eb8','#377eb8','#e68632'])
ax.bar_label(bars,fmt='%.4f',padding=3)
ax.set(ylim=(0,1.05),ylabel='Pixel AP',title='Transfer performance')
ax.spines[['top','right']].set_visible(False)
fig.tight_layout();fig.savefig(root/'comparison.png',dpi=180)
