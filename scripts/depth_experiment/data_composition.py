"""Aggregate train/validation recording metadata; no test-label inspection or sample identities."""
import pandas as pd
from cs163_rfi import paths
root=paths.RESULTS_DIR/'injection_depth_v1'
table=pd.read_csv(paths.INJECTION_DATA_DIR/'dataset.csv');development=table[table.split.isin(['train','val'])]
family=development.groupby(['split','rfi_type']).size().rename('recordings').reset_index();family.to_csv(root/'recording_family_counts.csv',index=False)
rows=[]
for (split,family),group in development.groupby(['split','rfi_type']):
    for column in ['reference_power_ratio','peak_power_ratio','labelled_fraction','ignored_fraction','changed_fraction']:
        values=pd.to_numeric(group[column],errors='coerce').dropna()
        if values.empty:continue
        rows.append(dict(split=split,family=family,field=column,recordings=len(group),nonmissing=len(values),median=values.median(),q25=values.quantile(.25),q75=values.quantile(.75)))
pd.DataFrame(rows).to_csv(root/'recording_metadata_summary.csv',index=False)
print('Saved train/validation-only recording-level composition and strength summaries.')
