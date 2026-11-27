"""Create a read-only background index aligned with the kit's RFI event pools.

Original files are never edited. The private catalog assigns each background
event to its RFI-template event pool; events absent there retain their original
background pool. Files/directories are linked, not copied or modified.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def align(source,destination,pools_file=None):
    source=Path(source).resolve(strict=True);destination=Path(destination).resolve()
    assert destination!=source and source not in destination.parents
    if pools_file is None:
        from dsa110_rfi import CENSUS
        pools_file=CENSUS/'catalog/pools.json'
    pools_file=Path(pools_file)
    pools=json.loads(pools_file.read_text())['events']
    with (source/'backgrounds.csv').open() as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;rows=list(reader)
    kept=[]
    for original in rows:
        row=dict(original);row['original_split']=row['split'];row['split']=pools.get(row['event'],row['split'])
        assert row['split'] in ['train','val','test']
        kept.append(row)
    columns=list(columns)+['original_split']
    roles={split:{r['event'] for r in kept if r['split']==split}|{event for event,pool in pools.items() if pool==split} for split in ['train','val','test']}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        assert not roles[a]&roles[b],f'Joint event overlap: {a}/{b}'
    counts=Counter(r['split'] for r in kept)
    assert all(counts[s]>0 for s in ['train','val','test']),counts
    if destination.exists():raise ValueError('Refusing to replace an existing background index.')
    destination.mkdir(parents=True)
    with (destination/'backgrounds.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(kept)
    for name in ['known','noise','meta','antennas.csv']:
        if (source/name).exists():(destination/name).symlink_to(source/name,target_is_directory=(source/name).is_dir())
    for row in kept:
        name=row['id']+'.raw.npy';assert (source/name).is_file()
        (destination/name).symlink_to(source/name)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(strategy='One canonical event assignment: RFI-template event pools take precedence; other events retain their original background split.',
        source_background_catalog_sha256=digest(source/'backgrounds.csv'),rfi_pools_sha256=digest(pools_file),
        original_counts=dict(Counter(r['split'] for r in rows)),retained_counts=dict(counts),
        retained_events={s:sorted({r['event'] for r in kept if r['split']==s}) for s in ['train','val','test']},
        reassigned_backgrounds=sum(r['split']!=r['original_split'] for r in kept))
    (destination/'alignment.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--destination',type=Path,required=True)
    args=p.parse_args();align(args.source,args.destination)
