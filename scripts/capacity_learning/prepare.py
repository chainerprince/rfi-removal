"""Reuse the frozen human snapshot/cache without touching prior data or pseudo masks."""
import json
import os
from pathlib import Path
import shutil
from cs163_rfi import paths
from cs163_rfi.capacity_pseudo import folders, recipe
from cs163_rfi.real_scaling import sha256, write_json
from cs163_rfi.weak_data import assert_isolation

source=Path(os.environ['RFI_WEAK_SOURCE_DIR']);data,output,checkpoints=folders()
assert data.resolve()!=source.resolve()
data.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
protocol=json.loads((source/'protocol_private.json').read_text());assert_isolation(protocol)
previous=json.loads((paths.RESULTS_DIR/'weak_pseudo_v1/recipe.json').read_text())
assert sha256(source/'protocol_private.json')==previous['data_sha256'],'Original frozen protocol changed.'
for name in ['cache','pairs','human_snapshot','blocks.csv']:
    target=data/name
    if target.exists() or target.is_symlink():assert target.resolve()==(source/name).resolve()
    else:target.symlink_to(source/name,target_is_directory=(source/name).is_dir())
file=data/'protocol_private.json'
if file.exists():assert sha256(file)==sha256(source/'protocol_private.json')
else:shutil.copy2(source/'protocol_private.json',file)
for name,digest in protocol['cache_file_sha256'].items():assert sha256(data/name)==digest
for name,digest in protocol['annotation_sha256'].items():assert sha256(data/'human_snapshot'/f'{int(name):04d}.json')==digest
shutil.copy2(paths.RESULTS_DIR/'weak_pseudo_v1/data_protocol.json',output/'data_protocol.json')
frozen=recipe(data,output,Path(os.environ['RFI_MODEL_REFERENCE']))
for key,value in previous['config'].items():
    assert frozen['config'][key]==(16 if key=='base' else value),(key,'Non-model setting changed.')
write_json(output/'data_reuse.json',dict(passed=True,fingerprint=frozen['fingerprint'],frozen_protocol_sha256=sha256(file),cached_files_verified=len(protocol['cache_file_sha256']),same_human_snapshot_splits_normalization_and_candidates=True,old_pseudo_masks_reused=False))
print('Frozen inputs reused; pseudo masks will be generated separately for this policy.',flush=True)
