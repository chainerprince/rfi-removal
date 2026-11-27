"""Confirm the actual seed jobs use the frozen data, normalization and supplied settings."""
import json
from cs163_rfi import paths
from cs163_rfi.real_scaling import sha256,write_json
root=paths.CHECKPOINT_DIR/'injection_depth_v1';public=paths.RESULTS_DIR/'injection_depth_v1'
r=json.loads((public/'recipe.json').read_text());expected=r['settings'];audit=json.loads((root/'audit.json').read_text())
for seed in expected['SEEDS']:
    folder=root/f'seed_{seed}';cfg=json.loads((folder/'config.json').read_text())
    assert cfg['seeds']==[seed] and cfg['arms']==expected['ARMS']
    for field,key in [('epochs','MAX_EPOCHS'),('min_epochs','MIN_EPOCHS'),('patience','PATIENCE'),('min_delta','MIN_AP_IMPROVEMENT'),('lr','LR'),('target_fpr','TARGET_FPR'),('pol','POL'),('retained_antennas','ANTENNAS')]:assert cfg[field]==expected[key]
    assert cfg['normalization']==audit['normalization']
    assert cfg['manifest_sha256']==r['dataset_catalog_sha256']
    assert sha256(folder/'resolved_manifest.csv')==sha256(root/'resolved_manifest.csv')
write_json(public/'production_config_verification.json',dict(passed=True,seeds_checked=expected['SEEDS'],identical_data_and_normalization=True,supplied_hyperparameters_preserved=True,fingerprint=r['fingerprint']))
print('All three actual production configurations and full sample manifests match the frozen protocol.',flush=True)
