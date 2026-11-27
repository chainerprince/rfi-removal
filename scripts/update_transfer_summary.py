"""Publish corrected real aggregates while preserving verified synthetic results."""
import argparse
import json
from pathlib import Path
import shutil
from cs163_rfi import paths,transfer_evaluation
from cs163_rfi.real_scaling import sha256,write_json


def compact(v):
    keys=['cohort','training_feed','per_feed','pooled','source_strata','A_interpretation','label_caveat']
    return {k:v[k] for k in keys if k in v}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corrected',type=Path,required=True)
    p.add_argument('--decoder-check',type=Path,required=True)
    a=p.parse_args();root=paths.RESULTS_DIR/'publication_v1'
    summary=json.loads((root/'transfer_summary.json').read_text())
    gate=json.loads((a.corrected/'complete.json').read_text())
    preflight=json.loads((a.corrected/'preflight.json').read_text())
    if not gate['passed'] or gate['checkpoint_sha256']!=summary['verification']['checkpoint_sha256']:
        raise ValueError('Correction uses different weights or is incomplete.')
    for name,key in [('preflight.json','preflight_sha256'),('synthetic_test.json','synthetic_sha256'),('real_external.json','real_sha256')]:
        if sha256(a.corrected/name)!=gate[key]:raise ValueError('Correction output changed: '+name)
    proof=json.loads(a.decoder_check.read_text())
    if (not proof['passed'] or proof['protocol_sha256']!=summary['cohort']['protocol_sha256']
        or preflight['real_snapshot']['protocol_sha256']!=summary['cohort']['protocol_sha256']
        or preflight['implementation_sha256']['transfer_evaluation.py']!=sha256(transfer_evaluation.__file__)
        or preflight['correction']['decoder_check_sha256']!=sha256(a.decoder_check)):
        raise ValueError('Decoder/cohort/adapter provenance differs.')
    native=json.loads((a.corrected/'synthetic_test.json').read_text())
    for feed in ['B','A']:
        if native['per_feed'][feed]!=summary['synthetic_test']['per_feed'][feed]:
            raise ValueError('Synthetic scores must remain unchanged.')
    real=json.loads((a.corrected/'real_external.json').read_text())
    if len(real['images'])!=132:raise ValueError('Incomplete real cohort.')
    summary['real_external']=compact(real)
    summary['real_external_all96_secondary']=compact(json.loads((a.corrected/'real_external_all96_secondary.json').read_text()))
    summary['verification']={k:gate[k] for k in ['passed','checkpoint_sha256','preflight_sha256','synthetic_sha256','real_sha256']}
    summary['raw_context_correction']=dict(gate['correction'],official_decoder_verified=True,raw_sources_verified=True)
    write_json(root/'transfer_summary.json',summary)
    shutil.copy2(a.decoder_check,root/'real_decoder_verification.json')
    print('Corrected reference aggregates published; weights and synthetic metrics unchanged.')


if __name__=='__main__':main()
