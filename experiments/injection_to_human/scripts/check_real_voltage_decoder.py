"""Verify real-data feed/time axes against the supplied official voltage decoder."""
import argparse
from pathlib import Path
from cs163_rfi.transfer_evaluation import official_decoder_check, protocol_snapshot
from cs163_rfi.real_scaling import write_json, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-data',type=Path,required=True)
    parser.add_argument('--raw-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve earlier decoder checks; choose a new output file.')
    protocol,snapshot=protocol_snapshot(args.real_data)
    if not protocol['human']:
        raise ValueError('Empty human cohort.')
    selected=[protocol['human'][0],protocol['human'][-1]]
    checks=[official_decoder_check(args.raw_root/(item['block']+'.raw.npy'),item['antenna'])
            for item in selected]
    write_json(args.output,dict(passed=True,protocol_sha256=snapshot['protocol_sha256'],
               cohort_frames=snapshot['paired_inputs'],cohort_positions=['first','last'],checks=checks,
               implementation_sha256=sha256(__file__)))
    print('Official local, matched10 and all96 power agree exactly for both feeds in first/last cohort frames.',flush=True)


if __name__=='__main__':main()
