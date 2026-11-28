"""Original checkpoint and fixed-normalization identity must fail closed."""
import json
from pathlib import Path
import tempfile
import unittest
from cs163_rfi.synthetic_transfer import load_frozen,load_results,NORMALIZATION,CHECKPOINT_SHA,PROTOCOL_SHA

class Checks(unittest.TestCase):
    def test_reject_other_checkpoint_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint=Path(folder)/'wrong.pt';checkpoint.write_bytes(b'not the original synthetic model')
            with self.assertRaisesRegex(ValueError,'Checkpoint fingerprint differs'):
                load_frozen(checkpoint,Path(folder)/'missing.json')
    def test_clean_report_cohort_and_normalization_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/'transfer_summary.json'
            report=dict(passed=True,checkpoint_sha256=CHECKPOINT_SHA,protocol_sha256=PROTOCOL_SHA,
                        normalization=NORMALIZATION,human_frames=132,labelled_images_per_feed={'B':66,'A':66},primary_context_antennas=96,synthetic_reference=dict(validation_ap=0.8136752436019359,pixel_ap=0.900366957839281))
            arm=dict(per_feed={p:dict(pixel_ap=.2,positive_pixels=1,negative_pixels=9) for p in ['B','A']},pooled=dict(pixel_ap=.2,positive_pixels=2,negative_pixels=18))
            report.update(real_external=arm,real_external_matched10_secondary=arm)
            file.write_text(json.dumps(report));self.assertTrue(load_results(file)['passed'])
            report['normalization']=dict(NORMALIZATION,local_std=1.)
            file.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'identity/cohort'):load_results(file)

if __name__=='__main__':unittest.main()
