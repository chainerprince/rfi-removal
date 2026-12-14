"""Published label identity, portable paths and retraining integration."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from cs163_rfi.final_model import frame_digest, cohort_digest, sha256

ROOT=Path(__file__).resolve().parents[1]


def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class PortableLabels(unittest.TestCase):
    def test_all_labels_and_frozen_cohort_keep_original_names(self):
        data=ROOT/'data/human_labels';m=json.loads((data/'manifest.json').read_text());b=json.loads((data/'benchmark.json').read_text())
        self.assertEqual(len(m['frames']),134);self.assertEqual(len(b['frames']),132)
        self.assertEqual(sum(f['decision']=='uncertain' for f in m['frames']),2)
        boxes=json.loads((data/'boxes.json').read_text())
        for f in m['frames']:
            self.assertEqual(f['filename'],f"{f['frame_id']:04d}.png")
            sidecar=json.loads((data/'annotations'/Path(f['filename']).with_suffix('.json')).read_text())
            self.assertEqual(sidecar,f);self.assertEqual(boxes[f['filename']],f['boxes'])
            self.assertNotIn('/resnick',json.dumps(f));self.assertNotIn('token',f)
        self.assertTrue(all(f['decision']!='uncertain' for f in b['frames']))
        fingerprint=cohort_digest([(f['key'],f['array_sha256']) for f in b['frames']])
        self.assertEqual(fingerprint,b['cohort_sha256'])
        self.assertEqual(fingerprint,json.loads((ROOT/'models/final_cnn.json').read_text())['human_reference']['cohort_sha256'])

    def test_box_pixel_centres_and_container_independent_identity(self):
        prepare=script('prepare_model_data')
        mask=prepare.human_mask([[1.5,2.5,3.5,4.5]])
        expected=np.zeros((4096,384),bool);expected[1:3,2:4]=True
        np.testing.assert_array_equal(mask,expected)
        x=np.zeros((4,8,8),np.float32);y=np.zeros((2,8,8),bool);valid=np.ones_like(y)
        a=frame_digest(x,y,valid);self.assertEqual(a,frame_digest(x.copy(),y.copy(),valid.copy()))
        y[0,0,0]=True;self.assertNotEqual(a,frame_digest(x,y,valid))
        self.assertEqual(cohort_digest([('b','2'),('a','1')]),cohort_digest([('a','1'),('b','2')]))

    def test_relative_configuration_ignores_current_directory(self):
        env=dict(os.environ,RFI_NAME='path-test',RFI_DATA_DIR='data/example',RFI_CHECKPOINTS_ROOT='model_checkpoints')
        with tempfile.TemporaryDirectory() as temp:
            result=subprocess.run([sys.executable,'-c',
                'from cs163_rfi import paths; print(paths.DATA_DIR); print(paths.CHECKPOINTS_ROOT)'],
                cwd=temp,env=env,text=True,capture_output=True,check=True)
        self.assertEqual(result.stdout.splitlines(),[str(ROOT/'data/example'),str(ROOT/'model_checkpoints')])

    def test_selected_architecture_retraining_never_reads_human_test(self):
        retrain=script('retrain_final_model')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);rows=[]
            for i,split in enumerate(['train','validation','human_test']):
                x=np.random.default_rng(i).normal(size=(4,8,8)).astype(np.float32)
                y=np.zeros((2,8,8),bool);y[0,2:6,2:6]=True;v=np.zeros_like(y);v[0]=True
                xf=root/f'x{i}.npy';mf=root/f'y{i}.npz';np.save(xf,x)
                np.savez(mf,target=np.packbits(y,axis=-1),valid=np.packbits(v,axis=-1))
                rows.append(dict(key=str(i),group=f'date{i}',split=split,input=xf.name,mask=mf.name,
                                 input_sha256=sha256(xf),mask_sha256=sha256(mf)))
            protocol=root/'protocol.json';protocol.write_text(json.dumps(dict(passed=True,records=rows)))
            plan=json.loads((ROOT/'configs/final_cnn_retrain.json').read_text())
            plan['screen']['epochs_per_candidate']=1
            plan['finalists'].update(max_total_epochs=2,minimum_total_epochs=2)
            pf=root/'plan.json';pf.write_text(json.dumps(plan))
            (root/'x2.npy').unlink();(root/'y2.npz').unlink()
            retrain.retrain(protocol,pf,root/'run',device='cpu',workers=0,shape=(8,8))
            selected=json.loads((root/'run/reports/selection_frozen.json').read_text())
            self.assertFalse(selected['test_used_for_selection'])
            self.assertEqual(selected['candidates'],['cnn_b16_d4'])
            self.assertTrue((root/'run/checkpoints/cnn_b16_d4/best.pt').is_file())
            from cs163_rfi.final_model import load_model
            model, metadata=load_model(root/'run/inference.pt',require_original=False)
            self.assertEqual(model.cut_bin,metadata['cut_bin'])
            with self.assertRaises(ValueError):load_model(root/'run/inference.pt')


if __name__=='__main__':unittest.main()
