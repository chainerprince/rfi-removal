"""Scientific checks for pooled native-baseline comparison exports."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from sklearn.metrics import average_precision_score
from cs163_rfi.statistical_comparison import (
    histogram, average_precision, calibrate, mask_counts, binary_average_precision,
    compare, inspect_saved_baselines, native_baseline_image, verify_regenerated_recording, compare_prepared_histograms,
)


class ComparisonChecks(unittest.TestCase):
    def test_ap_ties_pooling_and_ignored_pixels(self):
        y=np.array([1,0,1,0,1,0],bool)
        v=np.array([1,1,1,1,0,0],bool)
        p=np.array([.9,.9,.2,.1,1.,0.])
        h=histogram(p,y,v)
        self.assertAlmostEqual(average_precision(h),average_precision_score(y[v],p[v]))
        np.testing.assert_array_equal(h,histogram(p[:3],y[:3],v[:3])+histogram(p[3:],y[3:],v[3:]))
        c=mask_counts(p>=.5,y,v)
        self.assertAlmostEqual(binary_average_precision(c),average_precision_score(y[v],(p[v]>=.5)))

    def test_budget_ties_and_absent_positives(self):
        y=np.array([0,0,0,1],bool);v=np.ones(4,bool)
        h=histogram(np.array([.5,.5,.1,.8]),y,v)
        cut=calibrate(h,.34)
        self.assertLessEqual(h[1,cut:].sum()/h[1].sum(),.34)
        self.assertGreater(h[1,cut-1:].sum()/h[1].sum(),.34)
        self.assertIsNone(average_precision(np.array([[0,0],[1,2]])))
        with self.assertRaises(ValueError): calibrate(np.zeros((2,3)),.1)

    def test_boolean_and_shape_contract(self):
        with self.assertRaises(ValueError): histogram(np.array([.1]),np.array([1]),np.array([True]))
        with self.assertRaises(ValueError): mask_counts(np.array([True]),np.array([True,False]),np.array([True]))
        with self.assertRaises(ValueError): histogram(np.array([np.nan]),np.array([True]),np.array([True]))

    def test_native_saved_adapter_uses_official_expansion_and_requires_provenance(self):
        shape=(4,2,3,2)
        masks={name:np.zeros(shape[1:],bool) for name in ('sk','bandpass')}
        masks['sk'][1,2,0]=True
        rec=dict(power=np.zeros(shape,np.uint8),metadata={'version':'2.0'},baselines=masks)
        def flagger(recording,method):
            return np.broadcast_to(recording['baselines'][method][None],shape)
        provenance=dict(baselines_sha256='a'*64,flagging_sha256='b'*64)
        out=native_baseline_image(rec,antenna=1,pol=0,flagger=flagger,kit_provenance=provenance)
        self.assertEqual(out['capability'],'binary_only')
        self.assertTrue(out['arrays']['sk_mask'][:,2].all())
        with self.assertRaisesRegex(ValueError,'hashes'):
            native_baseline_image(rec,antenna=1,pol=0,flagger=flagger,kit_provenance={})
        del rec['baselines']
        with self.assertRaisesRegex(ValueError,'No saved'):
            native_baseline_image(rec,antenna=1,pol=0,flagger=flagger,kit_provenance=provenance)

    def test_regeneration_rejects_changed_label_despite_identical_power(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);shape=(4,2,3,2)
            p=np.zeros(shape,np.uint8);y=np.zeros(shape,bool)
            metadata=dict(version='2.0',background={},generator={},events=[],antenna_index=[0,1],
                          dt_s=1.,frequency_hz=[3,2,1],label_noise_fraction=.01)
            (root/'recording.json').write_text(json.dumps(metadata))
            np.save(root/'power.npy',p)
            for name in ('rfi_mask','ignore_mask'):np.save(root/(name+'.npy'),np.packbits(y,axis=2))
            rec=dict(power=p,metadata=metadata,rfi_mask=y.copy(),ignore_mask=y.copy())
            self.assertTrue(verify_regenerated_recording(rec,root)['verified'])
            rec['rfi_mask'][0,0,0,0]=True
            with self.assertRaisesRegex(ValueError,'rfi_mask'):
                verify_regenerated_recording(rec,root)

    def test_prepared_join_common_pixels_and_shared_b_cutoff(self):
        import hashlib
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[];records=[];histograms={}
            for recording,split in enumerate(('validation','test')):
                directory=root/str(recording);directory.mkdir()
                shape=(2,1,2,2);power=np.zeros(shape,np.uint8)
                truth=np.zeros(shape,bool);truth[1]=True
                valid=np.ones(shape,bool)
                np.save(directory/'power.npy',power)
                np.save(directory/'rfi_mask.npy',np.packbits(truth,axis=2))
                np.save(directory/'ignore_mask.npy',np.packbits(~valid,axis=2))
                (directory/'recording.json').write_text('{}')
                baseline=root/(str(recording)+'.npz')
                np.savez(baseline,sk=np.ones(shape[1:],bool),bandpass=np.zeros(shape[1:],bool))
                records.append(dict(sample_id=recording,split='val' if split=='validation' else 'test',
                    output=str(baseline),output_sha256=sha(baseline),verification={'verified':True},retained_antenna_index=[0],
                    input_recording_metadata_sha256=sha(directory/'recording.json')))
                for pol in (0,1):
                    key=f'{split}_{recording}_0_{pol}'
                    # A's validation negatives are stronger than B's; never recalibrate on A.
                    p=np.array([[.1,.2],[.8,.9]]) if pol==0 else np.full((2,2),.95)
                    histograms[key]=histogram(p,truth[:,0,:,pol],valid[:,0,:,pol])
                    rows.append(dict(key=key,split=split,recording_id=recording,
                        recording_path=str(directory),antenna=0,pol=pol))
            archive=root/'histograms.npz';np.savez(archive,**histograms)
            manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(checkpoint_sha256='c'*64,rows=rows)))
            report=root/'report.json';report.write_text(json.dumps(dict(status='complete',
                provenance=dict(baselines_sha256='a'*64,flagging_sha256='b'*64),records=records)))
            result=compare_prepared_histograms(manifest,archive,report,root/'result.json',0.)
            self.assertEqual(result['feeds']['A']['model_cutoff_bin'],result['feeds']['B']['model_cutoff_bin'])
            self.assertEqual(result['feeds']['A']['splits']['validation']['methods']['model']['false_positive_rate'],1.)
            self.assertEqual(result['pooled']['splits']['test']['images'],2)
            prepared=json.loads(report.read_text())
            for record in prepared['records']:record['output']=Path(record['output']).name
            report.write_text(json.dumps(prepared))
            with self.assertRaisesRegex(ValueError,'baseline-root'):
                compare_prepared_histograms(manifest,archive,report,root/'missing-root.json',0.)
            redacted=compare_prepared_histograms(manifest,archive,report,root/'redacted.json',0.,baseline_root=root)
            self.assertEqual(redacted['pooled'],result['pooled'])
            histograms[rows[0]['key']][0,0]+=1;np.savez(archive,**histograms)
            with self.assertRaisesRegex(ValueError,'do not share'):
                compare_prepared_histograms(manifest,archive,report,root/'bad.json',0.,baseline_root=root)

    def test_manifest_threshold_uses_validation_and_binary_capability(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); y=np.array([0,0,1,1],bool);v=np.ones(4,bool)
            rows=[]
            for split,p in [('validation',[.1,.2,.8,.9]),('test',[.99,.99,.1,.1])]:
                mask=np.array([0,0,1,0],bool)
                np.savez(root/(split+'.npz'),truth=y,valid=v,model_probability=np.array(p),sk_mask=mask,bandpass_mask=mask)
                rows.append(dict(path=split+'.npz',split=split,feed='B',image_id=split))
            manifest=dict(version=1,baseline_source='dsa110_rfi_native_v2',baseline_provenance={'test_fixture':True},checkpoint_sha256='a'*64,rows=rows)
            path=root/'manifest.json';path.write_text(json.dumps(manifest))
            result=compare(path,root/'result.json',0)
            feed=result['feeds']['B']
            self.assertEqual(feed['splits']['validation']['methods']['model']['false_positive_rate'],0.)
            self.assertEqual(feed['splits']['test']['methods']['model']['false_positive_rate'],1.)
            self.assertIsNone(feed['splits']['test']['methods']['sk']['continuous_pixel_ap'])
            self.assertEqual(inspect_saved_baselines(root/'missing.npz')['capability'],'missing')
            manifest['rows'][1]['image_id']='validation';path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'Duplicate'): compare(path,root/'bad.json')


if __name__=='__main__': unittest.main()
