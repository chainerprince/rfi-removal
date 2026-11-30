import importlib.util,json,tempfile,unittest,os
os.environ.setdefault("RFI_NAME","controlled-check")
os.environ.setdefault("RFI_DATA_DIR","/private/tmp")
os.environ.setdefault("RFI_CHECKPOINTS_ROOT","/private/tmp/rfi-controlled-test-checkpoints")
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from cs163_rfi import run_rfi_levels_experiment as levels,depth_ablation
from cs163_rfi import controlled_injection_data as prep
from cs163_rfi import controlled_injection as training

class Checks(unittest.TestCase):
 def test_development_only_and_full_historical_layouts(self):
  development=pd.DataFrame([{'split':split,'original_position':index} for index,split in enumerate(['train']*2000+['validation']*200)])
  full=pd.concat([development,pd.DataFrame([{'split':'test','original_position':2200+i} for i in range(200)])],ignore_index=True)
  for original in [development,full]:
   selected,counts=prep.development_rows(original);pd.testing.assert_frame_equal(selected.reset_index(drop=True),development)
   self.assertEqual(selected.original_position.tolist(),list(range(2200)));self.assertEqual(counts.get('test',0),len(original)-2200)
  for invalid in [development.iloc[:-1],full.iloc[:-1],full.assign(split='test'),pd.concat([development,pd.DataFrame([{'split':None,'original_position':2200}])],ignore_index=True)]:
   with self.assertRaises(ValueError):prep.development_rows(invalid)
 def test_mapping_preserves_physical_identity_and_order(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);old=root/'old';new=root/'new';a=old/'recordings/00000';b=new/'recordings/00000';a.mkdir(parents=True);b.mkdir(parents=True)
   old_meta=dict(antenna_index=[73,4,92],bad_antennas=[],shape=[4096,3,384,2]);new_meta=dict(antenna_index=list(reversed(range(96))),bad_antennas=[0],shape=[4096,96,384,2])
   (a/'recording.json').write_text(json.dumps(old_meta));(b/'recording.json').write_text(json.dumps(new_meta))
   rows=[dict(sample_id='historic_b',recording_id=0,recording_path=str(a),antenna=1,station_index=4,pol=0,feed='B',split='train'),dict(sample_id='historic_a',recording_id=0,recording_path=str(a),antenna=0,station_index=73,pol=0,feed='B',split='train')]
   receipt=dict(old_metadata_sha256=levels.file_hash(a/'recording.json'),new_metadata_sha256=levels.file_hash(b/'recording.json'),physical_target_mapping=[dict(old_axis=1,physical_antenna=4,new_axis=91),dict(old_axis=0,physical_antenna=73,new_axis=22)],context_good_axes=list(range(1,96)),byte_exact=True,full_scene_metadata_parity=True,split='train')
   mapped,identity=prep.map_frame(pd.DataFrame(rows),old,new,{0:receipt});self.assertEqual(mapped.antenna.tolist(),[91,22]);self.assertEqual(mapped.station_index.tolist(),[4,73]);self.assertEqual(mapped.sample_id.tolist(),['historic_b','historic_a']);self.assertEqual(mapped.context_good_count.tolist(),[95,95]);self.assertTrue(identity)
   wrong=pd.DataFrame(rows);wrong.loc[0,'station_index']=73
   with self.assertRaises(ValueError):prep.map_frame(wrong,old,new,{0:receipt})
 def test_flat_adapter_matches_frozen_arithmetic(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);folder=root/'recording';folder.mkdir()
   rng=np.random.default_rng(163);raw=rng.integers(0,256,size=(8,96,16,2),dtype=np.uint8);np.save(folder/'power.npy',raw)
   y=raw>200;ignore=np.zeros_like(y);ignore[0]=True
   for name,value in [('rfi_mask.npy',y),('ignore_mask.npy',ignore)]:np.save(folder/name,np.packbits(value,axis=2))
   (folder/'recording.json').write_text(json.dumps(dict(bad_antennas=[7,53])))
   good=[i for i in range(96) if i not in [7,53]];mean=np.zeros((8,16),dtype=np.float32)
   for axis in good:mean+=raw[:,axis,:,0]
   mean/=len(good);path=root/'context_0.npy';np.save(path,mean)
   q=np.percentile(mean,[25,50,75]);context=dict(mean=float(q[1]),std=max(float((q[2]-q[0])/1.3489795003921634),1.))
   params=dict(parameters={'s':depth_ablation.robust_parameters(raw[:,2,:,0])},context_parameters={'0':context})
   frame=pd.DataFrame([dict(sample_id='s',recording_id=0,recording_path=str(folder),antenna=2,pol=0,use_antenna_mean=True,native_context_path=str(path),native_context_pol=0,native_context_sha256=levels.file_hash(path),native_context_power_sha256=levels.file_hash(folder/'power.npy'),native_context_metadata_sha256=levels.file_hash(folder/'recording.json'))]);frame['normalization_source_signature']=[levels.feature_source_signature(row) for row in frame.itertuples()]
   candidate=training.FlatImages(frame,params)
   with patch.object(depth_ablation,'cache_root',lambda:root), patch.object(depth_ablation.original,'read_arrays',levels.read_arrays):
    reference=depth_ablation.Images(frame,params,None,True,True)
    for actual,expected in zip(candidate[0],reference[0]):torch.testing.assert_close(actual,expected,rtol=0,atol=0)
 def test_original_masked_loss_and_gradient_parity(self):
  for family,reference in [('encoder_levels',levels.masked_loss),('full_resolution_convolutions',depth_ablation.original.masked_loss)]:
   for partial in [False,True]:
    torch.manual_seed(163);truth=torch.rand(1,1,8,8)>.5;valid=torch.ones_like(truth,dtype=torch.bool)
    if partial:valid[:,:,:,::3]=False
    first=torch.randn(1,1,8,8,requires_grad=True);second=first.detach().clone().requires_grad_(True)
    actual=training.model_loss({'family':family},first,truth.float(),valid);expected=reference(second,truth.float(),valid)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0);actual.backward();expected.backward();torch.testing.assert_close(first.grad,second.grad,rtol=0,atol=0)
 def test_graph_parity_rejects_changed_forward(self):
  class Shift(torch.nn.Conv2d):
   def forward(self,x):return super().forward(x)+.001
  reference=torch.nn.Conv2d(2,1,1);candidate=Shift(2,1,1);candidate.load_state_dict(reference.state_dict())
  with self.assertRaisesRegex(ValueError,'forward graph'):training.graph_parity(reference,candidate)
 def test_approval_receipts_reject_bad_native_pilot(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'run_config.json').write_text('{}')
   source={'package':'frozen'};environment={'torch':'fixture'}
   arms=[{'name':str(i),'family':'encoder_levels'} for i in range(11)];initial={str(i):dict(initial_state_sha256='weights',first_epoch_order_sha256='order',synthetic_graph_parity={'passed':True}) for i in range(11)}
   config=dict(arms=arms,initialization=initial,precision_by_family={'encoder_levels':{'cudnn_tf32':False,'matmul_tf32':False}})
   with patch.object(training,'inputs',return_value=(config,{},{})),patch.object(training,'sources',return_value=source),patch.object(training,'environment',return_value=environment):
    training.approve(root);self.assertTrue((root/'profile_gate.json').exists());self.assertFalse((root/'launch_gate.json').exists())
    models=[dict(precision={'cudnn_tf32':False,'matmul_tf32':False},optimizer_changed_parameters=True,arm=str(i),initial_state_sha256='weights',first_epoch_order_sha256='order',input_shape=[1,2,4096,384],output_shape=[1,1,4096,384],finite_gradients=True,loss_before=1.,loss_after=.5) for i in range(11)]
    receipt=dict(passed=True,run_config_sha256=levels.file_hash(root/'run_config.json'),sources=source,environment=environment,models=models)
    (root/'native_preflight.json').write_text(json.dumps(receipt));training.approve(root,True);self.assertTrue((root/'launch_gate.json').exists())
    receipt['models'][3]['loss_after']=2.;(root/'native_preflight.json').write_text(json.dumps(receipt))
    with self.assertRaisesRegex(ValueError,'optimizer'):training.approve(root,True)
 def test_factory_and_sampler_are_repeatable(self):
  for arm in [dict(a,family='encoder_levels') for a in levels.model_arms(8,True)]+[dict(family='full_resolution_convolutions',depth=d) for d in [2,4,8]]:
   training.seed();a=training.state_sha(training.build_model(arm));training.seed();b=training.state_sha(training.build_model(arm));self.assertEqual(a,b)
  self.assertEqual(training.sampler_sha(),training.sampler_sha())
  generator=torch.Generator().manual_seed(163)
  loader=torch.utils.data.DataLoader(torch.arange(2000),batch_size=1,shuffle=True,generator=generator,num_workers=0)
  expected=np.asarray([int(batch[0]) for batch in loader],dtype=np.int64)
  import hashlib
  self.assertEqual(training.sampler_sha(),hashlib.sha256(expected.tobytes()).hexdigest())
if __name__=='__main__':unittest.main()
