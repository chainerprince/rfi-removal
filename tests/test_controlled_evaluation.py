import importlib.util,json,tempfile,unittest,os
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
os.environ.setdefault('RFI_NAME','evaluation-check');os.environ.setdefault('RFI_DATA_DIR',tempfile.gettempdir());os.environ.setdefault('RFI_CHECKPOINTS_ROOT',str(Path(tempfile.gettempdir())/'rfi-eval-test-checkpoints'))
P=Path(__file__).resolve().parents[1]/'scripts/evaluate_controlled_injection.py';spec=importlib.util.spec_from_file_location('controlled_eval_runner',P);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
from cs163_rfi.transfer_evaluation import normalize
class Checks(unittest.TestCase):
 def test_injection_snapshot_binds_prepared_inputs_not_recording_decoys(self):
  with tempfile.TemporaryDirectory() as tmp:
   output=Path(tmp);inputs=output/'injection_inputs';inputs.mkdir();(output/'validation').mkdir()
   for name in ['evaluation_config.json','validation_selection.json','validation/report.json']:(output/name).write_text('{}')
   primitive=output/'primitive.py';primitive.write_text('# fixture')
   records=[];rows=[];original=[]
   for recording in range(20):
    folder=output/f'recording{recording}';folder.mkdir()
    for name in ['recording.json','power.npy','rfi_mask.npy','ignore_mask.npy']:(folder/name).write_text(name+str(recording))
    (folder/'preparation.json').write_text('{"decoy":true}');(folder/'test.csv').write_text('decoy')
    records.append(dict(recording=recording,new_metadata_sha256=r.sha(folder/'recording.json'),array_sha256={name:dict(new_sha256=r.sha(folder/name)) for name in ['power.npy','rfi_mask.npy','ignore_mask.npy']}))
    for antenna in range(10):
     original.append(dict(recording_id=recording,antenna=antenna))
     for pol,feed in [(0,'B'),(1,'A')]:rows.append(dict(recording_id=recording,antenna=antenna,pol=pol,feed=feed,recording_path=str(folder),sample_id=f'{recording}_{antenna}_{pol}',normalization_source_signature='fixture'))
   protocol=output/'protocol.json';protocol.write_text(json.dumps(dict(records=records)))
   pd.DataFrame(rows).to_csv(inputs/'test.csv',index=False)
   (inputs/'preparation.json').write_text(json.dumps(dict(passed=True,helper_sha256=r.sha(P),manifest_sha256=r.sha(inputs/'test.csv'))))
   spec=dict(source_protocol=str(protocol),primitives=str(primitive));scope=[dict(arm='flat2')]
   with patch.object(r,'load',return_value=(spec,{},None,None,{},None)),patch.object(r,'validated_selection',return_value={}),patch.object(r,'scoring_scope',return_value=([],scope)),patch.object(r,'protocol_test_frame',return_value=pd.DataFrame(original)),patch.object(r.levels,'feature_source_signature',return_value='fixture'),patch.object(r.controlled,'sources',return_value={}),patch.object(r.controlled,'environment',return_value={}):
    snapshot=r.injection_snapshot(output)
    self.assertEqual(snapshot[5]['preparation'],r.sha(inputs/'preparation.json'));self.assertEqual(snapshot[5]['test_manifest'],r.sha(inputs/'test.csv'))
    for recording in range(20):
     (output/f'recording{recording}'/'preparation.json').write_text('{"changed_decoy":true}')
     (output/f'recording{recording}'/'test.csv').write_text('changed decoy')
    self.assertEqual(r.injection_snapshot(output)[5],snapshot[5])
    # The folder fix must retain native-asset validation.
    (output/'recording1'/'power.npy').write_text('changed asset')
    with self.assertRaisesRegex(ValueError,'asset'):r.injection_snapshot(output)
 def test_feed_specific_native_context_and_normalization(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);folder=root/'recording';folder.mkdir();raw=np.empty((8,96,16,2),dtype=np.uint8)
   for axis in range(96):raw[:,axis,:,0]=np.arange(16)+axis%20;raw[:,axis,:,1]=100+np.arange(16)*3+axis%20
   raw[:,[7,53],:,:]=255;np.save(folder/'power.npy',raw)
   truth=np.zeros_like(raw,dtype=bool);truth[2,2,4,0]=True;truth[3,2,6,1]=True;ignored=np.zeros_like(truth);ignored[0,:,:,1]=True
   for name,value in [('rfi_mask.npy',truth),('ignore_mask.npy',ignored)]:np.save(folder/name,np.packbits(value,axis=2))
   (folder/'recording.json').write_text(json.dumps({'bad_antennas':[7,53]}))
   base=pd.DataFrame([dict(sample_id='old_target',recording_id=0,recording_path=str(folder),antenna=2,station_index=2,pol=0,feed='B',use_antenna_mean=True,native_context_pol=0,native_context_path='/unused/B/cache',native_context_power_sha256=r.sha(folder/'power.npy'),native_context_metadata_sha256=r.sha(folder/'recording.json'),normalization_location='[999,999]',normalization_scale='[999,999]')])
   frame=r.native_test_features(base,root/'contexts',shape=(8,16));self.assertEqual(frame.feed.tolist(),['B','A']);self.assertEqual(frame.native_context_pol.tolist(),[0,1]);self.assertNotEqual(frame.native_context_path.iloc[0],frame.native_context_path.iloc[1]);self.assertNotEqual(frame.normalization_location.iloc[0],frame.normalization_location.iloc[1])
   dataset=r.HumanFlatImages(frame);x,y,valid=dataset[1]
   good=[axis for axis in range(96) if axis not in [7,53]];expected=raw[:,:,:,1][:,good,:].astype(np.float32).mean(axis=1)
   np.testing.assert_array_equal(np.load(frame.native_context_path.iloc[1]),expected)
   np.testing.assert_array_equal(x[0],normalize(raw[:,2,:,1].astype(np.float32))[0]);np.testing.assert_array_equal(x[1],normalize(expected)[0])
   self.assertTrue(y[0,3,6]);self.assertFalse(y[0,2,4]);self.assertFalse(valid[0,0].any())
   wrong=frame.iloc[[1]].copy();wrong['native_context_path']=frame.native_context_path.iloc[0];wrong['native_context_pol']=0;wrong['native_context_sha256']=frame.native_context_sha256.iloc[0];wrong['normalization_source_signature']=[r.levels.feature_source_signature(row) for row in wrong.itertuples()]
   with self.assertRaisesRegex(ValueError,'polarization'):r.HumanFlatImages(wrong)[0]
 def test_saved_best_last_metadata_both_families(self):
  config={'normalization':{'mode':'per-image-robust'},'seed':163}
  for family in ['encoder_levels','full_resolution_convolutions']:
   arm={'name':'model','family':family};identity={'arm':arm,'config':config}
   if family=='encoder_levels':identity.update(normalization=config['normalization'],seed=163)
   last={'identity':identity,'epoch':2,'history':[{'epoch':1,'validation_ap':.3},{'epoch':2,'validation_ap':.2}]}
   self.assertNotIn('arm',last);self.assertEqual(r.state_info(last,arm,config,'last'),(2,.2))
   normalized=dict(last,arm=last['identity']['arm']);self.assertEqual(normalized['arm'],arm);self.assertNotIn('arm',last)
   best={'arm':arm,'epoch':1}
   if family=='encoder_levels':best.update(data_config=config,normalization=config['normalization'],seed=163,validation_ap=.3)
   else:best.update(config=config,validation={'ap':.3})
   self.assertEqual(r.state_info(best,arm,config,'best'),(1,.3))
   bad=dict(last,identity=dict(identity,arm={'name':'wrong','family':family}))
   with self.assertRaises(ValueError):r.state_info(bad,arm,config,'last')
 def test_scope_is_validation_selected_and_deduplicated(self):
  models=[dict(arm=f'encoder{i}',family='encoder_levels',model_config={'family':'encoder_levels'}) for i in range(8)]
  models += [dict(arm=f'flat{depth}',family='full_resolution_convolutions',model_config={'family':'full_resolution_convolutions','depth':depth}) for depth in [2,4,8]]
  selection=dict(approved=True,human_used_for_selection=False,allowed_states=['best'],winners={'full_resolution_convolutions':{'arm':'flat4'}})
  human,injection=r.scoring_scope({'models':models},selection);self.assertEqual(len(human),10);self.assertEqual({x['arm'] for x in injection},{'flat4','flat8'})
  selection['winners']['full_resolution_convolutions']['arm']='flat8';human,injection=r.scoring_scope({'models':models},selection);self.assertEqual(len(human),9);self.assertEqual(len(injection),1);self.assertEqual(set(injection[0]['roles']),{'selected_flat','new8_reference'})
  selection['human_used_for_selection']=True
  with self.assertRaises(ValueError):r.scoring_scope({'models':models},selection)
 def test_submillimetric_order_reversal_is_flagged(self):
  rows=[]
  for family,count in [('encoder_levels',8),('full_resolution_convolutions',3)]:
   for i in range(count):
    for state in ['best','last']:
     value=.5-i*.02-(.001 if state=='last' else 0)
     rows.append(dict(arm=family+str(i),family=family,state=state,logit_ap=value,probability_ap=value,histogram_ap=value,histogram_minus_logit=0,levels=i+2,depth=i+2,parameters=i+1))
  self.assertEqual(r.validation_fidelity(rows)['order_differences'],[])
  rows[0]['logit_ap']=.4994;rows[1]['logit_ap']=.4996
  result=r.validation_fidelity(rows)
  self.assertTrue(any(item['kind']=='within_arm_saved_state_order' for item in result['order_differences']))
  self.assertEqual(result['material_score_differences'],[])
  rows[2]['logit_ap']=.4998
  self.assertTrue(any(item['kind']=='cross_arm_order' for item in r.validation_fidelity(rows)['order_differences']))
  rows[0].update(arm='z_shallow',levels=2,logit_ap=.5,probability_ap=.5,histogram_ap=.4999);rows[1].update(arm='z_shallow',levels=2)
  rows[2].update(arm='a_deep',levels=3,logit_ap=.5,probability_ap=.5,histogram_ap=.5);rows[3].update(arm='a_deep',levels=3)
  review=r.validation_fidelity(rows);self.assertEqual(review['rankings']['encoder_levels']['logit_ap'][0],'z_shallow');self.assertEqual(review['rankings']['encoder_levels']['histogram_ap'][0],'a_deep');self.assertTrue(review['order_differences'])
 def test_final_export_rejects_stale_human_provenance(self):
  with tempfile.TemporaryDirectory() as t:
   output=Path(t);(output/'human').mkdir();(output/'human_gate.json').write_text('{"allowed_arms":["encoder"]}')
   inputs={'canonical':'frozen'};codes={'helper':'frozen'};scope=[dict(arm='encoder',checkpoint_sha256='weight')]
   for name in ['point_report.json','ci_report.json']:(output/'human'/name).write_text(json.dumps(dict(input_hashes={'canonical':'changed'},code_hashes=codes)))
   api=SimpleNamespace(verify_human_gate=lambda *args:None)
   with patch.object(r,'load',return_value=({},None,None,None,None,api)),patch.object(r,'validated_selection',return_value={}),patch.object(r,'human_snapshot',return_value=({},None,api,None,None,scope,inputs,codes,{})):
    with self.assertRaisesRegex(ValueError,'provenance'):r.verify_final_aggregates(output)
 def test_export_never_bypasses_final_verification(self):
  with patch.object(r,'verify_final_aggregates',side_effect=ValueError('invalid final identity')),patch.object(r,'load',side_effect=AssertionError('must not publish')):
   with self.assertRaisesRegex(ValueError,'invalid final identity'):r.export_reports(Path('/unused'))
 def test_declared_metric_pin_rejected_before_execution(self):
  with self.assertRaisesRegex(ValueError,'Declared metric'):r.metric_preflight(Path('/unused'),'0'*64)
  with self.assertRaisesRegex(ValueError,'Declared metric'):r.configuration(None,None,None,None,None,None,None)
 def test_public_metric_backend_cpu_oracle(self):
  result=r.metric_oracle('cpu',4096);self.assertTrue(result['passed']);self.assertEqual(result['oracle_comparisons'],32);self.assertLess(result['maximum_absolute_error'],1e-12)
if __name__=='__main__':unittest.main()
