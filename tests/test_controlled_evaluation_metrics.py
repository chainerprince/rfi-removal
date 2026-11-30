import importlib.util,unittest,copy,tempfile
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from cs163_rfi import exact_metrics as ap
s=importlib.util.spec_from_file_location('controlled_metrics_test',str(Path(__file__).resolve().parents[1]/'scripts/controlled_evaluation_metrics.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Checks(unittest.TestCase):
 def test_metric_runtime_hash_gate(self):
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'metric.py';path.write_text('VALUE=163')
   with self.assertRaises(ValueError):m.load_pinned_backend(path,'0'*64)
   self.assertEqual(m.load_pinned_backend(path,m.file_sha(path)).VALUE,163)
 def test_masked_native_order_and_sigmoid_fidelity(self):
  data=[]
  for i in range(2):
   z=torch.arange(12,dtype=torch.float32).reshape(3,4)-5+i
   y=(z%3==0).float()[None];v=(z%2==0)[None];data.append((torch.stack([z,z*0]),y,v))
  truth=np.concatenate([y[0].numpy().astype(bool)[v[0].numpy()] for x,y,v in data]);lengths=[int(v.sum()) for x,y,v in data];offsets=np.r_[0,np.cumsum(lengths)]
  logits=np.empty(len(truth),np.float32);prob=np.empty_like(logits)
  class Model(torch.nn.Module):
   def forward(self,x):return x[:,:1]
  h=m.collect_masked(Model(),data,offsets,truth,logits,'cpu',prob)
  expected=np.concatenate([x[0].numpy()[v[0].numpy()] for x,y,v in data])
  np.testing.assert_array_equal(logits,expected);np.testing.assert_array_equal(prob,torch.tensor(expected).sigmoid().numpy())
  self.assertEqual(h[0].sum(),truth.sum());self.assertEqual(h.sum(),len(truth))
  bad=truth.copy();bad[0]=~bad[0]
  with self.assertRaises(ValueError):m.collect_masked(Model(),data,offsets,bad,logits,'cpu')
 def test_streaming_all_pixels_partitions(self):
  rng=np.random.default_rng(163);scores=rng.integers(-3,4,1007).astype(np.float32);truth=rng.integers(0,2,len(scores)).astype(bool)
  for chunk in [1,17,4096]:
   r=m.streaming_ap(truth,scores,chunk_size=chunk)
   self.assertTrue(r['all_pixels_processed']);self.assertEqual(r['valid_pixels'],len(scores));self.assertEqual(r['positive_pixels'],truth.sum())
   self.assertAlmostEqual(r['pixel_ap'],average_precision_score(truth,scores),places=14)
 def test_shared_event_draws_and_point_parity(self):
  rng=np.random.default_rng(163);groups=np.repeat(np.arange(12),12);truth=np.tile(np.array([1,0]*6,bool),12);scores=rng.normal(size=len(truth)).astype(np.float32)
  pixels=np.bincount(groups);positive=np.bincount(groups[truth],minlength=12);draws=m.event_draws(pixels,repeats=1000)
  arms={'one':ap.prepare_group_threshold_ap(scores,truth,groups,12),'two':ap.prepare_group_threshold_ap(-scores,truth,groups,12)}
  points={'one':average_precision_score(truth,scores),'two':average_precision_score(truth,-scores)}
  result=m.event_intervals(arms,points,pixels,positive,draws)
  for arm in arms:self.assertLess(result[arm]['point_reproduction_error'],1e-12);self.assertEqual(result[arm]['valid_bootstrap_draws'],1000);self.assertIsNone(result[arm]['ci_limitation'])
  np.testing.assert_array_equal(draws,np.random.default_rng(163).multinomial(12,np.ones(12)/12,size=1000))
  wrong=dict(points);wrong['one']+=.01
  with self.assertRaises(ValueError):m.event_intervals(arms,wrong,pixels,positive,draws)
 def test_pinned_backend_tensor_multiplicities(self):
  backend=m.load_pinned_backend(Path(ap.__file__),'10ca445e19615b5e20134dcdb542c6e4044bcf541a639e2efa94b4ff96835dce')
  scores=np.array([-1.,0.,0.,2.],np.float32);truth=np.array([0,1,0,1],bool);groups=np.array([0,0,1,1]);stats={'x':backend.prepare_group_threshold_ap(scores,truth,groups,2)}
  point={'x':average_precision_score(truth,scores)};draws=m.event_draws(np.array([2,2]))
  result=m.event_intervals(stats,point,np.array([2,2]),np.array([1,1]),draws)
  self.assertLess(result['x']['point_reproduction_error'],1e-12);self.assertIsNotNone(result['x']['ci_limitation'])
  wrong={'x':point['x']+.01}
  with self.assertRaises(ValueError):m.event_intervals(stats,wrong,np.array([2,2]),np.array([1,1]),draws)
 def test_predeclared_human_and_injection_scope(self):
  proposal=m.plan();self.assertEqual(proposal['human']['models'],[9,10]);self.assertEqual(proposal['human']['queries'],[54,60]);self.assertEqual(proposal['injection_test']['models'],[1,2]);self.assertNotIn('root',str(proposal).lower())
 def test_sparse_guard_and_negative_only_event_not_dropped(self):
  scores=np.array([-20,-10,0,1],np.float32);truth=np.array([0,0,0,1],bool);groups=np.array([0,0,1,1]);pixels=np.array([2,2]);positive=np.array([0,1]);draws=m.event_draws(pixels)
  stats={'a':ap.prepare_group_threshold_ap(scores,truth,groups,2)};points={'a':average_precision_score(truth,scores)}
  r=m.event_intervals(stats,points,pixels,positive,draws)['a'];self.assertIsNone(r['low95']);self.assertIsNotNone(r['ci_limitation']);self.assertEqual(r['source_events'],2);self.assertLess(r['point_reproduction_error'],1e-12)
  r=m.event_intervals(stats,points,pixels,positive,draws,min_events=2,min_positive_events=1,min_finite=950)['a']
  self.assertGreater(r['undefined_draws'],0);self.assertLess(r['valid_bootstrap_draws'],950);self.assertIsNone(r['low95'])
 def rows(self):
  result=[]
  for i in range(11):
   family='encoder_levels' if i<8 else 'full_resolution_convolutions'
   for state in ['best','last']:result.append(dict(arm='arm'+str(i),state=state,split='validation',family=family,levels=(i//2)+1,depth=[2,4,8][i-8] if i>=8 else None,parameters=100+i,logit_ap=.5 if state=='best' else .6))
  return result
 def test_saved_state_policy_and_family_ties(self):
  rows=self.rows();before=copy.deepcopy(rows);r=m.validation_winners(rows)
  self.assertEqual(r['winners']['encoder_levels']['arm'],'arm0');self.assertEqual(r['winners']['full_resolution_convolutions']['arm'],'arm8');self.assertEqual(r['winners']['encoder_levels']['state'],'best');self.assertEqual(rows,before)
  self.assertEqual(m.validation_winners(rows,allowed_states=('best','last'))['winners']['encoder_levels']['state'],'last')
  rows[0]['split']='human'
  with self.assertRaises(ValueError):m.validation_winners(rows)
 def test_gate_requires_complete_inputs_and_all_frozen_states(self):
  inputs={k:'inputsha' for k in m.HUMAN_INPUT_KEYS};codes={k:'codesha' for k in m.HUMAN_CODE_KEYS};states={str(i):'a'*64 for i in range(22)}
  gate=dict(approved=True,input_hashes=inputs,code_hashes=codes,checkpoint_hashes=states,human_used_for_selection=False)
  self.assertTrue(m.verify_human_gate(gate,inputs,codes,states))
  bad=dict(inputs);bad.pop('human_flat_preprocessing')
  with self.assertRaises(ValueError):m.verify_human_gate(gate,bad,codes,states)
  bad=dict(states);bad['0']='b'*64
  with self.assertRaises(ValueError):m.verify_human_gate(gate,inputs,codes,bad)
if __name__=='__main__':unittest.main()
