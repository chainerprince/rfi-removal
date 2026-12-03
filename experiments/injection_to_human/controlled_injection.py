"""Controlled full-array context reruns. Preparation/profile/training are explicit commands."""
from pathlib import Path
import argparse,fcntl,hashlib,inspect,importlib.util,json,os,random,sys,time,subprocess
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from cs163_rfi import run_rfi_levels_experiment as levels,context_depth,depth_ablation,context_models,models,injection_depth,real_scaling,paths,controlled_injection_data
if not __debug__:raise RuntimeError('Controlled runs require non-optimized Python')


def require(condition,message):
    if not condition:raise ValueError(message)


def sources():
    modules={'levels':levels,'context_depth':context_depth,'depth_ablation':depth_ablation,'context_models':context_models,'models':models,'injection_depth':injection_depth,'real_scaling':real_scaling,'paths':paths,'controlled_inputs':controlled_injection_data}
    package=Path(levels.__file__).resolve().parent
    require(all(Path(module.__file__).resolve().parent==package for module in modules.values()),'Mixed package import paths')
    return dict(imports={name:dict(path=str(Path(module.__file__).resolve()),sha256=levels.file_hash(module.__file__)) for name,module in modules.items()},
                package_sha256={p.name:levels.file_hash(p) for p in sorted(package.glob('*.py'))},controller=dict(path=str(Path(__file__).resolve()),sha256=levels.file_hash(__file__)))


def environment():
    return dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),numpy=np.__version__,default_dtype=str(torch.get_default_dtype()),cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),nvidia_tf32_override=os.environ.get('NVIDIA_TF32_OVERRIDE'))


def gpu_environment():
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=10)
    return dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),drivers=sorted(set(driver.splitlines())))


def seed(arm=None):
    random.seed(163);np.random.seed(163);torch.manual_seed(163)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(163)
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=bool(arm is not None and arm.get('family')=='full_resolution_convolutions');torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)


def state_sha(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        h.update(name.encode());h.update(str(tensor.dtype).encode());h.update(np.asarray(tensor.shape,dtype=np.int64).tobytes());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class FlatImages(Dataset):
    """Original depth_ablation normalization arithmetic, explicit verified context paths."""
    def __init__(self,frame,parameters):self.rows=list(frame.itertuples());self.parameters=parameters
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        require(levels.feature_source_signature(row)==row.normalization_source_signature,'Input mutation after preparation')
        power,truth,valid=levels.read_arrays(row)
        local=self.parameters['parameters'][str(row.sample_id)]
        mean=levels.antenna_mean_power(row);context=self.parameters['context_parameters'][str(int(row.recording_id))]
        x=np.stack([((power-local['mean'])/local['std']).astype(np.float32),((mean-context['mean'])/context['std']).astype(np.float32)])
        return torch.from_numpy(x),torch.from_numpy(truth.astype(np.float32)[None]),torch.from_numpy(valid[None])


def model_loss(arm,logits,truth,valid):
    return (levels.masked_loss if arm['family']=='encoder_levels' else injection_depth.masked_loss)(logits,truth,valid)


def build_model(arm):
    return levels.build_model(arm) if arm['family']=='encoder_levels' else context_depth.model(arm['depth'])


def graph_parity(reference,candidate):
    generator=torch.Generator().manual_seed(163)
    x=torch.randn((1,2,64,96),generator=generator,requires_grad=True);other=x.detach().clone().requires_grad_(True)
    left=reference(x);right=candidate(other);require(torch.equal(left,right),'Historical forward graph differs')
    left.square().mean().backward();right.square().mean().backward()
    require(torch.equal(x.grad,other.grad),'Historical input gradient differs')
    expected=dict(reference.named_parameters());actual=dict(candidate.named_parameters());require(set(expected)==set(actual),'Parameter names differ')
    for name in expected:
        require(expected[name].grad is not None and actual[name].grad is not None and torch.equal(expected[name].grad,actual[name].grad),'Historical parameter gradient differs: '+name)
    return dict(passed=True,input_shape=[1,2,64,96],forward_sha256=hashlib.sha256(left.detach().numpy().tobytes()).hexdigest(),input_gradient_sha256=hashlib.sha256(x.grad.numpy().tobytes()).hexdigest(),parameter_gradients_equal=True)


def sampler_sha():
    generator=torch.Generator().manual_seed(163)
    loader=DataLoader(torch.arange(2000),batch_size=1,shuffle=True,generator=generator,num_workers=0)
    order=np.asarray([int(batch[0]) for batch in loader],dtype=np.int64)
    return hashlib.sha256(order.tobytes()).hexdigest()


def configure(prepared,output,old_config,historical_levels_source,old_flat_recipe):
    require(not output.exists(),'Use a new output namespace');output.mkdir(parents=True)
    preparation=json.loads((prepared/'preparation.json').read_text());require(preparation['passed'] is True,'Preparation not verified')
    require(preparation['helper_sha256']==levels.file_hash(controlled_injection_data.__file__) and preparation['model_source_sha256']==levels.file_hash(levels.__file__),'Preparation source differs')
    require(preparation['normalization_function_sha256']==hashlib.sha256(inspect.getsource(depth_ablation.robust_parameters).encode()).hexdigest(),'Normalization helper differs')
    for name,key in [('resolved_manifest.csv','manifest_sha256'),('normalization.json','normalization_sha256'),('flat_parameters.json','flat_parameters_sha256'),('flat_manifest.csv','flat_manifest_sha256')]:require(levels.file_hash(prepared/name)==preparation[key],'Prepared input checksum differs')
    old=json.loads(old_config.read_text())
    old_inventory_path=old_config.parent/'evaluation_models.json';old_inventory=json.loads(old_inventory_path.read_text())
    require(old_inventory['run_config_sha256']==levels.file_hash(old_config) and old_inventory['resolved_manifest_sha256']==preparation['old_manifest_sha256'],'Historical levels target manifest/config binding differs')
    require(old['seed']==163 and old['min_epochs']==20 and old['patience']==10 and old['min_delta']==.001 and old['lr']==3e-4,'Historical levels recipe differs')
    flat_recipe=json.loads(old_flat_recipe.read_text())
    require(flat_recipe['manifest_sha256']==preparation['old_flat_manifest_sha256'],'Historical flat target manifest differs')
    require(flat_recipe['epochs']==100 and flat_recipe['min_epochs']==20 and flat_recipe['patience']==10 and flat_recipe['min_delta']==.001 and flat_recipe['learning_rate']==3e-4 and flat_recipe['width']==16 and flat_recipe['feed']=='B','Historical flat recipe differs')
    require(flat_recipe['source_sha256']==levels.file_hash(context_depth.__file__) and flat_recipe['frozen_source_sha256']==levels.file_hash(depth_ablation.__file__),'Historical flat factory source differs')
    require(levels.file_hash(historical_levels_source)==old['implementation_sha256'],'Historical levels source differs')
    spec=importlib.util.spec_from_file_location('controlled_historical_levels',historical_levels_source);historical=importlib.util.module_from_spec(spec);sys.modules[spec.name]=historical;spec.loader.exec_module(historical)
    arms=[dict(arm,family='encoder_levels') for arm in levels.model_arms(8,True)]
    arms += [dict(name=f'flat{depth}_w16_global',family='full_resolution_convolutions',depth=depth,width=16,input_channels=2,output_channels=1) for depth in [2,4,8]]
    initialization={}
    for arm in arms:
        seed(arm);reference=historical.build_model(arm) if arm['family']=='encoder_levels' else context_depth.model(arm['depth']);expected=state_sha(reference)
        seed(arm);candidate=build_model(arm);require(state_sha(candidate)==expected,'Factory initialization changed')
        parity=graph_parity(reference,candidate);del reference,candidate
        initialization[arm['name']]=dict(initial_state_sha256=expected,first_epoch_order_sha256=sampler_sha(),synthetic_graph_parity=parity)
    config=dict(environment=environment(),precision_by_family={'encoder_levels':{'cudnn_tf32':False,'matmul_tf32':False},'full_resolution_convolutions':{'cudnn_tf32':True,'matmul_tf32':False}},flat_precision_scope='Reconstructed historical source/default policy; original live flags unrecorded',initialization=initialization,historical_levels_source_sha256=levels.file_hash(historical_levels_source),old_flat_recipe_sha256=levels.file_hash(old_flat_recipe),protocol='controlled_full96_good_context',seed=163,prepared=str(prepared),preparation_sha256=levels.file_hash(prepared/'preparation.json'),old_levels_inventory_sha256=levels.file_hash(old_inventory_path),old_levels_config_sha256=levels.file_hash(old_config),old_levels_recipe=old,sources=sources(),arms=arms,
                target_physical_sequence_sha256=preparation['target_physical_sequence_sha256'],target_counts=preparation['target_counts'],normalization=json.loads((prepared/'normalization.json').read_text()),
                expected_shape=[4096,384],antenna_mean=True,pol=0,retained_antennas='Frozen original physical targets',context_policy='All good full96 source axes; target membership independent',human_context_policy='Historical frozen all96 unchanged',
                epochs=100,min_epochs=20,patience=10,min_delta=.001,lr=3e-4,levels_extended_cap=200,flat_cap=100,target_fpr=.001,calibration_population='all valid injected-validation negatives',test_used_for_selection=False,
                selection='Highest exact injection validation AP after saved best/last fidelity review; no human selection')
    levels.write_json(output/'run_config.json',config);levels.write_json(output/'status.json',dict(status='prepared',training_launched=False))


def inputs(root):
    config=json.loads((root/'run_config.json').read_text());require(config['sources']==sources(),'Model/controller source differs')
    require(config['environment']==environment(),'Numerical software environment differs')
    prepared=Path(config['prepared']);require(levels.file_hash(prepared/'preparation.json')==config['preparation_sha256'],'Preparation receipt differs')
    receipt=json.loads((prepared/'preparation.json').read_text())
    for path,signature in receipt['source_stats'].items():
        stat=Path(path).stat();require([stat.st_size,stat.st_mtime_ns]==signature,'Frozen native source changed')
    require(levels.file_hash(prepared/'resolved_manifest.csv')==receipt['manifest_sha256'],'Target manifest differs')
    frame=pd.read_csv(prepared/'resolved_manifest.csv',dtype={'sample_id':str});require(frame.groupby('split').size().to_dict()=={'train':2000,'validation':200},'Wrong target population')
    require(set(frame.pol)=={0} and (frame.feed=='B').all() and frame.use_antenna_mean.all(),'Wrong feeds/context')
    for row in frame.itertuples():require(levels.feature_source_signature(row)==row.normalization_source_signature,'Native source/cache changed')
    require(levels.file_hash(prepared/'flat_parameters.json')==receipt['flat_parameters_sha256'],'Flat normalization differs')
    require(levels.file_hash(prepared/'flat_manifest.csv')==receipt['flat_manifest_sha256'],'Flat target order differs')
    flat=pd.read_csv(prepared/'flat_manifest.csv',dtype={'sample_id':str})
    require(flat.groupby('split').size().to_dict()==receipt['flat_target_counts'],'Flat target population differs')
    require(len(flat[flat.split=='train'])==2000 and len(flat[flat.split=='validation'])==200,'Wrong flat development population')
    for row in flat.itertuples():require(levels.feature_source_signature(row)==row.normalization_source_signature,'Flat native source/cache changed')
    return config,{'levels':frame,'flat':flat},json.loads((prepared/'flat_parameters.json').read_text())


def gate(root,name):
    receipt=json.loads((root/name).read_text());require(receipt['approved'] is True,'Preflight approval missing')
    require(receipt['run_config_sha256']==levels.file_hash(root/'run_config.json'),'Approved configuration differs')
    require(receipt['sources']==sources(),'Approved source differs')
    if name=='launch_gate.json':
        require(receipt['native_preflight_sha256']==levels.file_hash(root/'native_preflight.json'),'Native preflight changed')
        if torch.cuda.is_available():
            native=json.loads((root/'native_preflight.json').read_text());require(native['gpu_environment']==gpu_environment(),'GPU runtime differs from native preflight')
    return receipt


def approve(root,training=False):
    config,_,_=inputs(root)
    receipt=dict(approved=True,run_config_sha256=levels.file_hash(root/'run_config.json'),sources=sources())
    if training:
        gate(root,'profile_gate.json')
        native=json.loads((root/'native_preflight.json').read_text())
        require(native['passed'] is True and native['run_config_sha256']==receipt['run_config_sha256'] and native['sources']==sources(),'Native preflight differs')
        require(native['environment']==environment(),'Profile software environment differs')
        models={item['arm']:item for item in native['models']}
        require(len(models)==len(native['models'])==len(config['arms'])==11,'Incomplete native pilot')
        for arm in config['arms']:
            item=models[arm['name']];expected=config['initialization'][arm['name']]
            require(item['initial_state_sha256']==expected['initial_state_sha256'] and item['first_epoch_order_sha256']==expected['first_epoch_order_sha256'],'Pilot initialization/order differs')
            require(item['precision']==config['precision_by_family'][arm['family']],'Native precision differs')
            require(item['optimizer_changed_parameters'] is True,'Optimizer did not update parameters')
            require(item['input_shape']==[1,2,4096,384] and item['output_shape']==[1,1,4096,384] and item['finite_gradients'] is True and item['loss_after']<item['loss_before'],'Native optimizer/shape pilot failed')
            require(expected['synthetic_graph_parity']['passed'] is True,'Historical graph parity missing')
        receipt.update(native_preflight_sha256=levels.file_hash(root/'native_preflight.json'),scope='Training only; human evaluation requires separate frozen-weight validation review')
        levels.write_json(root/'launch_gate.json',receipt)
    else:
        receipt['scope']='Bounded native profile only; training remains blocked'
        levels.write_json(root/'profile_gate.json',receipt)


def profile(root):
    gate(root,'profile_gate.json');config,frames,parameters=inputs(root);seed();require(torch.cuda.is_available(),'GPU allocation required')
    normal=config['normalization']
    probe=frames['levels'][frames['levels'].split=='train'].groupby('recording_id',sort=False).head(1).iloc[:20]
    probe_data=levels.Images(probe,normal);loader_profile={}
    for phase in ['cold','warm']:
        started=time.perf_counter()
        for index in range(len(probe_data)):probe_data[index]
        loader_profile[phase+'_seconds_per_image']=(time.perf_counter()-started)/len(probe_data)
    results=[]
    for arm in config['arms']:
        seed(arm);model=build_model(arm);initial=state_sha(model);require(initial==config['initialization'][arm['name']]['initial_state_sha256'],'Initial weights differ from historical factory');require(all(p.dtype==torch.float32 for p in model.parameters()),'Expected FP32 weights');model=model.cuda()
        frame=frames['levels' if arm['family']=='encoder_levels' else 'flat'];subset=frame[frame.split=='train'].iloc[:1]
        dataset=levels.Images(subset,normal) if arm['family']=='encoder_levels' else FlatImages(subset,parameters)
        started=time.perf_counter();x,y,v=dataset[0];loader_seconds=time.perf_counter()-started
        require(tuple(x.shape)==(2,4096,384) and tuple(y.shape)==tuple(v.shape)==(1,4096,384),'Native data shape differs')
        x,y,v=x[None].cuda(),y[None].cuda(),v[None].cuda();optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
        logits=model(x);require(tuple(logits.shape)==(1,1,4096,384),'Output shape differs')
        loss=model_loss(arm,logits,y,v)
        before=float(loss.detach());loss.backward();require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),'Nonfinite or missing gradient')
        optimizer.step();torch.cuda.synchronize();step_seconds=time.perf_counter()-started
        with torch.no_grad():after=float(model_loss(arm,model(x),y,v))
        require(np.isfinite(after) and after<before,'One-step optimizer pilot failed')
        order_sha=sampler_sha();require(order_sha==config['initialization'][arm['name']]['first_epoch_order_sha256'],'Sampler order changed')
        results.append(dict(arm=arm['name'],family=arm['family'],initial_state_sha256=initial,first_epoch_order_sha256=order_sha,precision=dict(cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32),optimizer_changed_parameters=state_sha(model)!=initial,input_shape=list(x.shape),output_shape=list(logits.shape),finite_gradients=True,loss_before=before,loss_after=after,loader_seconds=loader_seconds,step_seconds=step_seconds,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        del model,optimizer,x,y,v,logits,loss;torch.cuda.empty_cache()
    levels.write_json(root/'native_preflight.json',dict(passed=True,gpu_environment=gpu_environment(),environment=environment(),models=results,loader_profile=loader_profile,loader_probe_images=20,run_config_sha256=levels.file_hash(root/'run_config.json'),sources=sources(),gpu=torch.cuda.get_device_name(),human_data_accessed=False,training_launched=False))


def train_levels(root,index):
    gate(root,'launch_gate.json');config,frames,_=inputs(root);frame=frames['levels'];arm=config['arms'][index];require(arm['family']=='encoder_levels','Wrong arm family')
    seed(arm);probe=build_model(arm);require(state_sha(probe)==config['initialization'][arm['name']]['initial_state_sha256'],'Initial model differs');del probe
    seed(arm);out=root/'levels'/arm['name'];out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Extra family metadata is recorded, but the original model factory ignores it.
    kwargs=dict(frame=frame,out=out,arms=[arm],seed=163,norm=config['normalization'],config=config,device=torch.device('cuda'),min_epochs=20,patience=10,min_delta=.001,lr=3e-4,target_fpr=.001,resume=True)
    summary=levels.train_models(epochs=100,**kwargs)
    if not bool(summary.iloc[0].plateau_reached):summary=levels.train_models(epochs=200,**kwargs)
    metrics=json.loads((out/f"{arm['name']}_seed163"/'metrics.json').read_text())
    levels.write_json(out/'complete.json',dict(arm=arm['name'],epochs=metrics['epochs_run'],plateau=metrics['plateau_reached'],run_config_sha256=levels.file_hash(root/'run_config.json')))


def train_flat(root,index):
    gate(root,'launch_gate.json');config,frames,parameters=inputs(root);frame=frames['flat'];arm=config['arms'][index];require(arm['family']=='full_resolution_convolutions','Wrong arm family')
    seed(arm);out=root/'flat'/arm['name'];out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    datasets={name:FlatImages(frame[frame.split==name],parameters) for name in ['train','validation']}
    sampler=torch.Generator().manual_seed(163);loader=DataLoader(datasets['train'],batch_size=1,shuffle=True,generator=sampler,num_workers=0)
    model=build_model(arm).cuda();require(state_sha(model)==config['initialization'][arm['name']]['initial_state_sha256'],'Initial flat model differs');optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    history=[];best=-float('inf');anchor=-float('inf');stale=0;start=1;last=out/'last.pt'
    identity=dict(arm=arm,config=config,run_config_sha256=levels.file_hash(root/'run_config.json'))
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False);require(state['identity']==identity,'Resume identity differs')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for key,value in values.items():
                if isinstance(value,torch.Tensor):values[key]=value.cuda()
        history=state['history'];best=state['best'];anchor=state['anchor'];stale=state['stale'];start=state['epoch']+1
        sampler.set_state(state['sampler']);torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    if not(start>20 and stale>=10):
        for epoch in range(start,101):
            model.train();total=0.;pixels=0
            for x,y,v in loader:
                x,y,v=x.cuda(),y.cuda(),v.cuda();optimizer.zero_grad(set_to_none=True)
                loss=model_loss(arm,model(x),y,v);require(torch.isfinite(loss).item(),'Nonfinite loss')
                loss.backward();require(all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters()),'Nonfinite or missing training gradient');optimizer.step();n=int(v.sum());total+=float(loss.detach())*n;pixels+=n
            val=depth_ablation.evaluate(model,datasets['validation'],'cuda')
            if val['ap']>best:
                best=val['ap'];torch.save(dict(model=model.state_dict(),epoch=epoch,validation=val,arm=arm,config=config,identity=identity),out/'best.pt')
            if val['ap']>anchor+.001:anchor=val['ap'];stale=0
            else:stale+=1
            history.append(dict(epoch=epoch,online_train_bce=total/pixels,**{'validation_'+k:v for k,v in val.items()}));pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best,anchor=anchor,stale=stale,epoch=epoch,identity=identity,sampler=sampler.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(state,out/'last.tmp');os.replace(out/'last.tmp',last);print(arm['name'],epoch,val,flush=True)
            if epoch>=20 and stale>=10:break
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(saved['model'])
    metrics=dict(arm=arm,epochs_run=len(history),best_epoch=saved['epoch'],plateau_reached=len(history)>=20 and stale>=10,train=depth_ablation.evaluate(model,datasets['train'],'cuda'),validation=depth_ablation.evaluate(model,datasets['validation'],'cuda'),checkpoint_sha256=levels.file_hash(out/'best.pt'),identity=identity,test_used=False)
    levels.write_json(out/'metrics.json',metrics);levels.write_json(out/'complete.json',dict(arm=arm['name'],epochs=len(history),plateau=metrics['plateau_reached'],run_config_sha256=levels.file_hash(root/'run_config.json')))


def freeze(root,allow_budget_limited=False):
    gate(root,'launch_gate.json');config,frames,_=inputs(root);inventory=[]
    for arm in config['arms']:
        base=root/('levels' if arm['family']=='encoder_levels' else 'flat')/arm['name']
        done=json.loads((base/'complete.json').read_text());require(done['run_config_sha256']==levels.file_hash(root/'run_config.json'),'Completion config differs')
        folder=base/f"{arm['name']}_seed163" if arm['family']=='encoder_levels' else base
        metrics=json.loads((folder/'metrics.json').read_text());best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);last=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        require(best['arm']==arm and int(best['epoch'])==int(metrics['best_epoch']),'Best checkpoint identity differs')
        require(len(last['history'])==last['epoch']==metrics['epochs_run']==done['epochs'],'Epoch history differs')
        require(all(torch.isfinite(t).all() for t in best['model'].values()),'Nonfinite checkpoint')
        legacy=float(best['validation_ap'] if arm['family']=='encoder_levels' else best['validation']['ap'])
        plateau=bool(metrics['plateau_reached']);require(plateau or allow_budget_limited,'Epoch cap requires budget review before evaluation freeze')
        inventory.append(dict(arm=arm['name'],family=arm['family'],model_config=arm,checkpoint=str((folder/'best.pt').relative_to(root)),checkpoint_sha256=levels.file_hash(folder/'best.pt'),last_checkpoint=str((folder/'last.pt').relative_to(root)),last_checkpoint_sha256=levels.file_hash(folder/'last.pt'),best_epoch=int(best['epoch']),last_epoch=int(last['epoch']),legacy_validation_ap=legacy,plateau=plateau))
    levels.write_json(root/'evaluation_models.json',dict(models=inventory,run_config_sha256=levels.file_hash(root/'run_config.json'),sources=sources(),human_evaluation_approved=False,selection_frozen=False,selection_rule='Exact injection validation review before any human scoring'))
    levels.write_json(root/'status.json',dict(status='weights_frozen_pending_exact_validation_review',models=11,human_evaluation_approved=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['configure','approve-profile','profile','approve-training','train-levels','train-flat','freeze']);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--prepared',type=Path);parser.add_argument('--old-levels-config',type=Path);parser.add_argument('--index',type=int,choices=range(11));parser.add_argument('--historical-levels-source',type=Path);parser.add_argument('--old-flat-recipe',type=Path);parser.add_argument('--allow-budget-limited',action='store_true');args=parser.parse_args()
    if args.command=='configure':configure(args.prepared,args.root,args.old_levels_config,args.historical_levels_source,args.old_flat_recipe)
    elif args.command=='approve-profile':approve(args.root)
    elif args.command=='profile':profile(args.root)
    elif args.command=='approve-training':approve(args.root,True)
    elif args.command=='train-levels':train_levels(args.root,args.index)
    elif args.command=='train-flat':train_flat(args.root,args.index)
    else:freeze(args.root,args.allow_budget_limited)
if __name__=='__main__':main()
