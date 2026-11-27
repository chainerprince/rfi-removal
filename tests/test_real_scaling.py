"""Scientific alignment and masking checks for the real-data scaling experiment."""
import os
import tempfile
from pathlib import Path
os.environ.setdefault('RFI_NAME','test')
os.environ.setdefault('RFI_DATA_DIR','/tmp/rfi-test-data')
os.environ.setdefault('RFI_CHECKPOINTS_ROOT','/tmp/rfi-test-checkpoints')
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from cs163_rfi.models import SegmentationModel
from cs163_rfi.real_scaling import raw_image, masked_bce, histograms, average_precision, best_cut, metrics, BINS, select_images, assert_source_isolation, epoch, loader


def test_original_model_and_two_feed_shape():
    single=SegmentationModel(8,False)
    paired=SegmentationModel(8,False,2,2)
    assert sum(p.numel() for p in single.parameters())==26441
    assert sum(p.numel() for p in paired.parameters())==26522
    assert single(torch.zeros(1,1,32,40)).shape==(1,1,32,40)
    assert paired(torch.zeros(1,2,32,40)).shape==(1,2,32,40)
    clone=SegmentationModel(8,False,2,2);clone.load_state_dict(paired.state_dict())
    x=torch.randn(1,2,32,40)
    assert torch.equal(paired(x),clone(x))


def test_recording_feed_and_packed_channel_alignment():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)/'recordings/0';root.mkdir(parents=True)
        shape=(4096,1,384,2)
        power=np.zeros(shape,np.uint8);power[...,0]=3;power[...,1]=17
        truth=np.zeros(shape,bool);truth[1,0,300,0]=True;truth[4095,0,383,1]=True
        ignore=np.zeros(shape,bool);ignore[10,0,20,1]=True
        np.save(root/'power.npy',power)
        np.save(root/'rfi_mask.npy',np.packbits(truth,axis=2))
        np.save(root/'ignore_mask.npy',np.packbits(ignore,axis=2))
        x,y,v=raw_image(folder,{'path':'recordings/0','antenna':0})
        assert (x[0]==3).all() and (x[1]==17).all()
        assert y[0,1,300] and not y[1,1,300]
        assert y[1,4095,383] and not y[0,4095,383]
        assert not v[1,10,20] and v[0,10,20]
        assert y.sum()==2 and (~v).sum()==1


def test_ignored_pixels_have_zero_loss_gradient():
    logits=torch.tensor([[[[0.,20.]],[[1.,-20.]]]],requires_grad=True)
    y=torch.tensor([[[[1.,0.]],[[0.,1.]]]])
    valid=torch.tensor([[[[True,False]],[[True,False]]]])
    loss=masked_bce(logits,y,valid)
    expected=torch.nn.functional.binary_cross_entropy_with_logits(logits[valid],y[valid])
    assert torch.equal(loss,expected)
    loss.backward();assert (logits.grad[~valid]==0).all()
    changed=logits.detach().clone();changed[~valid]=1000
    assert masked_bce(changed,y,valid)==loss.detach()


def test_quantized_ap_ignore_mask_and_f1_threshold():
    p=np.array([[[[.2,.8],[.8,.1]],[[.9,.3],[.3,.2]]]])
    y=np.array([[[[False,True],[False,True]],[[True,False],[True,False]]]])
    valid=np.ones_like(y,bool);valid[0,0,1,1]=False
    ph,nh=histograms(p,y,valid)
    q=np.floor(p*(BINS-1))
    assert ph.sum()+nh.sum()==valid.sum()
    actual=average_precision(ph.sum(0),nh.sum(0))
    expected=average_precision_score(y[valid],q[valid])
    assert abs(actual-expected)<1e-12
    cut=best_cut(ph.sum(0),nh.sum(0));reported=metrics(ph.sum(0),nh.sum(0),cut)
    predicted=q[valid]>=cut;truth=y[valid]
    tp=int((predicted&truth).sum());fp=int((predicted&~truth).sum());fn=int((~predicted&truth).sum())
    assert reported['tp']==tp and reported['fp']==fp and reported['fn']==fn
    assert reported['f1']==2*tp/(2*tp+fp+fn)

def test_random_nested_selection_and_source_leakage_guard():
    pools={s:[{'sample_id':i,'antenna':0} for i in range(30)] for s in ['train','val','test']}
    selections=select_images(pools,{'train':20,'val':10,'test':10})
    assert selections==select_images(pools,{'train':20,'val':10,'test':10})
    ids=[x['sample_id'] for x in selections['train']]
    assert len(set(ids))==20 and ids!=list(range(20))
    assert set(ids[:5])<set(ids[:10])<set(ids[:20])
    sources={s:{'event':{s},'background':{s}} for s in pools}
    assert_source_isolation(sources)
    sources['test']['event'].add('train')
    try:assert_source_isolation(sources)
    except AssertionError as error:assert 'leakage' in str(error)
    else:raise AssertionError('Leaking event accepted.')


def test_actual_optimizer_epoch_and_evaluation_counts():
    torch.manual_seed(163)
    model=SegmentationModel(8,False,2,2)
    x=torch.randn(1,2,16,20);y=torch.zeros_like(x);y[:,1]=1
    valid=torch.ones_like(x,dtype=torch.bool);valid[:,:,:,0]=False
    before=model.output.weight.detach().clone()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    loss,_,_=epoch(model,[(x,y,valid)],torch.device('cpu'),optimizer)
    assert np.isfinite(loss) and not torch.equal(before,model.output.weight)
    validation,ph,nh=epoch(model,[(x,y,valid)],torch.device('cpu'))
    assert np.isfinite(validation) and ph.sum()+nh.sum()==int(valid.sum())
    assert ph[0].sum()==0 and nh[1].sum()==0


def test_epoch_sampler_order_survives_loader_recreation():
    from torch.utils.data import TensorDataset
    data=TensorDataset(torch.arange(20))
    a=loader(data,True,163,0);b=loader(data,True,163,0)
    list(a)  # Advance the worker/base-seed generator independently.
    a.sampler.generator.manual_seed(165);b.sampler.generator.manual_seed(165)
    assert [int(x[0]) for x in a]==[int(x[0]) for x in b]


def test_background_template_cross_domain_leakage_is_rejected():
    sources={s:{'event':{'bg_'+s},'rfi_event':{'rfi_'+s},'background':{s},'rfi_line':{s}} for s in ['train','val','test']}
    assert_source_isolation(sources)
    sources['test']['rfi_event'].add('bg_train')
    try:assert_source_isolation(sources)
    except AssertionError as error:assert 'cross-domain' in str(error)
    else:raise AssertionError('Cross-domain source leakage accepted.')


def test_canonical_background_index_aligns_all_source_roles():
    import importlib.util,json,csv
    script=Path(__file__).resolve().parents[1]/'scripts/real_scaling/align_backgrounds.py'
    spec=importlib.util.spec_from_file_location('alignment',script)
    alignment=importlib.util.module_from_spec(spec);spec.loader.exec_module(alignment)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);source=root/'original';source.mkdir()
        table='id,event,split\na,eventA,test\nb,eventB,train\nc,eventC,val\n'
        (source/'backgrounds.csv').write_text(table)
        for name in ['a','b','c']:(source/(name+'.raw.npy')).write_bytes(b'raw-placeholder')
        pools=root/'pools.json';pools.write_text(json.dumps({'events':{'eventA':'train','eventB':'test','eventC':'val'}}))
        destination=root/'aligned';alignment.align(source,destination,pools)
        assert (source/'backgrounds.csv').read_text()==table
        rows=list(csv.DictReader((destination/'backgrounds.csv').open()))
        assert [r['split'] for r in rows]==['train','test','val']
        assert [r['original_split'] for r in rows]==['test','train','val']
        assert (destination/'a.raw.npy').is_symlink()
        assert (destination/'a.raw.npy').resolve()==(source/'a.raw.npy').resolve()


if __name__=='__main__':
    torch.set_num_threads(1)
    for name,check in sorted(list(globals().items())):
        if name.startswith('test_') and callable(check):
            check();print('PASS',name,flush=True)
