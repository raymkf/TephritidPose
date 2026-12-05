"""Target val/test inference of selected RegDA pretraining checkpoints using the frozen paper evaluator.

Prepared on 2026-11-11. Evaluation only; no optimizer, backward, or checkpoint write.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parents[1]
FA=BASE/'legacy_evaluation'
REGDA=BASE/'regda'
LOCKS=Path(os.environ.get('TEPHRITID_GPU_LOCKS', BASE/'locks'))
EVAL_SHA='5929169f9b8373599519813ee51ea5352877cac9e0c692438df13b6c2e973103'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value
    spec.loader.exec_module(value)
    return value

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def save(path,value):
    path=Path(path)
    assert not path.exists(),'Preserve existing diagnostic output: '+str(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def tensor_digest(items):
    h=hashlib.sha256()
    for name,tensor in items:
        t=tensor.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['regda'],required=True)
    p.add_argument('--stage',choices=['A_selected','A_final','B_final'],required=True)
    p.add_argument('--role',choices=['primary'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--gpu',type=int,choices=[0,1])
    cli=p.parse_args()
    assert not cli.output.exists()
    assert cli.checkpoint.is_file()
    lease=None
    if cli.device=='cuda':
        assert cli.gpu is not None,'Select the approved GPU explicitly'
        import fcntl
        lease=(LOCKS/('gpu%d.lock'%cli.gpu)).open('r')
        fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ['CUDA_VISIBLE_DEVICES']=str(cli.gpu)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    fa=module('stage_diagnostic_fa',FA/'scripts/common.py')
    fa.install('preheat')
    fa.seed_all(cli.seed)
    import fly_eval
    from lib.models.loss import JointsMSELoss
    from lib.keypoint_detection import get_max_preds
    assert sha(fly_eval.__file__)==EVAL_SHA,'F_A evaluator drift'
    args=fa.arguments('preheat')
    args.eval_map,args.val_print_freq,args.workers=False,500,2
    args.pck_thresholds=[0.5]
    assert args.sigma==1 and args.pck_thr==0.5
    checkpoint_sha=sha(cli.checkpoint)
    c=torch.load(str(cli.checkpoint),map_location='cpu')
    rg=module('stage_diagnostic_rg',REGDA/'scripts/common.py')
    rg.install('regda')
    import tllib.vision.models as models
    from tllib.vision.models.keypoint_detection.pose_resnet import PoseResNet,Upsampling
    assert c['method']=='regda' and c['mode']=='formal'
    assert c['stage']==('preheat' if cli.stage.startswith('A_') else 'adapt')
    backbone=models.resnet101(pretrained=False)
    if cli.stage.startswith('A_'):
        base=PoseResNet(backbone,Upsampling(backbone.out_features),256,13,True)
    else:
        from tllib.alignment.regda import PoseResNet2d
        base=PoseResNet2d(backbone,Upsampling(backbone.out_features),256,13,num_head_layers=2,finetune=True)
    state=c['student']
    loaded=base.load_state_dict(state,strict=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    meta_checkpoint={'epoch':c.get('epoch'),'step':c.get('step'),'checkpoint_stage':c.get('stage')}
    del state,c

    class InputWrapper(torch.nn.Module):
        def __init__(self,net):
            super().__init__();self.net=net;self.outputs=[]
            self.register_buffer('mean',torch.tensor([0.485,0.456,0.406])[None,:,None,None])
            self.register_buffer('std',torch.tensor([0.229,0.224,0.225])[None,:,None,None])
        def forward(self,x):
            x=(x-self.mean)/self.std
            y=self.net(x)
            if isinstance(y,(tuple,list)):y=y[0]
            assert tuple(y.shape[1:])==(13,64,64) and bool(torch.isfinite(y).all())
            self.outputs.append(y.detach().cpu().numpy())
            return y

    model=InputWrapper(base).to(cli.device).eval().requires_grad_(False)
    assert all(not m.training for m in model.modules())
    ds=fa.datasets_for(args,'target',cli.split);assert len(ds)=={'val':143,'test':133}[cli.split]
    ds.mean=torch.zeros(3)
    param_before=tensor_digest(model.named_parameters())
    buffers_before=tensor_digest(model.named_buffers())
    loader=torch.utils.data.DataLoader(ds,batch_size=1,shuffle=False,num_workers=2,
        pin_memory=cli.device=='cuda',generator=torch.Generator().manual_seed(900003))
    with torch.no_grad():
        groups,details=fly_eval.validate_fly(loader,model,JointsMSELoss(),None,args,
            torch.device(cli.device),return_details=True)
    assert len(model.outputs)==len(ds)
    records=[];distances=[]
    for i,hm in enumerate(model.outputs):
        _,target,_,meta=ds[i]
        pred,peaks=get_max_preds(hm);truth,_=get_max_preds(target[None].numpy())
        valid=(truth[0,:,0]>1)&(truth[0,:,1]>1)
        d=np.linalg.norm(pred[0]/6.4-truth[0]/6.4,axis=1);d[~valid]=-1
        original,scores=fly_eval._decode_predictions_to_original(hm,
            np.asarray(meta['center'])[None],np.asarray([meta['scale']]),args.out_res)
        records.append({'index':i,'image_path':meta['image_path'],'label_path':meta['label_path'],
            'row':int(ds.samples[i]['row_idx']),'label_row':int(ds.samples[i]['row_idx']),
            'truth_xyv':meta['pts'].numpy().tolist(),'prediction_xy':original[0].tolist(),
            'prediction_scores':scores[0].tolist(),'prediction_heatmap_xy':pred[0].tolist(),
            'truth_heatmap_xy':truth[0].tolist(),'native_valid':valid.tolist(),'native_distances':d.tolist()})
        distances.append(d)
    d=np.stack(distances);valid=d>=0;checks={}
    for threshold in args.pck_thresholds:
        per=((d<threshold)&valid).sum(0)/valid.sum(0)
        independent=ds.group_accuracy(per)
        expected=details['grouped_accuracy_by_threshold'][f'{threshold:g}']
        assert all(abs(float(independent[k])-float(expected[k]))<1e-12 for k in independent)
        checks[f'{threshold:g}']={'per_keypoint':per.tolist(),'groups':independent}
    assert tensor_digest(model.named_parameters())==param_before
    assert tensor_digest(model.named_buffers())==buffers_before,'BN/buffer state changed during eval'
    assert sha(cli.checkpoint)==checkpoint_sha
    protocol={'checkpoint':str(cli.checkpoint),'checkpoint_sha256':checkpoint_sha,
        'method':cli.method,'stage':cli.stage,'role':cli.role,'seed':cli.seed,
        'metadata':meta_checkpoint,'evaluator':str(Path(fly_eval.__file__).resolve()),
        'evaluator_sha256':EVAL_SHA,'source_yaml':args.source_yaml,'target_split_evaluated':True,'target_split':cli.split,
        'target_instances':len(ds),'batch':1,'workers':2,'sigma':args.sigma,'flip_test':False,
        'normalization':'ImageNet mean/std once',
        'all_modules_eval':True,'no_grad':True,'parameters_unchanged':True,'buffers_unchanged':True,
        'no_training':True,'evaluation_only':True,'device':cli.device,'gpu':cli.gpu}
    save(cli.output.with_name(cli.output.stem+'_predictions.json'),
        dict(protocol,records=records))
    save(cli.output,dict(protocol,status='PASS',metrics={'target/'+cli.split:{'accuracy':groups,'details':details,'instances':len(ds)}},
        independent_pck_checks={'target/'+cli.split:checks},native_valid_counts=valid.sum(0).tolist()))
    print(json.dumps({'status':'PASS','method':cli.method,'stage':cli.stage,'role':cli.role,'output':str(cli.output),'accuracy':groups}),flush=True)
    if lease:lease.close()

if __name__=='__main__':main()
