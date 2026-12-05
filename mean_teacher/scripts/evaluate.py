"""Frozen common Fly13 endpoint evaluation; no training or checkpoint selection."""
import argparse
import os
from pathlib import Path
from common import ROOT,stage_path,selected_path,read,save,sha,now,module,verify,load_checkpoint,canonical_state
import native_setup as native


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    p.add_argument('--method',choices=['preheat','unified','daml'],required=True)
    p.add_argument('--mode',choices=['smoke','formal'],default='formal')
    p.add_argument('--checkpoint',type=Path,required=True);cli=p.parse_args();verify()
    stage=stage_path(cli.seed,cli.method,cli.mode)
    path=cli.checkpoint.resolve()
    role='student' if cli.method=='preheat' else 'teacher'
    checkpoint=load_checkpoint(path);checkpoint_sha=sha(path)
    ns,_,torch,np=native.setup('unified',stage/'evaluation_context')
    import fly_datasets as data
    canonical=module('shared_common_keypoints',ROOT/'evaluator/keypoint_detection.py')
    import lib.keypoint_detection as kp
    kp.prepare_pck=canonical.prepare_pck;kp.accuracy_from_dists=canonical.accuracy_from_dists
    evaluator=module('shared_common_evaluator',ROOT/'evaluator/fly_eval.py')
    args=argparse.Namespace(out_res=64,inp_res=256,pck_thr=.5,pck_thresholds=[.5],eval_map=True,val_print_freq=500)
    model=ns['models'].pose_resnet101(num_keypoints=13,pretrained_backbone=False).cuda().eval()
    model.load_state_dict(canonical_state(checkpoint[role]),strict=True);del checkpoint
    before={k:v.cpu().clone() for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k}
    class Dataset(data.FlyBase):
        def __init__(self,split):
            super().__init__(split,sigma=2)
            # Do not mutate the cached JSON or published labels.
            self.samples=[dict(s) for s in self.samples];parsed={}
            for sample in self.samples:
                label=sample['label_path']
                if label not in parsed:parsed[label]=Path(label).read_text().splitlines()
                sample['bbox_norm']=np.array(list(map(float,parsed[label][sample['row_idx']].split()))[1:5],dtype=np.float32)
    splits=['source_val','target_val'] if cli.mode=='smoke' else ['source_val','target_val','target_test']
    result=dict(status='RUNNING',method=cli.method,mode=cli.mode,seed=cli.seed,
        checkpoint=str(path),checkpoint_sha256=checkpoint_sha,role=role,
        selection='source-val selected preheat Student' if cli.method=='preheat' else 'fixed15000 final Teacher',
        new_training_updates=0,target_test_selection=False,GT_sigma=2,metrics={})
    for split in splits:
        ds=Dataset(split);loader=torch.utils.data.DataLoader(ds,batch_size=16,shuffle=False,num_workers=8)
        groups,details=evaluator.validate_fly(loader,model,ns['JointsMSELoss'](),None,args,torch.device('cuda'),return_details=True)
        assert 'error' not in details['coco_map']
        result['metrics'][split]=dict(accuracy=groups,details=details,instances=len(ds))
        save(stage/'endpoint.json',result)
    assert all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in before.items())
    assert sha(path)==checkpoint_sha
    result.update(status='PASS',BN_unchanged=True,completed_at=now())
    save(stage/'endpoint.json',result)
    save(Path(os.environ.get('TEPHRITID_RUN_ROOT', ROOT))/'results'/('seed%d_%s_%s.json'%(cli.seed,cli.method,cli.mode)),result)
    print('ENDPOINT_PASS',cli.seed,cli.method,cli.mode,flush=True)


if __name__=='__main__':main()
