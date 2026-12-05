"""Run the TephritidPose RegDA training protocol."""

import argparse
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]

def native_module():
    p = ROOT / 'third_party/regda/examples/domain_adaptation/keypoint_detection/regda.py'
    # Only compatibility, loss receipts and persistent AMP scaler changes.
    text=p.read_text().replace('np.int)','int)').replace('scaler = torch.cuda.amp.GradScaler()','scaler = args.scaler')
    text=text.replace('scaler.scale(loss_all).backward()','args.audit_loss(loss_all)\n        scaler.scale(loss_all).backward()')
    text=text.replace('loss_s.backward()','args.audit_loss(loss_s)\n        loss_s.backward()')
    text=text.replace('loss_ground_false.backward()','args.audit_loss(loss_ground_false)\n        loss_ground_false.backward()')
    text=text.replace('loss_ground_truth.backward()','args.audit_loss(loss_ground_truth)\n        loss_ground_truth.backward()')
    # Target accuracy blocks use dummy labels in the original implementation.
    # Delete diagnostics, preserving all native transfer losses/updates.
    start=text.index('        _, avg_acc_t, cnt_t, pred_t = accuracy(')
    end=text.index('        _, avg_acc_s_adv, cnt_s_adv, pred_s_adv = accuracy(',start)
    text=text[:start]+text[end:]
    start=text.index('        _, avg_acc_t_adv, cnt_t_adv, pred_t_adv = accuracy(')
    end=text.index('        losses_s.update(',start)
    text=text[:start]+text[end:]
    namespace={'__name__':'paper_native','__file__':str(p)}
    exec(compile(text,str(p),'exec'),namespace)
    return argparse.Namespace(**namespace)

def create_model():
    from common import backbone_init
    import tllib.vision.models as models
    from tllib.vision.models.keypoint_detection.pose_resnet import PoseResNet, Upsampling

    backbone = models.resnet101(pretrained=False)
    model = PoseResNet(backbone, Upsampling(backbone.out_features), 256, 13, True)
    backbone_init(model.backbone)
    return model


def counted_optimizer(opt,name,counts):
    old=opt.step
    def step(*a,**kw):
        counts[name]=counts.get(name,0)+1
        return old(*a,**kw)
    # Scheduler requires a bound method with __func__, so install after schedulers.
    opt.step=step
    return opt

def source_val_pck(model, dataset, native, workers):
    """Native RegDA all-point PCK@0.5 on source validation labels."""
    import torch
    from common import restore_rng, rng_state

    before = rng_state()
    was_training = model.training
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False,
                                         num_workers=workers, pin_memory=True)
    values = []
    with torch.no_grad():
        for x, y, _weight, _meta in loader:
            output = model(x.cuda())
            if isinstance(output, tuple):
                output = output[0]
            _per_point, avg, _count, _pred = native.accuracy(
                output.detach().cpu().numpy(), y.detach().cpu().numpy(), thr=0.5)
            values.append(float(avg))
    if was_training:
        model.train()
    restore_rng(before)
    return float(sum(values) / len(values))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=range(5), default=0)
    parser.add_argument('--mode', choices=['smoke', 'formal'], default='formal')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--source-best', type=Path, help='External selected source pretraining checkpoint')
    parser.add_argument('--adapt-epochs', type=int, help='Limit the number of formal adaptation epochs')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=1)
    cli = parser.parse_args()

    if cli.source_best is not None or cli.adapt_epochs is not None:
        if cli.mode != 'formal' or cli.resume is None or cli.source_best is None:
            parser.error('External pretraining requires formal mode, --resume and --source-best')
    if cli.adapt_epochs is not None and not 1 <= cli.adapt_epochs <= 30:
        parser.error('--adapt-epochs must be between 1 and 30')
    if cli.workers < 0 or cli.cpu_threads < 1:
        parser.error('--workers must be nonnegative and --cpu-threads must be positive')

    import numpy as np
    import torch
    from common import (DATA, MANIFEST, PUBLIC, Cycling, PoseData, install, regda_transforms,
                        restore_rng, rng_state, save, seed_all, sha)

    method = 'regda'
    seed = cli.seed
    source_seed = 100003 + seed * 1000003
    target_seed = 200003 + seed * 1000003
    install(method)
    seed_all(seed)
    torch.set_num_threads(cli.cpu_threads)
    assert torch.cuda.is_available(), 'CUDA is required for training'

    cfg = json.loads((ROOT/'configs/regda.json').read_text())
    cfg['seed'] = seed
    native = native_module()
    output_root = Path(os.environ.get('TEPHRITID_RUN_ROOT', ROOT))
    out = output_root/'runs_corrected50k'/f'seed{seed}'/method/cli.mode
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'final.pt').exists(), 'Final already exists; preserve completed run'
    save(out/'resources.json', {
        'seed': seed,
        'iterator_seeds': {'source': source_seed, 'target': target_seed},
        'method': method,
        'mode': cli.mode,
        'manifest_sha256': sha(MANIFEST),
        'evaluation_split_sha256': sha(DATA/'metadata/target_evaluation_split.csv'),
        'public_backbone_sha256': sha(PUBLIC),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'torch': torch.__version__,
        'config': cfg,
        'data_loading': {'workers': cli.workers, 'cpu_threads': cli.cpu_threads},
    })
    traces=[];counts={};started=time.monotonic()
    def audit_loss(loss):
        value=float(loss.detach().cpu())
        if not np.isfinite(value):raise FloatingPointError('Nonfinite native loss')
        traces.append(value)
    args=argparse.Namespace(**cfg['native_arguments'])
    args.scaler=torch.cuda.amp.GradScaler();args.audit_loss=audit_loss
    args.image_size=256;args.heatmap_size=64;args.print_freq=100;args.k=1;args.sigma=2
    if cli.mode == 'formal':
        boundary = cfg['preheat_iterations']
        total = cfg['total_iterations']
        assert total == boundary + cfg['continuation_iterations']
        chunk = 500
    else:
        boundary, total, chunk = 100, 200, 50
    if cli.adapt_epochs is not None:
        total = boundary + cli.adapt_epochs * chunk

    s = PoseData('source', 'train', regda=True, transforms=regda_transforms())
    source_val = PoseData('source', 'val', regda=True, transforms=None)
    src = Cycling(s, 32, source_seed)
    t = PoseData('target', 'train', regda=True, transforms=regda_transforms())
    tgt = Cycling(t, 32, target_seed)
    if cli.workers:
        cache_receipts = [s.warm_cache(cli.workers), t.warm_cache(cli.workers)]
        save(out/'data_cache.json', {'status': 'PASS', 'datasets': cache_receipts,
                                    'augmentation_rng_unchanged': True, 'published_files_modified': False})
        print('Training image cache ready: ' + json.dumps(cache_receipts), flush=True)

    model = create_model().cuda()
    disparity = None
    optimizers = {'source': torch.optim.SGD(model.get_parameters(lr=0.1), lr=0.1, momentum=0.9,
                                            weight_decay=1e-4, nesterov=True)}
    schedulers = {name: torch.optim.lr_scheduler.MultiStepLR(opt, [45, 60], gamma=0.1)
                  for name, opt in optimizers.items()}
    for name, opt in optimizers.items():
        counted_optimizer(opt, name, counts)
    stage = 'preheat'
    step = 0
    criterion = native.JointsKLLoss(epsilon=1e-7)
    source_best_score=-1.0
    source_best_step=None
    source_best_path=cli.source_best.resolve(strict=True) if cli.source_best else out/'source_best.pt'
    def adapt():
        nonlocal model, stage, optimizers, schedulers, disparity
        stage = 'adapt'
        # Native RegDA stage transition: main regressor copied; adversarial head fresh;
        # three new SGD optimizers and inverse LR start at the adaptation boundary.
        from tllib.alignment.regda import PoseResNet2d as RegDAPoseResNet
        backbone=model.backbone;upsampling=model.upsampling
        new=RegDAPoseResNet(backbone,upsampling,256,13,num_head_layers=2,finetune=True).cuda()
        model=new
        pseudo=native.PseudoLabelGenerator2d(13,height=64,width=64)
        disparity=native.RegressionDisparity(pseudo,native.JointsKLLoss(epsilon=1e-7))
        optimizers={
            'F':torch.optim.SGD([{'params':model.backbone.parameters(),'lr':0.1},{'params':model.upsampling.parameters(),'lr':0.1}],momentum=0.9,weight_decay=1e-4,nesterov=True),
            'H':torch.optim.SGD(model.head.parameters(),lr=1.,momentum=0.9,weight_decay=1e-4,nesterov=True),
            'Hadv':torch.optim.SGD(model.head_adv.parameters(),lr=1.,momentum=0.9,weight_decay=1e-4,nesterov=True)}
        schedulers={n:torch.optim.lr_scheduler.LambdaLR(o,lambda x:0.1*(1+0.0001*x)**(-0.75)) for n,o in optimizers.items()}
        for n,o in optimizers.items():counted_optimizer(o,n,counts)
    def checkpoint(path):
        temporary=Path(str(path)+'.partial')
        torch.save({'method':method,'mode':cli.mode,'step':step,'stage':stage,
            'student':model.state_dict(),'teacher':None,'discriminator':None,
            'optimizers':{n:o.state_dict() for n,o in optimizers.items()},
            'schedulers':{n:o.state_dict() for n,o in schedulers.items()},'scaler':args.scaler.state_dict(),
            'src_iterator':src.state_dict(),'tgt_iterator':tgt.state_dict(),
            'rng':rng_state(),'counts':counts,'config':cfg,'source_best_score':source_best_score,'source_best_step':source_best_step,
            'regda_grl_iter':getattr(getattr(model,'gl_layer',None),'iter_num',None)},str(temporary))
        temporary.replace(path)
    def load(path):
        nonlocal step,counts
        state=torch.load(str(path),map_location='cpu');step=state['step']
        assert state['method']==method and state['mode']==cli.mode
        if state['stage']=='adapt':adapt()
        model.load_state_dict(state['student'])
        for n,o in optimizers.items():o.load_state_dict(state['optimizers'][n])
        for n,o in schedulers.items():o.load_state_dict(state['schedulers'][n])
        args.scaler.load_state_dict(state['scaler']);src.load_state_dict(state['src_iterator'])
        tgt.load_state_dict(state['tgt_iterator'])
        if state['regda_grl_iter'] is not None:model.gl_layer.iter_num=state['regda_grl_iter']
        counts.update(state['counts']);restore_rng(state['rng'])
    if cli.resume:
        load(cli.resume)
        if cli.source_best:
            assert step==boundary and stage=='preheat', 'Resume requires the end-of-pretraining state'
        print('Full-state resume: '+str(cli.resume)+'; step='+str(step),flush=True)
    while step<total:
        if (ROOT/'STOP').exists():raise RuntimeError('STOP requested')
        if step==boundary:
            checkpoint(out/'preheat_final.pt')
            assert source_best_path.exists(), 'RegDA source-best was not selected during preheat'
            selected=torch.load(str(source_best_path),map_location='cpu')
            load_result=model.load_state_dict(selected['student'],strict=True)
            assert not load_result.missing_keys and not load_result.unexpected_keys
            source_best_step=selected['step']
            source_best_score=selected['source_best_score']
            selection={'path':str(source_best_path),'sha256':sha(source_best_path),
                'step':source_best_step,'score':source_best_score,
                'missing_keys':list(load_result.missing_keys),'unexpected_keys':list(load_result.unexpected_keys)}
            save(out/'source_best_selection.json',selection)
            adapt()
        args.iters_per_epoch=min(chunk,total-step)
        epoch=step//500
        traces.clear()
        if stage == 'preheat':
            native.pretrain(src, model, criterion, optimizers['source'], epoch, args)
        else:
            native.train(src, tgt, model, criterion, disparity, optimizers['F'], optimizers['H'],
                         optimizers['Hadv'], schedulers['F'], schedulers['H'], schedulers['Hadv'],
                         epoch, None, args)
        step += args.iters_per_epoch
        if stage == 'preheat':
            for scheduler in schedulers.values():
                scheduler.step()
        checkpoint(out/'latest.pt')
        if stage=='preheat':
            score=source_val_pck(model,source_val,native,cli.workers)
            if score>source_best_score:
                source_best_score=score
                source_best_step=step
                checkpoint(source_best_path)
        if cli.mode=='smoke' and step==150:
            # Exercise complete restoration, including iterators and random states.
            saved={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            load(out/'latest.pt')
            assert all(torch.equal(saved[k],v.detach().cpu()) for k,v in model.state_dict().items())
        record={'seed':seed,'iterator_seeds':{'source':source_seed,'target':target_seed},'method':method,'mode':cli.mode,'step':step,'stage':stage,'native_loss_range':[min(traces),max(traces)],
            'optimizer_updates':counts,'source_presented':src.presented,'target_presented':tgt.presented,
            'elapsed_seconds':time.monotonic()-started,'inference_role':cfg['inference_role'],'source_best_score':source_best_score,'source_best_step':source_best_step,
            'learning_rates':{n:[g['lr'] for g in o.param_groups] for n,o in optimizers.items()}}
        save(out/'progress.json',record)
        with (out/'progress_history.jsonl').open('a') as history:history.write(json.dumps(record)+'\n')
    checkpoint(out/'final.pt')
    assert all(torch.isfinite(p).all() for p in model.parameters())
    save(out/'completion.json',{'status':'PASS','seed':seed,'iterator_seeds':{'source':source_seed,'target':target_seed},'method':method,'mode':cli.mode,'steps':step,'checkpoint':str(out/'final.pt'),'source_best_path':str(source_best_path),'source_best_score':source_best_score,'source_best_step':source_best_step,
        'optimizer_updates':counts,'source_presented':src.presented,'target_presented':tgt.presented,
        'full_state_reload_checked':cli.mode=='smoke','elapsed_seconds':time.monotonic()-started,
        'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'no_target_eval_during_train':True})

if __name__=='__main__':main()
