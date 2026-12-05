"""Passive budget/state audits, selected-epoch snapshots, and native main execution."""
import functools
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import sys

from common import (ROOT,save,read,sha,now,optimizer_steps,optimizer_names,
                    assert_model_equal,assert_optimizer_equal,model_digest)


def install(ns,args,method,kind,mode,seed,stage,selected=None):
    torch,np=ns['torch'],ns['np'];original_save=torch.save
    selected_checkpoint=torch.load(str(selected),map_location='cpu') if selected else None
    expected_initial_steps=optimizer_steps(selected_checkpoint['stu_optimizer']) if selected_checkpoint else []
    state=dict(status='STARTING',method=method,kind=kind,mode=mode,seed=seed,workers=8,
        pid=os.getpid(),started_at=now(),epochs_completed=0,iterations=0,student_updates=0,
        discriminator_updates=0,expected_initial_Adam_steps=expected_initial_steps,
        target_validation_selection=False,target_test_loaded_by_training=False)
    refs={};wrapped_opts=set()

    def update():
        state['updated_at']=now();save(stage/'progress.json',state)

    def wrap_opt(optimizer,label):
        if id(optimizer) in wrapped_opts:return
        wrapped_opts.add(id(optimizer));old=optimizer.step
        @functools.wraps(old)
        def step(*a,**kw):
            value=old(*a,**kw);state[label+'_updates']+=1
            count=state[label+'_updates']
            if count==1 or count%100==0:update()
            return value
        optimizer.step=step

    def add_metadata(payload,values):
        item=dict(payload)
        item.update(shared_experiment=True,seed=seed,kind=kind,method=method,
            source_selection='source-val macro all PCK@0.5; earliest exact tie; GTsigma2',
            source_val_score=float(values.get('source_val_acc',{}).get('all',-1)),
            optimizer_param_names=optimizer_names(values['student'],values['stu_optimizer']),
            actual_optimizer_steps=optimizer_steps(values['stu_optimizer']),
            rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state_all()),
            AMP_state=None,AMP_policy='native GradScaler recreated inside each native train/pretrain call',
            target_test_selection=False)
        return item

    def checkpoint_save(obj,path,*a,**kw):
        parent=inspect.currentframe().f_back.f_locals
        if isinstance(obj,dict) and 'student' in obj and 'stu_optimizer' in obj and 'student' in parent:
            obj=add_metadata(obj,parent)
        return original_save(obj,path,*a,**kw)
    torch.save=checkpoint_save

    logger_base=ns['CompleteLogger']
    class Logger(logger_base):
        def write(self,*a,**kw):
            values=inspect.currentframe().f_back.f_locals
            # The original target-best textual label now represents source-best.
            if a and isinstance(a[0],str):a=(a[0].replace('Target(best):','Source(best):'),)+a[1:]
            result=super().write(*a,**kw)
            if a and str(a[0]).startswith('Epoch: ') and 'student' in values and 'best_acc' in values:
                content={k:values[k].state_dict() for k in ['student','teacher','stu_optimizer','lr_scheduler']}
                for k in ['D_img','d_optimizer','lr_dscheduler']:
                    if k in values:content[k]=values[k].state_dict()
                content.update(epoch=int(values['epoch']),args=args)
                content=add_metadata(content,values)
                tmp=stage/'latest_complete.pt.partial';original_save(content,str(tmp));tmp.replace(stage/'latest_complete.pt')
                state['epochs_completed']+=1;state['epoch']=int(values['epoch'])
                state['native_source_PCK']=float(values['source_val_acc']['all'])
                state['native_target_monitor_PCK']=float(values['target_val_acc']['all'])
                state['student_Adam_steps']=optimizer_steps(values['stu_optimizer'])
                state['student_lr']=values['stu_optimizer'].param_groups[0]['lr']
                refs.update(values);update()
            return result
    ns['CompleteLogger']=Logger

    for name in ['pretrain','train']:
        original=ns[name];signature=inspect.signature(original)
        @functools.wraps(original)
        def execute(*a,_fn=original,_signature=signature,_name=name,**kw):
            call=_signature.bind(*a,**kw).arguments
            parent=inspect.currentframe().f_back.f_locals
            student=call['student'];opt=call['stu_optimizer']
            state['status']='RUNNING';state['epoch']=int(call['epoch']);state['native_function']=_name
            refs.update(parent)
            if not (stage/'initialization.json').exists():
                teacher=call.get('teacher')
                audit=dict(status='PASS',at=now(),method=method,kind=kind,mode=mode,seed=seed,
                    workers=8,source_checkpoint=str(selected) if selected else None,
                    initial_Adam_steps=optimizer_steps(opt),Adam_entries=len(opt.state),
                    initial_state_sha256=model_digest(student.state_dict()),
                    optimizer_param_names=optimizer_names(student,opt),
                    selected_optimizer_restored=False,whole_model_and_BN_restored=False,
                    parameter_updates_before_audit=0)
                if selected_checkpoint is not None:
                    assert_model_equal(student,selected_checkpoint['student'])
                    assert teacher is not None
                    assert_model_equal(teacher,selected_checkpoint['student'])
                    assert_optimizer_equal(opt,selected_checkpoint['stu_optimizer'])
                    assert optimizer_names(student,opt)==selected_checkpoint['optimizer_param_names']
                    expected_schedule=dict(selected_checkpoint['lr_scheduler'])
                    expected_schedule['last_epoch']+=1
                    expected_schedule['_step_count']+=1
                    assert parent['lr_scheduler'].state_dict()==expected_schedule
                    audit.update(whole_model_and_BN_restored=True,selected_optimizer_restored=True,
                        all_model_tensors=646,BN_layers=107,
                        selected_epoch=selected_checkpoint['epoch'],
                        selected_Adam_steps=expected_initial_steps,
                        scheduler_at_first_train=parent['lr_scheduler'].state_dict(),
                        scheduler_clock='selected clock plus one unchanged native start-of-epoch scheduler.step')
                else:
                    assert not opt.state and args.resume is None and args.pretrain is None
                    audit['initialization']='fresh pinned author ImageNet ResNet101; no smoke state reused'
                if 'd_optimizer' in call:
                    assert not call['d_optimizer'].state,'DAML discriminator must start fresh'
                    audit.update(discriminator_fresh=True,discriminator_Adam_entries=0)
                save(stage/'initialization.json',audit)
            wrap_opt(opt,'student')
            if 'd_optimizer' in call:wrap_opt(call['d_optimizer'],'discriminator')
            update();value=_fn(*a,**kw)
            state['iterations']+=args.iters_per_epoch
            state['student_Adam_steps']=optimizer_steps(opt);update()
            return value
        ns[name]=execute

    update()
    return state,refs,original_save


def finalize(ns,args,method,kind,mode,seed,stage,state,refs,original_save):
    torch=ns['torch']
    epochs=args.pretrain_epoch if kind=='preheat' else args.epochs-args.pretrain_epoch
    expected=epochs*args.iters_per_epoch
    assert state['iterations']==expected,(state['iterations'],expected)
    assert state['student_updates']==expected,(state['student_updates'],expected)
    if method=='daml' and kind!='preheat':assert state['discriminator_updates']==expected
    if kind=='preheat':
        best=Path(refs['logger'].get_checkpoint_path('best_pt'));assert best.exists()
        checkpoint=torch.load(str(best),map_location='cpu')
        steps=optimizer_steps(checkpoint['stu_optimizer'])
        assert steps==[(checkpoint['epoch']+1)*args.iters_per_epoch],steps
        assert checkpoint['source_val_score']>=0
        os.link(best,stage/'selected.pt')
        selection=dict(status='PASS',seed=seed,checkpoint=str(stage/'selected.pt'),
            sha256=sha(stage/'selected.pt'),selected_epoch=int(checkpoint['epoch']),
            source_val_PCK=float(checkpoint['source_val_score']),selected_Adam_steps=steps,
            final_preheat_steps=expected,selection='source-val macro all PCK@0.5; earliest exact tie',
            whole_state_from_selected_epoch=True,target_val_selection=False,target_test_selection=False)
        save(stage/'selection.json',selection)
        del checkpoint
    (stage/'latest_complete.pt').replace(stage/'final.pt')
    actual_steps=optimizer_steps(refs['stu_optimizer'])
    initial=state['expected_initial_Adam_steps'][0] if state['expected_initial_Adam_steps'] else 0
    assert actual_steps==[initial+expected],(actual_steps,initial,expected)
    state.update(status='COMPLETE_EXECUTION',completed_at=now(),final_checkpoint=str(stage/'final.pt'),
        final_checkpoint_sha256=sha(stage/'final.pt'),student_Adam_steps=actual_steps)
    save(stage/'progress.json',state);save(stage/'completion.json',state)
    print('NATIVE_STAGE_COMPLETE',json.dumps(state),file=sys.stderr,flush=True)
