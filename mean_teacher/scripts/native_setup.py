"""Pinned author main/pretrain/train with explicit source selection and state routing.

Only main() is transformed. Author pretrain/train/loss/EMA/augmentation functions
remain those executed by the already validated native Fly13 reproduction.
"""
import argparse
import ast
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import textwrap

from common import ROOT,save,read,sha,now,module
import author_runtime as runtime


def setup(method,stage):
    context=stage/'context';context.mkdir(parents=True,exist_ok=True)
    for name in ['compat_packages','downloads']:
        p=context/name
        if not p.exists():p.symlink_to(os.path.relpath(ROOT/name, p.parent),target_is_directory=True)
    p=context/method;p.mkdir(exist_ok=True)
    if not (p/'repo').exists():(p/'repo').symlink_to(os.path.relpath(ROOT/method/'repo', p),target_is_directory=True)
    runtime.ROOT=context
    ns,guard,torch,np=runtime.setup(method)
    torch.set_num_threads(4)
    return ns,guard,torch,np


class MainEdits(ast.NodeTransformer):
    def __init__(self,method):
        self.method=method;self.selection_tests=0;self.selection_assigns=0
        self.fixed_D_optimizer=0;self.fixed_D_scheduler=0;self.unified_boundary=0

    def visit_If(self,node):
        self.generic_visit(node)
        if (isinstance(node.test,ast.Compare) and isinstance(node.test.left,ast.Subscript)
            and isinstance(node.test.left.value,ast.Name) and node.test.left.value.id=='target_val_acc'
            and any(isinstance(v,ast.Name) and v.id=='best_acc' for v in node.test.comparators)):
            node.test.left.value.id='source_val_acc';self.selection_tests+=1
        return node

    def visit_Assign(self,node):
        self.generic_visit(node)
        if (any(isinstance(t,ast.Name) and t.id=='best_acc' for t in node.targets)
            and isinstance(node.value,ast.Subscript) and isinstance(node.value.value,ast.Name)
            and node.value.value.id=='target_val_acc'):
            node.value.value.id='source_val_acc';self.selection_assigns+=1
        return node

    def visit_Expr(self,node):
        self.generic_visit(node)
        call=node.value
        if (self.method=='daml' and isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
            and call.func.attr=='load_state_dict' and isinstance(call.func.value,ast.Name)
            and len(call.args)==1 and isinstance(call.args[0],ast.Subscript)):
            text=ast.dump(call.args[0])
            if "value='d_optimizer'" in text and call.func.value.id=='stu_optimizer':
                call.func.value.id='d_optimizer';self.fixed_D_optimizer+=1
                return ast.If(test=ast.parse("checkpoint.get('d_optimizer') is not None",mode='eval').body,
                              body=[node],orelse=[])
            if "value='lr_dscheduler'" in text and call.func.value.id=='lr_scheduler':
                call.func.value.id='lr_dscheduler';self.fixed_D_scheduler+=1
                return ast.If(test=ast.parse("checkpoint.get('lr_dscheduler') is not None",mode='eval').body,
                              body=[node],orelse=[])
        return node

    def visit_Call(self,node):
        self.generic_visit(node)
        if self.method=='unified' and isinstance(node.func,ast.Attribute) and node.func.attr=='load':
            if node.args and "get_checkpoint_path" in ast.dump(node.args[0]) and "best_pt" in ast.dump(node.args[0]):
                original=node.args[0]
                node.args[0]=ast.IfExp(test=ast.parse('args.pretrain',mode='eval').body,
                    body=ast.parse('args.pretrain',mode='eval').body,orelse=original)
                self.unified_boundary+=1
        return node


def install_main(ns,method,stage):
    source=Path(ns['__file__']).read_text();tree=ast.parse(source)
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    edits=MainEdits(method);new=edits.visit(original);ast.fix_missing_locations(new)
    assert edits.selection_tests==edits.selection_assigns==1
    if method=='daml':assert edits.fixed_D_optimizer==edits.fixed_D_scheduler==1
    else:assert edits.unified_boundary==1
    exec(compile(ast.Module(body=[new],type_ignores=[]),ns['__file__'],'exec'),ns)
    # Make the native textual label agree with the changed selection variable.
    # This does not affect any expression or function used for training.
    receipt=dict(author_source_sha256=sha(ns['__file__']),main_only_AST_changes=vars(edits),
        pretrain_and_train_recompiled=False,loss_EMA_and_augmentation_unchanged=True,
        source_validation_selects=True,target_validation_selects=False,
        DAML_resume_scope='correct state destination and allow absent untrained discriminator state')
    save(stage/'main_edits.json',receipt)
    (stage/'executed_main.ast.txt').write_text(ast.dump(new,include_attributes=False,indent=2)
        if sys.version_info>=(3,9) else ast.dump(new,include_attributes=False))


def arguments(ns,guard,method,kind,mode,seed,stage,selected=None):
    args=runtime.author_arguments(ns,guard,method,mode)
    args.seed=seed;args.workers=8;args.log=str(stage/'native_log')
    args.fly_source_yaml=str(ROOT/'configs/source_v13.yaml')
    args.fly_target_yaml=str(ROOT/'configs/target_v13.yaml')
    args.val_print_freq=500
    if kind=='preheat':
        args.pretrain_epoch=args.epochs=2 if mode=='smoke' else 40
        args.resume=args.pretrain=None
    else:
        assert selected is not None
        checkpoint=ns['torch'].load(str(selected),map_location='cpu')
        first_epoch=int(checkpoint['epoch'])+1
        args.pretrain_epoch=first_epoch
        args.epochs=first_epoch+(1 if mode=='smoke' else 30)
        args.resume=str(stage/'handoff.pt');args.pretrain=args.resume
    args.iters_per_epoch=2 if mode=='smoke' else 500
    args.print_freq=1 if mode=='smoke' else 100
    save(stage/'arguments.json',vars(args))
    return args


def seed_all(seed,torch,np):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    import imgaug
    imgaug.seed(seed)


def install_data(ns,mode):
    import fly_datasets as data
    data.register(ns)
    if mode=='smoke':
        original=ns['DataLoader']
        class SmallValidation:
            def __init__(self,dataset):self.dataset=dataset
            def __len__(self):return min(8,len(self.dataset))
            def __getitem__(self,index):return self.dataset[index]
            def __getattr__(self,key):return getattr(self.dataset,key)
        def loader(dataset,*a,**kw):
            if kw.get('shuffle') is False:dataset=SmallValidation(dataset)
            return original(dataset,*a,**kw)
        ns['DataLoader']=loader
    return data


def install_source_metric(ns,stage):
    """Aggregate the frozen PCK distances globally; only source selection changes."""
    kp=module('source_selection_pck',ROOT/'evaluator/keypoint_detection.py')
    active={'distances':None};original_accuracy=ns['accuracy'];original_validate=ns['validate']
    @functools.wraps(original_accuracy)
    def accuracy(output,target,*a,**kw):
        if active['distances'] is not None:
            active['distances'].append(kp.prepare_pck(output,target)[1])
        return original_accuracy(output,target,*a,**kw)
    ns['accuracy']=accuracy
    @functools.wraps(original_validate)
    def validate(loader,*a,**kw):
        dataset=loader.dataset;underlying=getattr(dataset,'dataset',dataset)
        source=getattr(dataset,'split',None)=='source_val'
        previous=getattr(underlying,'sigma',None)
        if source:underlying.sigma=2;active['distances']=[]
        try:
            result=original_validate(loader,*a,**kw)
            if source:
                np=ns['np'];distances=np.concatenate(active['distances'],axis=1)
                per_point,macro,_=kp.accuracy_from_dists(distances,list(range(13)),thr=.5)
                assert distances.shape[1]==len(dataset)
                result=dataset.group_accuracy(per_point)
                assert abs(result['all']-macro)<1e-12
                with (stage/'source_validation.jsonl').open('a') as out:
                    out.write(json.dumps(dict(samples=len(dataset),all=float(macro),
                        per_keypoint=per_point.tolist(),GT_sigma=2,metric='macro PCK@0.5'))+'\n')
            return result
        finally:
            if source:underlying.sigma=previous;active['distances']=None
    ns['validate']=validate
