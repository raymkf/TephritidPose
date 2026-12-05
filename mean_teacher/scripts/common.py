"""Frozen experiment paths and receipts. No model training implementation."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial.'+str(os.getpid()))
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m


def stage_path(seed,method,mode='formal'):
    return Path(os.environ.get('TEPHRITID_RUN_ROOT', ROOT))/'runs'/('seed'+str(seed))/method/mode


def selected_path(seed,mode='formal'):
    return stage_path(seed,'preheat',mode)/'selected.pt'


def optimizer_steps(optimizer):
    state=optimizer.state if hasattr(optimizer,'state') else optimizer['state']
    return sorted({int(v['step']) for v in state.values() if 'step' in v})


def canonical_state(state):
    return {k[7:] if k.startswith('module.') else k:v for k,v in state.items()}


def tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def model_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(canonical_state(state).items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def assert_model_equal(model,state):
    import torch
    a=canonical_state(model.state_dict());b=canonical_state(state)
    assert a.keys()==b.keys(),(a.keys()-b.keys(),b.keys()-a.keys())
    assert len(a)==646,len(a)
    for k,v in a.items():
        w=b[k];assert v.shape==w.shape and v.dtype==w.dtype,k
        assert torch.equal(v.detach().cpu(),w.detach().cpu()),k
    assert len([k for k in a if k.endswith('running_mean')])==107
    return model_digest(a)


def optimizer_names(model,optimizer):
    names={id(v):k.removeprefix('module.') if hasattr(k,'removeprefix') else k.replace('module.','',1)
           for k,v in model.named_parameters()}
    return [[names[id(p)] for p in group['params']] for group in optimizer.param_groups]


def assert_optimizer_equal(actual,expected):
    import torch
    a=actual.state_dict()
    assert len(a['param_groups'])==len(expected['param_groups'])
    for g,h in zip(a['param_groups'],expected['param_groups']):
        assert g==h,(g.keys(),h.keys())
    assert a['state'].keys()==expected['state'].keys()
    for k,state in a['state'].items():
        other=expected['state'][k];assert state.keys()==other.keys()
        for key,value in state.items():
            b=other[key]
            if torch.is_tensor(value):assert torch.equal(value.cpu(),b.cpu()),(k,key)
            else:assert value==b,(k,key)


def verify():
    assert not (ROOT/'STOP').exists(),'STOP requested'
    lock=read(ROOT/'source_sha256.json')
    for path,expected in lock['files'].items():assert sha(ROOT/path)==expected,'Frozen file changed: '+path
    return len(lock['files'])


def load_checkpoint(path):
    import torch
    return torch.load(str(path),map_location='cpu')
