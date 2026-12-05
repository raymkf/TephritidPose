"""Execute pinned Unified/DAML main; no replacement training loop."""
import argparse
import os
from pathlib import Path
import resource
import sys

from common import save, selected_path, stage_path, verify


def run(method,kind,mode,seed,stage,external_checkpoint=None,adapt_epochs=None):
    import native_setup as native

    ns,guard,torch,np=native.setup(method,stage)
    selected=(external_checkpoint or selected_path(seed,mode)) if kind=='adapt' else None
    if selected:
        checkpoint=torch.load(str(selected),map_location='cpu')
        checkpoint['teacher']=checkpoint['student']
        checkpoint['handoff']='Student and Teacher use the selected Student; Adam/scheduler from exact same selected epoch'
        torch.save(checkpoint,stage/'handoff.pt');del checkpoint
    args=native.arguments(ns,guard,method,kind,mode,seed,stage,selected)
    if adapt_epochs is not None:
        args.epochs=args.pretrain_epoch+adapt_epochs
        save(stage/'arguments.json',vars(args))
    native.install_data(ns,mode);native.install_main(ns,method,stage)
    native.install_source_metric(ns,stage);native.seed_all(seed,torch,np)
    assert torch.cuda.device_count()==1
    import observe
    state,refs,original_save=observe.install(ns,args,method,kind,mode,seed,stage,selected)
    previous_stdout=sys.stdout
    try:ns['main'](args)
    finally:sys.stdout=previous_stdout
    observe.finalize(ns,args,method,kind,mode,seed,stage,state,refs,original_save)


def main(method=None):
    parser=argparse.ArgumentParser(description=__doc__)
    if method is None:
        parser.add_argument('--method', choices=['unified', 'daml'], required=True)
    parser.add_argument('--kind', choices=['preheat', 'adapt'], required=True)
    parser.add_argument('--mode',choices=['smoke','formal'],default='formal')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--checkpoint',type=Path,help='External selected source pretraining checkpoint')
    parser.add_argument('--adapt-epochs',type=int,help='Limit the number of formal adaptation epochs')
    args=parser.parse_args()
    method = method or args.method
    for variable in ('TEPHRITID_DATASET', 'TEPHRITID_CROP_CACHE', 'TEPHRITID_ASSETS', 'TEPHRITID_RUN_ROOT'):
        value = os.environ.get(variable)
        if value:
            os.environ[variable] = str(Path(value).resolve())
    verify()
    if args.checkpoint or args.adapt_epochs is not None:
        if args.kind!='adapt' or args.mode!='formal':
            parser.error('--checkpoint and --adapt-epochs require formal adaptation')
    if args.adapt_epochs is not None and not 1<=args.adapt_epochs<=30:
        parser.error('--adapt-epochs must be between 1 and 30')
    if args.checkpoint:
        args.checkpoint=args.checkpoint.resolve(strict=True)
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(4096,hard),hard))
    stage_method = 'preheat' if args.kind == 'preheat' else method
    stage = stage_path(args.seed, stage_method, args.mode)
    stage.mkdir(parents=True, exist_ok=True)
    assert not (stage/'completion.json').exists(), 'Preserve completed stage'
    run(method, args.kind, args.mode, args.seed, stage, args.checkpoint, args.adapt_epochs)


if __name__=='__main__':main()
