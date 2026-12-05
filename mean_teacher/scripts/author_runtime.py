"""Run the pinned authors' actual main(), with isolated legacy API compatibility and receipts."""
import argparse
import ast
import contextlib
import functools
import hashlib
import importlib.util
import inspect
import io
import json
import os
import sys
import time
import types
from pathlib import Path
from datetime import datetime, timezone

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("TEPHRITID_ASSETS", ROOT.parent / "assets"))

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)

def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()

def setup(method):
    import numpy as np
    for name, value in (("int", int), ("float", float), ("bool", bool), ("complex", complex)):
        if name not in np.__dict__:
            setattr(np, name, value)
    sys.path.insert(0, str(BASE / "site_packages"))
    sys.path.insert(0, str(ROOT / "compat_packages"))
    repo = ROOT / method / "repo"
    sys.path.insert(0, str(repo))
    os.chdir(str(repo))
    import torch
    import torchvision.models.resnet as resnet
    if not hasattr(resnet, "model_urls"):
        resnet.model_urls = {"resnet101": "https://download.pytorch.org/models/resnet101-cd907fc2.pth"}
    compat = types.ModuleType("torchvision.models.utils")
    def local_public_model(url, *args, **kwargs):
        assert str(url).endswith("resnet101-cd907fc2.pth"), url
        return torch.load(str(BASE / "resnet101-cd907fc2.pth"), map_location="cpu")
    compat.load_state_dict_from_url = local_public_model
    sys.modules["torchvision.models.utils"] = compat
    # Execute the original SciPy1.2.1 image functions, including its bytescale semantics.
    legacy_path = ROOT / "downloads/scipy_legacy_pilutil.py"
    spec = importlib.util.spec_from_file_location("author_legacy_pilutil", str(legacy_path))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    import scipy.misc
    for name in ("imread", "imresize", "imrotate", "imsave", "toimage", "fromimage", "bytescale"):
        setattr(scipy.misc, name, getattr(legacy, name))
    path = repo / "train_animal.py"
    original = path.read_text()
    text = original
    old = "candidates = torch.arange(0, k)[conf_table[_b]]"
    new = "candidates = torch.arange(0, k, device=conf_table.device)[conf_table[_b]].detach().cpu().numpy()"
    replacements = text.count(old)
    assert replacements in (1, 2), replacements
    text = text.replace(old, new)
    tree = ast.parse(text, filename=str(path))
    original_tree = ast.parse(original)
    a = next(x for x in original_tree.body if isinstance(x, ast.FunctionDef) and x.name == "main")
    b = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "main")
    assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    guard = tree.body[-1]
    assert isinstance(guard, ast.If) and isinstance(guard.body[-1], ast.Expr)
    assert isinstance(guard.body[-1].value, ast.Call) and guard.body[-1].value.func.id == "main"
    module = ast.Module(body=tree.body[:-1], type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {"__name__": "pinned_author_native", "__file__": str(path)}
    exec(compile(module, str(path), "exec"), ns)
    evidence = ROOT / method / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "executed_train_animal.py").write_text(text)
    save(evidence / "compatibility.json", dict(
        official_train_sha256=sha(path), executed_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
        main_AST_identical=True, CUDA_index_compatibility_replacements=replacements,
        numpy_aliases=True, original_SciPy12_pilutil_sha256=sha(legacy_path),
        local_ImageNet_asset_sha256=sha(BASE / "resnet101-cd907fc2.pth"),
        loss_optimizer_EMA_scheduler_selection_native=True,
        no_current_framework_runner_or_data_util_imported=True))
    return ns, guard, torch, np

def author_arguments(ns, guard, method, mode):
    argv = ["train_animal.py", "--image-path", "animal_data", "--source", "synthetic_animal_sp_all",
        "--target", "real_animal_all", "--target_ssl", "real_animal_all_mt", "--train_on_all_cat",
        "--log", str(ROOT / method / "runs" / mode / "logs/syn2real"),
        "--debug", "--seed", "0", "--pretrain-epoch", "40",
        "--rotation_stu", "60", "--shear_stu", "-30", "30", "--translate_stu", "0.05", "0.05",
        "--scale_stu", "0.6", "1.3", "--color_stu", "0.25", "--blur_stu", "0",
        "--rotation_tea", "60", "--shear_tea", "-30", "30", "--translate_tea", "0.05", "0.05",
        "--scale_tea", "0.6", "1.3", "--color_tea", "0.25", "--blur_tea", "0", "--k", "1",
        "-b", "32", "--mask-ratio", "0.5", "--decoder-name", str(BASE / "decoder_animal_0_1.pth.tar"),
        "--s2t-freq", "0.5", "--s2t-alpha", "0", "1", "--t2s-freq", "0.5", "--t2s-alpha", "0", "1",
        "--occlude-rate", "0.5", "--occlude-thresh", "0.9", "--workers", "8"]
    if method == "unified":
        argv += ["--lambda_c", "1"]
    sys.argv = argv
    parser_module = ast.Module(body=guard.body[:-1], type_ignores=[])
    ast.fix_missing_locations(parser_module)
    exec(compile(parser_module, ns["__file__"], "exec"), ns)
    args = ns["args"]
    assert args.workers == 8 and args.arch == "pose_resnet101" and args.k == 1
    assert args.epochs == 70 and args.pretrain_epoch == 40 and args.iters_per_epoch == 500
    assert args.resume is None and args.pretrain is None
    save(ROOT / method / "evidence/author_arguments.json", dict(argv=argv, original_defaults=vars(args).copy(),
         requested_override="workers=8", native_NumPy_seeding_preserved=True))
    if mode == "smoke":
        args.epochs, args.pretrain_epoch, args.iters_per_epoch = 2, 1, 20
    return args

def preflight(ns, args, torch, method):
    import importlib
    torch.set_num_threads(1)
    torch.manual_seed(0)  # CPU probe only; formal follows the author's main seed behavior.
    datasets = ns["datasets"]
    T = ns["T"]
    source = datasets.synthetic_animal_sp_all(is_train=True, **vars(args))
    source_val = datasets.synthetic_animal_sp_all(is_train=False, **vars(args))
    target = datasets.real_animal_all(is_train=False, **vars(args))
    transform = T.Compose([T.RandomAffineRotation(args.rotation_stu,args.shear_stu,args.translate_stu,args.scale_stu),T.ToTensor()])
    mt = datasets.real_animal_all_mt(is_train=True, transforms_stu=transform, transforms_tea=transform, **vars(args))
    assert (len(source),len(source_val),len(mt),len(target)) == (16000,4000,14903,3537)
    checks = {}
    for name in ("synthetic_animal_sp_all", "real_animal_all", "real_animal_all_mt"):
        module = importlib.import_module("lib.datasets." + name)
        actual = module.color_normalize(torch.full((3,2,2),.5), source.mean, source.std)
        assert torch.equal(actual, torch.full((3,2,2),.5)-source.mean[:,None,None])
        checks[name] = inspect.getsourcefile(module.color_normalize)
    for ds in (source, mt):
        loader = torch.utils.data.DataLoader(ds,batch_size=2,shuffle=False,num_workers=8)
        it = iter(loader)
        sample = next(it)
        assert sample[0].shape == (2,3,256,256) and torch.isfinite(sample[0]).all()
        assert sample[1].shape == (2,18,64,64)
        if hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()
    model = ns["models"].pose_resnet101(num_keypoints=18, pretrained_backbone=True).eval()
    with torch.no_grad():
        output = model(source_val[0][0].unsqueeze(0))
    heatmap = output[0] if isinstance(output,tuple) else output
    assert heatmap.shape == (1,18,64,64) and torch.isfinite(heatmap).all()
    result = dict(status="PASS", method=method, workers=8, CUDA_initialized=torch.cuda.is_initialized(),
        data_counts=dict(source_train=16000,source_val=4000,target_train=14903,target_val=3537),
        original_normalization_bindings=checks, original_legacy_SciPy_image_implementation=True,
        new_training_updates=0, current_framework_not_used=True)
    assert not result["CUDA_initialized"]
    save(ROOT / method / "receipts/preflight.json", result)
    print(json.dumps(result), flush=True)

class SmallEvaluation:
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return min(128, len(self.dataset))
    def __getitem__(self, index):
        return self.dataset[index]
    def __getattr__(self, key):
        return getattr(self.dataset, key)

def optimizer_steps(opt):
    return sorted(set(int(v["step"]) for v in opt.state.values() if "step" in v))

def run_main(ns, args, torch, np, method, mode):
    out = ROOT / method / "runs" / mode
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "completion.json").exists() and not (out / "progress.json").exists()
    state = {"method":method,"mode":mode,"seed":0,"workers":8,"pid":os.getpid(),
             "iterations":0,"preheat_iterations":0,"adaptation_iterations":0,"started_at":now()}
    refs = {}
    evaluation_history = {}
    if mode == "smoke":
        original_loader = torch.utils.data.DataLoader
        def small_loader(dataset, *a, **kw):
            if kw.get("shuffle") is False:
                dataset = SmallEvaluation(dataset)
            return original_loader(dataset, *a, **kw)
        torch.utils.data.DataLoader = small_loader
        ns["DataLoader"] = small_loader

    def snapshot(values, name):
        data = dict(method=method, mode=mode, epoch=int(values.get("epoch",args.epochs-1)),
            student=values["student"].state_dict(), teacher=values["teacher"].state_dict(),
            optimizer=values["stu_optimizer"].state_dict(), scheduler=values["lr_scheduler"].state_dict(),
            args=vars(args).copy(), nominal_iterations=int(state["iterations"]))
        if "D_img" in values:
            data.update(discriminator=values["D_img"].state_dict(),
                discriminator_optimizer=values["d_optimizer"].state_dict(),
                discriminator_scheduler=values["lr_dscheduler"].state_dict())
        temp = out / (name + ".pt.partial")
        torch.save(data, str(temp))
        temp.replace(out / (name + ".pt"))

    for name in ("pretrain","train"):
        original = ns[name]
        signature = inspect.signature(original)
        def wrap(*callargs, _fn=original, _sig=signature, _name=name, **kwargs):
            bind = _sig.bind(*callargs,**kwargs).arguments
            epoch = int(bind["epoch"])
            parent = inspect.currentframe().f_back.f_locals
            if _name == "train" and epoch == args.pretrain_epoch:
                selected = Path(parent["logger"].get_checkpoint_path("best_pt"))
                assert selected.exists()
                transition = dict(selected_preheat=str(selected),selected_preheat_sha256=sha(selected),
                    selection="author main target-evaluation best_pt", student_Adam_steps=optimizer_steps(bind["stu_optimizer"]),
                    student_Adam_state_entries=len(bind["stu_optimizer"].state),
                    student_lr=bind["stu_optimizer"].param_groups[0]["lr"],
                    teacher_alpha=args.teacher_alpha, original_optimizer_continuity=True)
                if "d_optimizer" in bind:
                    transition["D_Adam_steps"]=optimizer_steps(bind["d_optimizer"])
                    transition["D_lr"]=bind["d_optimizer"].param_groups[0]["lr"]
                save(out/"transition.json",transition)
            state.update(phase="PREHEAT" if _name=="pretrain" else "ADAPTATION",epoch=epoch,last_activity_at=now())
            save(out/"progress.json",state)
            value = _fn(*callargs,**kwargs)
            state["iterations"] += args.iters_per_epoch
            key = "preheat_iterations" if _name=="pretrain" else "adaptation_iterations"
            state[key] += args.iters_per_epoch
            state.update(student_Adam_steps=optimizer_steps(bind["stu_optimizer"]),
                         student_lr=bind["stu_optimizer"].param_groups[0]["lr"],last_activity_at=now())
            if "d_optimizer" in bind:
                state.update(D_Adam_steps=optimizer_steps(bind["d_optimizer"]),D_lr=bind["d_optimizer"].param_groups[0]["lr"])
            save(out/"progress.json",state)
            return value
        ns[name] = functools.wraps(original)(wrap)
    original_validate = ns["validate"]
    def validate(*a, **kw):
        parent = inspect.currentframe().f_back.f_locals
        epoch = int(parent["epoch"])
        loader = a[0] if a else kw["val_loader"]
        names = (("val_source_loader", "source"), ("val_target_loader", "target"),
                 ("val_target_loader_horse", "horse"), ("val_target_loader_tiger", "tiger"))
        split = next(tag for name, tag in names if parent.get(name) is loader)
        state.update(phase="EVALUATION",last_activity_at=now())
        save(out/"progress.json",state)
        value = original_validate(*a,**kw)
        assert all(np.isfinite(float(x)) for x in value.values())
        record = dict(epoch=epoch,split=split,metrics=value,
                      role="Student" if epoch<args.pretrain_epoch else "Teacher",
                      iterations=state["iterations"],samples=len(loader.dataset),completed_at=now())
        evaluation_history.setdefault(epoch,{})[split] = record
        with (out/"evaluations.jsonl").open("a") as f:
            f.write(json.dumps(record)+"\n")
        if epoch == args.epochs-1 and split == "tiger":
            refs.update(parent.copy())
            refs["target_val_acc_t"] = value
            snapshot(refs,"final")
        state.update(last_activity_at=now())
        save(out/"progress.json",state)
        return value
    ns["validate"] = validate
    ns["main"](args)  # Unchanged author main controls training, EMA, optimizer continuity and selection.
    assert state["preheat_iterations"] == args.pretrain_epoch*args.iters_per_epoch
    assert state["adaptation_iterations"] == (args.epochs-args.pretrain_epoch)*args.iters_per_epoch
    assert (out/"final.pt").exists()
    result = dict(status="PASS",method=method,seed=0,workers=8,role="Teacher",selection="author native last epoch",
        checkpoint=str(out/"final.pt"),checkpoint_sha256=sha(out/"final.pt"),
        source=refs["source_val_acc"],target=refs["target_val_acc"],
        by_animal={"horse":refs["target_val_acc_h"],"tiger":refs["target_val_acc_t"]},
        native_target_evaluation_selection_preserved=True,preheat_iterations=state["preheat_iterations"],
        adaptation_iterations=state["adaptation_iterations"],author_main_used=True,
        current_framework_used=False,compatibility_only=True,completed_at=now())
    result["author_checkpoints"] = {}
    for label in ("best_pt","best"):
        path = Path(refs["logger"].get_checkpoint_path(label))
        if path.exists():
            checkpoint = torch.load(str(path),map_location="cpu")
            selected_epoch = int(checkpoint["epoch"])
            del checkpoint
            metrics = evaluation_history[selected_epoch]
            result["author_checkpoints"][label] = dict(checkpoint=str(path),sha256=sha(path),epoch=selected_epoch,
                role=metrics["target"]["role"],selection="author target validation all-PCK best",
                source=metrics["source"]["metrics"],target=metrics["target"]["metrics"],
                by_animal={animal:metrics[animal]["metrics"] for animal in ("horse","tiger")})
        else:
            result["author_checkpoints"][label] = dict(checkpoint=None,
                reason="author main did not save this label; its best score spans both stages")
    save(out/"results.json",result)
    state.update(status="COMPLETE_EXECUTION",phase="COMPLETE",last_activity_at=now())
    save(out/"progress.json",state)
    save(out/"completion.json",state)
    sys.stderr.write("AUTHOR_NATIVE_COMPLETE "+json.dumps(result)+"\n")
    sys.stderr.flush()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--method",choices=("unified","daml"),required=True)
    ap.add_argument("--mode",choices=("preflight","smoke","formal"),required=True)
    ap.add_argument("--workers",type=int,default=8)
    cli=ap.parse_args()
    assert cli.workers==8
    if cli.mode=="preflight":
        os.environ["CUDA_VISIBLE_DEVICES"]=""
    ns,guard,torch,np=setup(cli.method)
    torch.set_num_threads(1)
    args=author_arguments(ns,guard,cli.method,cli.mode)
    if cli.mode=="preflight":
        preflight(ns,args,torch,cli.method)
        return
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("0","1") and torch.cuda.device_count()==1
    assert json.loads((ROOT/cli.method/"receipts/preflight.json").read_text())["status"]=="PASS"
    run_main(ns,args,torch,np,cli.method,cli.mode)

if __name__=="__main__":
    main()
