"""Native midterm datasets and deterministic, resumable batch delivery."""
import argparse
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def install(method):
    for alias, typ in [('int', int), ('float', float)]:
        if alias not in np.__dict__:
            setattr(np, alias, typ)
    import types
    import torchvision.models.resnet as tvresnet
    if not hasattr(tvresnet, 'model_urls'):
        tvresnet.model_urls = {'resnet101': 'https://download.pytorch.org/models/resnet101-cd907fc2.pth'}
    compat = types.ModuleType('torchvision.models.utils')
    compat.load_state_dict_from_url = torch.hub.load_state_dict_from_url
    sys.modules.setdefault('torchvision.models.utils', compat)
    sys.path.insert(0, str(Path(os.environ.get('TEPHRITID_ASSETS', ROOT.parent / 'assets')) / 'site_packages'))
    sys.path.insert(0, str(ROOT / 'third_party' / ('uda' if method in ['uda', 'preheat'] else 'daml')))
    sys.path.insert(0, str(ROOT / 'third_party'))


def arguments(method):
    cfg = json.loads((ROOT / 'configs/protocol.json').read_text())
    a = dict(cfg['native_arguments'])
    a.update(source_yaml=str(ROOT / 'configs/source_clean.yaml'),
             target_yaml=str(ROOT / 'configs/target_v12_midterm.yaml'))
    if method == 'uda' or method == 'preheat':
        a['lambda_c'] = 1.0
    return argparse.Namespace(**a)


def native(method, args):
    name = 'uda_train_animal.py' if method in ['uda', 'preheat'] else 'daml_train_animal.py'
    path = ROOT / 'third_party' / name
    text = path.read_text()
    assert 'scaler = torch.cuda.amp.GradScaler()' in text
    text = text.replace('scaler = torch.cuda.amp.GradScaler()', 'scaler = args.scaler')
    if method == 'daml':
        old = 'from lib.models.loss import JointsMSELoss, ConsLoss, SimCCLoss'
        assert old in text
        text = text.replace(old, 'from daml_icme2024_loss_original import JointsMSELoss, ConsLoss, SimCCLoss')
        # Keep original sampling; only make the GPU boolean index CPU-compatible.
        text = text.replace('torch.arange(0, k)[conf_table[_b]]',
                            'torch.arange(0, k)[conf_table[_b].detach().cpu()]')
    text = text.replace('np.int)', 'int)')
    old = 'scaler.scale(loss_all).backward()'
    assert old in text
    text = text.replace(old, 'args.audit_loss(loss_all)\n        ' + old)
    scope = {'__name__': 'midterm_native', '__file__': str(path)}
    exec(compile(text, str(path), 'exec'), scope)
    return argparse.Namespace(**scope)


def datasets_for(args, eval_domain=None, eval_split=None):
    import lib.datasets as datasets
    import lib.transforms.keypoint_detection as T
    if eval_domain:
        values = vars(args).copy()
        values['source_eval_split'] = eval_split
        values['eval_split'] = eval_split
        factory = 'fly_ultra_source' if eval_domain == 'source' else 'fly_ultra_target'
        return datasets.__dict__[factory](is_train=False, **values)
    source = datasets.fly_ultra_source(is_train=True, **vars(args))
    def affine():
        return T.Compose([T.RandomAffineRotation(args.rotation_stu, args.shear_stu,
                         args.translate_stu, args.scale_stu), T.ToTensor()])
    # The DAML fly adapter includes its color/blur settings in the dataset.
    target = datasets.fly_ultra_target_mt(is_train=True, transforms_stu=affine(),
                                         transforms_tea=affine(), **vars(args))
    # Training uses target bbox and images only, regardless of legacy label availability.
    for sample in target.samples:
        assert all(float(v) > 0 for v in sample['bbox_norm'][2:]), 'Invalid target bbox'
        sample['keypoints_norm'] = None
    return source, target


class SeededDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, pair):
        index, draw = pair
        # Each occurrence has its own augmentation stream, independent of worker prefetch.
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        seed = (self.seed + draw * 1000003) % (2**32 - 1)
        random.seed(seed)
        np.random.seed(seed)
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        try:
            return self.dataset[index]
        finally:
            random.setstate(before[0])
            np.random.set_state(before[1])
            torch.set_rng_state(before[2])


class InfiniteBatches:
    def __init__(self, n, batch, seed):
        self.n, self.batch, self.seed = n, batch, seed
        self.start = 0
        assert n >= batch
    def __iter__(self):
        batch_number = self.start
        batches_per_cycle = self.n // self.batch
        last_cycle, order = -1, None
        while True:
            cycle, slot = divmod(batch_number, batches_per_cycle)
            if cycle != last_cycle:
                g = torch.Generator().manual_seed(self.seed + cycle)
                order = torch.randperm(self.n, generator=g).tolist()
                last_cycle = cycle
            indices = order[slot * self.batch:(slot + 1) * self.batch]
            yield [(i, batch_number * self.batch + j) for j, i in enumerate(indices)]
            batch_number += 1


class StatefulIterator:
    def __init__(self, dataset, batch, seed, workers):
        self.dataset, self.batch, self.seed = dataset, batch, seed
        self.consumed = 0
        self.sampler = InfiniteBatches(len(dataset), batch, seed)
        self.loader = torch.utils.data.DataLoader(SeededDataset(dataset, seed + 777),
            batch_sampler=self.sampler, num_workers=workers, pin_memory=True,
            persistent_workers=bool(workers), generator=torch.Generator().manual_seed(seed + 999))
        self.iterator = None
    def __next__(self):
        if self.iterator is None:
            self.sampler.start = self.consumed
            self.iterator = iter(self.loader)
        batch = next(self.iterator)
        self.consumed += 1
        return batch
    def state_dict(self):
        return dict(consumed=self.consumed, batch=self.batch, seed=self.seed, size=len(self.dataset))
    def close(self):
        it = getattr(self.loader, '_iterator', None)
        if it is None:
            it = self.iterator
        if it is not None and hasattr(it, '_shutdown_workers'):
            it._shutdown_workers()
        self.iterator = None
        self.loader._iterator = None
    def load_state_dict(self, s):
        assert (s['batch'], s['seed'], s['size']) == (self.batch, self.seed, len(self.dataset))
        self.close()
        self.consumed = s['consumed']


def evaluate(model, args, domain, split, with_map=True):
    from fly_eval import validate_fly
    ds = datasets_for(args, domain, split)
    args = copy.deepcopy(args)
    args.eval_map = with_map
    # Evaluation has a private loader RNG and cannot perturb training sample order.
    loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=4,
                                        generator=torch.Generator().manual_seed(900003))
    before = rng_state()
    try:
        from lib.models.loss import JointsMSELoss
        acc, details = validate_fly(loader, model, JointsMSELoss(), None, args,
                                   torch.device('cuda'), return_details=True)
        return dict(accuracy=acc, details=details, instances=len(ds))
    finally:
        restore_rng(before)


def optimizer_steps(opt):
    return sorted(set(int(v['step'].item()) if torch.is_tensor(v.get('step')) else int(v['step'])
                      for v in opt.state.values() if 'step' in v))
