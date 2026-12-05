"""Isolated v1.3 data adapter. Never imports thesis training entry points."""
import csv
import copy
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ['TEPHRITID_DATASET'])
MANIFEST = DATA/'metadata/images.csv'
PUBLIC = Path(os.environ.get('TEPHRITID_ASSETS', ROOT.parent / 'assets'))/'resnet101-cd907fc2.pth'

def manifest_rows():
    rows=list(csv.DictReader(MANIFEST.open()))
    evaluation={r['sample_id']:r['split'] for r in csv.DictReader((DATA/'metadata/target_evaluation_split.csv').open())}
    for r in rows:
        r['physical_split']=r['split']
        if r['domain']=='target' and r['split']=='test_new':r['split']=evaluation[r['sample_id']]
        if r['species']=='Z_cucurbitae':r['species']='zeugodacus_cucurbitae'
    return rows

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)); temp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def seed_all(seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def install(method):
    # These dependencies are a frozen environment aid, never a training-code import.
    deps=Path(os.environ.get('TEPHRITID_ASSETS', ROOT.parent / 'assets'))/'site_packages'
    sys.path.insert(0,str(deps))
    sys.path.insert(0,str(ROOT/'third_party/runtime_deps'))
    sys.path.insert(0,str(ROOT/'third_party'/('unified' if method in ['source_only','style'] else method)))
    import types
    for alias,builtin in [('float',float),('int',int)]:
        if alias not in np.__dict__:setattr(np,alias,builtin)
    import torchvision.models.resnet as tvresnet
    if not hasattr(tvresnet,'model_urls'):
        tvresnet.model_urls={'resnet101':'https://download.pytorch.org/models/resnet101-cd907fc2.pth'}
    compatibility=types.ModuleType('torchvision.models.utils')
    compatibility.load_state_dict_from_url=torch.hub.load_state_dict_from_url
    sys.modules.setdefault('torchvision.models.utils',compatibility)
    if method=='regda':
        # Avoid unrelated TLL ranking imports (numba); keep required modules native.
        package=types.ModuleType('tllib');package.__path__=[str(ROOT/'third_party/regda/tllib')]
        sys.modules.setdefault('tllib',package)
    else:
        library='unified' if method in ['source_only','style'] else method
        dataset_package=types.ModuleType('lib.datasets')
        dataset_package.__path__=[str(ROOT/'third_party'/library/'lib/datasets')]
        sys.modules.setdefault('lib.datasets',dataset_package)

def backbone_init(backbone):
    state=torch.load(str(PUBLIC),map_location='cpu')
    expected=backbone.state_dict()
    state={k:v for k,v in state.items() if k in expected}
    result=backbone.load_state_dict(state,strict=True)
    return str(result)

class PoseData(torch.utils.data.Dataset):
    """One published bounding box per item. Target train is checked bbox-only."""
    num_keypoints=13
    def __init__(self,domain,split,mt=False,transforms=None,regda=False):
        self.domain=domain; self.split=split; self.mt=mt
        self.transforms=transforms; self.regda=regda; self.samples=[]; self._base_cache=None
        self.images=[r for r in manifest_rows() if r['domain']==domain and r['split']==split]
        assert self.images, (domain,split)
        for r in self.images:
            p=DATA/r['label']
            for row,line in enumerate(p.read_text().splitlines()):
                if not line.strip(): continue
                v=np.asarray([float(x) for x in line.split()],dtype=np.float32)
                assert len(v) in [5,44],str(p)
                if domain=='target' and split=='train':
                    assert len(v)==5, 'Target train must have no keypoint annotations'
                else: assert len(v)==44,str(p)
                self.samples.append((r,row,v))

    def __len__(self): return len(self.samples)

    def warm_cache(self,workers=8):
        """Cache only deterministic train crops; random augmentation stays in main process."""
        assert self.split=='train','Preload only training data'
        assert workers>=1
        started=time.monotonic()
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='pose_image_reader') as pool:
            self._base_cache=list(pool.map(self._uncached_base,range(len(self))))
        return {'workers':workers,'worker_kind':'image_reading_threads','instances':len(self),
                'domain':self.domain,'split':self.split,'seconds':time.monotonic()-started,
                'crop_rgb_bytes':len(self)*256*256*3,'random_augmentation_cached':False}

    def base(self,index):
        if self._base_cache is not None:
            # Each retrieval owns its arrays/metadata just as a fresh decode did.
            return copy.deepcopy(self._base_cache[index])
        return self._uncached_base(index)

    def _uncached_base(self,index):
        r,row,v=self.samples[index]
        im=Image.open(DATA/r['image']).convert('RGB'); w,h=im.size
        cx,cy,bw,bh=v[1:5]*np.array([w,h,w,h])
        side=max(float(bw),float(bh)); extent=side*1.25
        left=float(cx-extent/2); top=float(cy-extent/2); a=extent/256
        # Published pixels stay untouched; this is the model-input affine crop only.
        crop=im.transform((256,256),Image.AFFINE,(a,0,left,0,a,top),resample=Image.BILINEAR)
        kp=np.zeros((13,3),dtype=np.float32)
        if len(v)==44:
            kp=v[5:].reshape(13,3).copy();kp[:,:2]*=[w,h]
        points=(kp[:,:2]-[left,top])/a
        meta={'index':index,'sample_id':r['sample_id'],'instance_id':r['sample_id']+':'+str(row),
              'image_path':r['image'],'video':r['video'],'species':r['species'],
              'keypoint2d':torch.tensor(points,dtype=torch.float32),
              'inverse':torch.tensor([a,left,top],dtype=torch.float32),
              'bbox_long_side':float(side),'truth':torch.tensor(kp)}
        return crop,points,kp[:,2],meta

    @staticmethod
    def heatmaps(points,visibility):
        xy=np.asarray(points)/4.; grid=np.arange(64,dtype=np.float32)
        maps=np.exp(-((grid[None,None,:]-xy[:,0,None,None])**2+
                      (grid[None,:,None]-xy[:,1,None,None])**2)/(2*2.**2))
        ok=(np.asarray(visibility)>0)&(xy[:,0]>=0)&(xy[:,0]<64)&(xy[:,1]>=0)&(xy[:,1]<64)
        maps*=ok[:,None,None]
        return torch.tensor(maps,dtype=torch.float32),torch.tensor(ok[:,None],dtype=torch.float32)

    def __getitem__(self,index):
        im,points,visibility,meta=self.base(index)
        from torchvision.transforms.functional import to_tensor
        mean=torch.tensor([0.3999,0.3909,0.3871])[:,None,None]
        if self.mt:
            intr=np.zeros((3,3),dtype=np.float32)
            views=[]; metas=[]
            for key in ['stu','tea']:
                view,data=self.transforms[key](im.copy(),keypoint2d=points.copy(),intrinsic_matrix=intr.copy())
                views.append(view-mean)
                metas.append({'aug_param_'+key:data['aug_param']})
            zeros=torch.zeros(13,64,64); weights=torch.zeros(13,1)
            meta.update(metas[0],target_ori=zeros,target_weight_ori=weights)
            return views[0],zeros,weights,meta,[views[1]],[zeros],[weights],[metas[1]]
        if self.regda and self.transforms is not None:
            view,data=self.transforms(im,keypoint2d=points.copy(),intrinsic_matrix=np.zeros((3,3),dtype=np.float32))
            points=data['keypoint2d']; meta['keypoint2d']=torch.tensor(points,dtype=torch.float32)
            x=view
        else:
            x=to_tensor(im)
            if self.regda:x=(x-torch.tensor([0.485,0.456,0.406])[:,None,None])/torch.tensor([0.229,0.224,0.225])[:,None,None]
            else:x=x-mean
        y,weight=self.heatmaps(points,visibility)
        if self.domain=='target' and self.split=='train' and self.regda:
            # RegDA uses a uniform transfer mask, never target ground-truth visibility.
            weight=torch.ones(13,1)
        return x,y,weight,meta

class Cycling:
    def __init__(self,ds,batch,seed,shuffle=True):
        self.ds=ds;self.batch=batch;self.rng=np.random.RandomState(seed)
        self.shuffle=shuffle;self.order=np.array([],dtype=np.int64);self.pos=0;self.presented=0
    def __next__(self):
        if self.pos+self.batch>len(self.order):
            self.order=self.rng.permutation(len(self.ds)) if self.shuffle else np.arange(len(self.ds))
            self.pos=0
        inds=self.order[self.pos:self.pos+self.batch];self.pos+=self.batch;self.presented+=len(inds)
        return torch.utils.data._utils.collate.default_collate([self.ds[int(i)] for i in inds])
    def state_dict(self):
        return {'rng':self.rng.get_state(),'order':self.order,'pos':self.pos,'presented':self.presented}
    def load_state_dict(self,s):
        self.rng.set_state(s['rng']);self.order=s['order'];self.pos=s['pos'];self.presented=s['presented']

def target_transforms():
    import lib.transforms.keypoint_detection as T
    def make(): return T.Compose([T.RandomAffineRotation(60,(-30,30),(0.05,0.05),(0.6,1.3)),
            T.ColorJitter(brightness=0.25,contrast=0.25,saturation=0.25),T.ToTensor()])
    return {'stu':make(),'tea':make()}

def regda_transforms():
    import tllib.vision.transforms.keypoint_detection as T
    return T.Compose([T.RandomRotation(180),T.RandomResizedCrop(256,scale=(0.6,1.3)),
        T.ColorJitter(brightness=0.25,contrast=0.25,saturation=0.25),T.GaussianBlur(),T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])
    if s['cuda'] is not None:torch.cuda.set_rng_state_all(s['cuda'])
