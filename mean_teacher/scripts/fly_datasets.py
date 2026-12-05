"""Fly13 data interface for the pinned authors' unmodified animal main/train functions.

Only data geometry, visibility, keypoint identity and dataset metadata are adapted.
Source imgaug is constructed directly from the author's source-loader AST.
"""
import ast
import importlib
import inspect
import json
import os
import random
import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(os.environ['TEPHRITID_CROP_CACHE'])
DATA = Path(os.environ['TEPHRITID_DATASET'])
NAMES = ('head','antennaL','antennaR','forelegL4','forelegR4','wingL','wingR',
         'hindlegL4','hindlegR4','abdomen','midlegL4','midlegR4','thorax')
FLIP = np.array([0,2,1,4,3,6,5,8,7,9,11,10,12])
MEAN = torch.tensor([0.3999,0.3909,0.3871])
STD = torch.ones(3)
GROUPS = {'head':(0,), 'antenna':(1,2), 'foreleg':(3,4), 'wing':(5,6),
          'hindleg':(7,8), 'hindlegL4':(7,), 'hindlegR4':(8,),
          'abdomen':(9,), 'midleg':(10,11), 'thorax':(12,), 'all':tuple(range(13))}

def utilities():
    return importlib.import_module('lib.datasets.util')

def heatmaps(points, center, scale, inp_res=256, out_res=64, sigma=1, label_type='Gaussian'):
    u=utilities(); pts=torch.tensor(np.array(points),dtype=torch.float32)
    target=torch.zeros(13,out_res,out_res); weight=(pts[:,2]>0).float().reshape(13,1)
    tpts=pts.clone(); inpts=pts.clone()
    for i in range(13):
        if weight[i,0] > 0 and pts[i,1] > 0:
            tpts[i,:2]=torch.as_tensor(u.transform(pts[i,:2]+1,center,scale,[out_res,out_res]))
            inpts[i,:2]=torch.as_tensor(u.transform(pts[i,:2]+1,center,scale,[inp_res,inp_res]))
            target[i],vis=u.draw_labelmap_ori(target[i],tpts[i]-1,sigma,type=label_type)
            weight[i,0]*=vis
        else: weight[i,0]=0
    tpts[:,2]=weight[:,0]
    return target,weight,{'center':center,'scale':float(scale),'pts':pts,'tpts':tpts,'keypoint2d':inpts}

def source_augmentation():
    module=importlib.import_module('lib.datasets.synthetic_animal_sp_all')
    tree=ast.parse(textwrap.dedent(inspect.getsource(module.Synthetic_Animal_SP_All.__init__)))
    original=tree.body[0]
    statements=[]
    for node in original.body:
        if isinstance(node,ast.Assign) and any(
            (isinstance(t,ast.Name) and t.id=='sometimes') or
            (isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name) and t.value.id=='self' and t.attr=='seq')
            for t in node.targets):statements.append(node)
    assert len(statements)==2
    fn=ast.FunctionDef(name='native_source_sequence',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='self')],
        kwonlyargs=[],kw_defaults=[],defaults=[]),body=statements+[ast.Return(value=ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='seq',ctx=ast.Load()))],decorator_list=[])
    code=ast.Module(body=[fn],type_ignores=[]);ast.fix_missing_locations(code)
    ns=dict(module.__dict__);exec(compile(code,inspect.getsourcefile(module),'exec'),ns)
    holder=type('SourceSequenceHolder',(),{})()
    return ns['native_source_sequence'](holder),ast.dump(ast.Module(body=statements,type_ignores=[]),include_attributes=False)

class FlyBase(Dataset):
    num_keypoints=13
    keypoints_group=GROUPS
    def __init__(self,split,**kwargs):
        self.split=split; self.inp_res=kwargs.get('inp_res',256);self.out_res=kwargs.get('out_res',64)
        self.sigma=kwargs.get('sigma',1);self.label_type=kwargs.get('label_type','Gaussian')
        self.mean=MEAN.clone();self.std=STD.clone();self.keypoints_name=NAMES;self.flip_idx=tuple(FLIP.tolist())
        item=json.loads((ROOT/'data/index'/f'{split}.json').read_text());self.samples=item['samples']
        for sample in self.samples:
            for key in ('image_path', 'label_path'):
                sample[key] = str(DATA / sample[key])
        assert item['num_keypoints']==13 and self.inp_res==256 and self.out_res==64
    def __len__(self):return len(self.samples)
    def image(self,index):
        with Image.open(ROOT/self.samples[index]['crop_path']) as f:arr=np.asarray(f.convert('RGB')).copy()
        return arr
    def group_accuracy(self,accuracies):
        assert len(accuracies)==13,len(accuracies)
        return {k:float(sum(accuracies[i] for i in ids)/len(ids)) for k,ids in GROUPS.items()}
    def visualize(self,image,keypoints,filename):
        import cv2
        arr=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR).copy()
        if keypoints is not None:
            for p in keypoints:
                if p[0]>0 and p[1]>0:cv2.circle(arr,(int(p[0]),int(p[1])),2,(0,255,0),1)
        cv2.imwrite(filename,arr)
    def __getitem__(self,index):
        u=utilities();s=self.samples[index];arr=self.image(index)
        image=u.color_normalize(u.im_to_torch(arr),self.mean,self.std)
        target,weight,meta=heatmaps(s['keypoints_raw'],torch.tensor(s['center']),s['scale'],
            self.inp_res,self.out_res,self.sigma,self.label_type)
        meta.update(index=index,image_path=s['image_path'],label_path=s['label_path'],row_idx=s['row_idx'])
        return image,target,weight,meta

class FlySource(FlyBase):
    def __init__(self,is_train=True,**kwargs):
        super().__init__('source_train' if is_train else 'source_val',**kwargs)
        self.is_train=is_train
        if is_train:self.seq,self.native_augmentation_AST=source_augmentation()
    def __getitem__(self,index):
        if not self.is_train:return super().__getitem__(index)
        u=utilities();s=self.samples[index];img=self.image(index)
        pts=np.array(s['keypoints_roi'],dtype=np.float32);valid=pts[:,2]>0
        # Same imgaug graph/call as Synthetic_Animal_SP_All; the fly instance is the image unit.
        images,points=self.seq(images=np.expand_dims(img,0),keypoints=np.expand_dims(pts[:,:2].copy(),0))
        img=images.squeeze(0);pts[:,:2]=points.squeeze(0)
        if random.random() <= .5:
            img=np.ascontiguousarray(img[:,::-1]);pts=pts[FLIP].copy();valid=valid[FLIP]
            pts[:,0]=img.shape[1]-pts[:,0]
        valid &= (pts[:,0]>=0)&(pts[:,1]>=0)&(pts[:,0]<=img.shape[1])&(pts[:,1]<=img.shape[0])
        pts[~valid]=0;pts[:,2]=valid.astype(np.float32)
        target,weight,meta=heatmaps(pts,torch.tensor([128.,128.]),1.28,
            self.inp_res,self.out_res,self.sigma,self.label_type)
        meta.update(index=index,image_path=s['image_path'],label_path=s['label_path'],row_idx=s['row_idx'])
        return u.color_normalize(u.im_to_torch(img),self.mean,self.std),target,weight,meta

class FlyTarget(FlyBase):
    def __init__(self,is_train=False,**kwargs):
        assert not is_train,'Target labels must not enter a training iterator'
        super().__init__('target_val',**kwargs)

class FlyTargetMT(FlyBase):
    def __init__(self,is_train=True,transforms_stu=None,transforms_tea=None,k=1,**kwargs):
        assert is_train and k==1
        super().__init__('target_train',**kwargs)
        self.transforms_stu=transforms_stu;self.transforms_tea=transforms_tea;self.k=k
        assert all(s['keypoints_raw'] is None and s['keypoints_roi'] is None for s in self.samples)
    def view(self,arr,transform,index,role):
        image,data=transform(Image.fromarray(arr),keypoint2d=np.zeros((13,2),dtype=np.float32),intrinsic_matrix=np.zeros((3,3)))
        image=utilities().color_normalize(image,self.mean,self.std)
        target=torch.zeros(13,64,64);weight=torch.zeros(13,1);pts=torch.zeros(13,3)
        meta={'index':index,'center':torch.tensor([128.,128.]),'scale':1.28,
              'pts':pts,'tpts':pts.clone(),'keypoint2d':pts.clone(),'aug_param_'+role:data['aug_param']}
        if role=='stu':meta.update(target_ori=target.clone(),target_weight_ori=weight.clone())
        return image,target,weight,meta
    def __getitem__(self,index):
        arr=self.image(index);a=self.view(arr,self.transforms_stu,index,'stu')
        b=[self.view(arr,self.transforms_tea,index,'tea') for _ in range(self.k)]
        return (*a,[x[0] for x in b],[x[1] for x in b],[x[2] for x in b],[x[3] for x in b])

def register(ns):
    # Preserve animal main AST, including its two species-only evaluation calls.
    # On one-species Fly13 these are duplicate target-val views, not distinct datasets.
    for name,cls in [('synthetic_animal_sp_all',FlySource),('real_animal_all',FlyTarget),('real_animal_all_mt',FlyTargetMT)]:
        def factory(_cls=cls,**kwargs):return _cls(**kwargs)
        factory.njoints=13;ns['datasets'].__dict__[name]=factory

