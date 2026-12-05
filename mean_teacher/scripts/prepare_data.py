"""Deterministic, once-only per-instance bbox crops; no training or stochastic augmentation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
import torch
ROOT=Path(os.environ['TEPHRITID_CROP_CACHE']).resolve()
DATA=Path(os.environ['TEPHRITID_DATASET']).resolve()
SPLITS={'source_train':('source_pose/train',3318),'source_val':('source_pose/val',148),
 'source_test':('source_pose/test',190),'target_train':('target_pose/train',2709),
 'target_val':('target_eval_video_split_v1/val',143),'target_test':('target_eval_video_split_v1/test',133)}
_U=None
def init():
    global _U
    torch.set_num_threads(1)
    if _U is not None:return
    import native_setup
    ns,guard,t,np=native_setup.setup('unified',ROOT/'prepare_context')
    import lib.datasets.util as u
    _U=u
def build(job):
    split,index,image_path,label_path,row,values=job
    with Image.open(image_path) as f:img=np.asarray(f.convert('RGB')).copy()
    h,w=img.shape[:2];cx,cy,bw,bh=np.array(values[1:5],dtype=np.float32)
    box=np.array([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],np.float32)
    box[[0,2]]=np.clip(box[[0,2]],0,w-1);box[[1,3]]=np.clip(box[[1,3]],0,h-1)
    assert box[2]>box[0] and box[3]>box[1]
    center=torch.tensor([(box[0]+box[2])/2,(box[1]+box[3])/2],dtype=torch.float32)
    scale=max(max(float(box[2]-box[0]),1.),max(float(box[3]-box[1]),1.))/200.*1.25
    crop=_U.crop_ori(_U.im_to_torch(img),center,scale,[256,256],rot=0)
    arr=np.rint(crop.numpy().transpose(1,2,0)*255).clip(0,255).astype(np.uint8)
    rel='data/crops/'+split+'/'+str(index).zfill(6)+'.png';p=ROOT/rel
    p.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(arr).save(str(p))
    raw=roi=None
    if split!='target_train':
        assert len(values)==44
        points=np.array(values[5:],np.float32).reshape(13,3);points[:,0]*=w;points[:,1]*=h
        points[:,2]=(points[:,2]>0).astype(np.float32);raw=points.tolist()
        matrix=_U.get_transform(center,scale,[256,256])
        xy=np.c_[points[:,:2],np.ones(13)].dot(matrix.T)[:,:2]
        coords=np.c_[xy,points[:,2]];coords[points[:,2]==0]=0;roi=coords.tolist()
    else:assert len(values)==5,'Only bbox-only target training labels are allowed'
    return dict(index=index,image_path=Path(image_path).relative_to(DATA).as_posix(),label_path=Path(label_path).relative_to(DATA).as_posix(),row_idx=row,
        crop_path=rel,crop_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),width=w,height=h,
        bbox_xyxy=box.tolist(),center=center.tolist(),scale=scale,keypoints_raw=raw,keypoints_roi=roi)
def main():
    assert not (ROOT/'data/completion.json').exists(),'Data already prepared; do not silently rebuild'
    init()
    jobs=[];label_hashes={};counts={};images_by_split={}
    for split,(rel,expected) in SPLITS.items():
        folder=DATA/rel;imap={p.stem:p for p in (folder/'images').iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp')}
        per=[]
        for label in sorted((folder/'labels').glob('*.txt')):
            text=label.read_text();label_hashes[str(label)]=hashlib.sha256(text.encode()).hexdigest()
            for row,line in enumerate(text.splitlines()):
                if not line.strip():continue
                vals=list(map(float,line.split()));assert len(vals)==(5 if split=='target_train' else 44)
                per.append((split,len(per),str(imap[label.stem]),str(label),row,vals))
        assert len(per)==expected,(split,len(per),expected);counts[split]=len(per)
        images_by_split[split]=set(x[2] for x in per);jobs.extend(per)
    for a in images_by_split:
        for b in images_by_split:
            if a!=b:assert images_by_split[a].isdisjoint(images_by_split[b]),(a,b)
    samples={k:[] for k in SPLITS};(ROOT/'data/index').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
        for job,item in zip(jobs,pool.map(build,jobs,chunksize=8)):
            samples[job[0]].append(item)
            if (item['index']+1)%250==0:print(job[0],item['index']+1,flush=True)
    hashes={}
    for split,rows in samples.items():
        p=ROOT/'data/index'/f'{split}.json';p.write_text(json.dumps(dict(split=split,num_keypoints=13,crop_scale=1.25,samples=rows))+'\n')
        hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    out=dict(status='PASS',dataset=str(DATA),counts=counts,cache='lossless uint8 per-instance bbox crop, 1.25 square padding',
        index_sha256=hashes,label_sha256=label_hashes,target_train_pose_labels_used=False,CUDA_initialized=False,workers=8,
        no_training=True,geometry='pinned author crop_ori; continuous input-space xy for source augmentation; original-space evaluation GT retained')
    (ROOT/'data/completion.json').write_text(json.dumps(out,indent=2)+'\n')
    print('DATA_PASS',counts,flush=True)
if __name__=='__main__':main()
