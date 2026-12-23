"""Scene-batched inference with cached image encodings and query prefixes."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import time

import torch
from torch.nn import functional as F

from .data import read_image
from .episodes import episode_iou, predict, quality


STOP_MARGIN = 0.002
VIEW_MARGIN = 0.004
BOX_SCORE_MARGIN = 0.0002
IOU_MARGIN = 0.002


class _SceneCache:
    def __init__(self, model, data, scene, dense):
        self.model=model
        self.data=data
        self.paths=data.scenes[scene]
        self.features={}
        self.pixels={}
        self.satellite_pixels=read_image(data.root/scene)
        self.satellite=model.encode(self.satellite_pixels[None].to(data.device))
        if dense:
            self.ensure(self.paths)

    def ensure(self, views):
        missing=sorted(set(views).difference(self.features))
        if not missing:
            return
        with ThreadPoolExecutor(max_workers=4) as pool:
            for offset in range(0,len(missing),16):
                ids=missing[offset:offset+16]
                pixels=list(pool.map(lambda view:read_image(self.paths[view]),ids))
                self.pixels.update(zip(ids,pixels))
                encoded=self.model.encode(torch.stack(pixels).to(self.data.device))
                for i,view in enumerate(ids):
                    self.features[view]=tuple(x[i].clone() for x in encoded)

    def episode(self, index):
        from .data import Views
        from .episodes import Episode
        key,scene,first,ann=self.data.samples[index]
        device=self.data.device
        images=Views(self.paths,device)
        images.cache.update(self.pixels)
        points=torch.tensor(ann["drone_point"] if "P" in self.data.prompt else [-1]*2,device=device,dtype=torch.float32)
        boxes=torch.tensor(ann["drone_box"] if "B" in self.data.prompt else [-1]*4,device=device,dtype=torch.float32)
        text=ann.get("drone_sentence","") if "L" in self.data.prompt else ""
        return key,Episode(images,first,self.satellite_pixels.to(device),text,points,boxes),torch.tensor(ann["satellite_box"],device=device,dtype=torch.float32)


@torch.no_grad()
def _scene_episodes(model, data, scene, indices, batch_size):
    cache = _SceneCache(model,data,scene,dense=len(indices)>=16)
    features,satellite=cache.features,cache.satellite
    available = torch.zeros(1,54,dtype=torch.bool,device=data.device)
    available[:,list(cache.paths)] = True
    results = {}
    fallback = 0
    for offset in range(0,len(indices),batch_size):
        block=indices[offset:offset+batch_size]
        rows=[data.samples[i] for i in block]
        annotations=[r[3] for r in rows]
        points=torch.tensor([a["drone_point"] if "P" in data.prompt else [-1]*2 for a in annotations],
                            device=data.device,dtype=torch.float32)[:,None]
        boxes=torch.tensor([a["drone_box"] if "B" in data.prompt else [-1]*4 for a in annotations],
                            device=data.device,dtype=torch.float32)[:,None]
        texts=[a.get("drone_sentence","") if "L" in data.prompt else "" for a in annotations]
        target=torch.tensor([a["satellite_box"] for a in annotations],device=data.device,dtype=torch.float32)
        query=F.normalize(model.prompt_encoder(model.language_encoder(texts),points,boxes),dim=-1)
        histories=[[r[2]] for r in rows]
        active=list(range(len(block)))
        previous=None
        retry=set()
        while active:
            history=torch.tensor([histories[i] for i in active],device=data.device,dtype=torch.long)
            n,depth=history.shape
            cache.ensure(histories[i][-1] for i in active)
            src,mask,pos=map(torch.stack,zip(*(features[histories[i][-1]] for i in active)))
            update=model.transform_query if depth==1 else model.transform_new_query
            query=update(src,mask,query,pos)
            reference=tuple(x.expand(n,*x.shape[1:]) for x in satellite)
            result=model.decode(reference,query)
            result["previous_box"]=result["box"] if previous is None else previous
            stop,scores=model.policy(result,history,available.expand(n,-1))
            stop=stop.sigmoid()
            no_remaining=~(available.expand(n,-1)&~F.one_hot(history,54).sum(1).bool()).any(1)
            terminal=(stop>=.5)|no_remaining|(depth>=7)
            top=scores.topk(2,dim=1).values
            uncertain=(~no_remaining)&(depth<7)&((stop-.5).abs()<STOP_MARGIN)
            uncertain|=(~terminal)&((top[:,0]-top[:,1])<VIEW_MARGIN)
            object_scores=result["logits"].softmax(-1)[...,0]
            if object_scores.shape[1]>1:
                top_box=object_scores.topk(2,dim=1).values
                uncertain|=(top_box[:,0]-top_box[:,1])<BOX_SCORE_MARGIN
            ids=torch.tensor(active,device=data.device)
            overlap=episode_iou(result["box"],target.index_select(0,ids))
            for threshold in (.25,.5,.7):
                uncertain|=terminal&((overlap-threshold).abs()<IOU_MARGIN)
            flags=uncertain.tolist()
            stops=terminal.tolist()
            actions=scores.argmax(1).tolist()
            predicted=result["box"].tolist()
            ious=overlap.tolist()
            keep,nxt=[],[]
            for k,owner in enumerate(active):
                if flags[k]:
                    retry.add(owner)
                elif stops[k]:
                    results[block[owner]]=dict(id=rows[owner][0],scene=scene,history=histories[owner],
                                               box=predicted[k],iou=ious[k])
                else:
                    histories[owner].append(actions[k])
                    keep.append(k)
                    nxt.append(owner)
            active=nxt
            if active:
                keep=torch.tensor(keep,device=data.device)
                query=query.index_select(0,keep)
                previous=result["box"].index_select(0,keep)
        for owner in sorted(retry):
            key,episode,truth=cache.episode(block[owner])
            h,box=predict(model,episode)
            iou,_=quality({"box":box[None]},truth)
            results[block[owner]]=dict(id=key,scene=scene,history=h,box=box.tolist(),iou=iou)
            fallback+=1
    return [results[i] for i in indices],fallback


@torch.no_grad()
def evaluate_cached(model,data,indices,output=None):
    """Compute the same closed-loop metrics as evaluate, batching within scenes."""
    model.eval()
    groups=defaultdict(list)
    for i in indices:
        groups[data.samples[i][1]].append(i)
    if not groups:
        raise ValueError("Empty evaluation split")
    total=hits25=hits50=views=n=fallback=0
    started=time.monotonic()
    stream=Path(output).open("w",encoding="utf8") if output else None
    try:
        for scene_index,(scene,ids) in enumerate(groups.items(),1):
            records,count=_scene_episodes(model,data,scene,ids,int(os.environ.get("ACTIVEMOPT_EVAL_BATCH","64")))
            fallback+=count
            for row in records:
                total+=row["iou"]
                hits25+=row["iou"]>=.25
                hits50+=row["iou"]>=.5
                views+=len(row["history"])
                n+=1
                if stream:
                    stream.write(json.dumps(row)+"\n")
            if stream:
                stream.flush()
            if scene_index==1 or scene_index%25==0 or scene_index==len(groups):
                print("Cached evaluation",scene_index,"/",len(groups),"scenes",n,"targets",
                      round(time.monotonic()-started,1),"s","scalar fallback",fallback,flush=True)
    finally:
        if stream:
            stream.close()
    return {"episodes":n,"mIoU":total/n,"Acc@0.25":hits25/n,"Acc@0.50":hits50/n,
            "Avg. Views":views/n}
