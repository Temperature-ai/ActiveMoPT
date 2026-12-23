"""Batched closed-loop evaluation with scene-local frozen image features."""

import json
import os
from pathlib import Path
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from experiments import policy_closed_loop_rollout as ref
from utils.policy_training import mask_invalid_view_logits, two_head_action_predictions
from utils.eval_prompt import apply_eval_prompt_mode

# Re-evaluate numerically ambiguous targets with the original scalar path.
STOP_MARGIN = 0.002
VIEW_MARGIN = 0.004
BOX_SCORE_MARGIN = 0.0002
IOU_MARGIN = 0.002


class SceneFeatures:
    def __init__(self, model, root, satellite, view_index, args, device):
        paths = sorted(view_index["id_to_path"].items())
        self.views = {}
        self.pixels = {}
        # PIL decoding and resizing are independent between images.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(paths), 16):
                block = paths[start:start+16]
                arrays = list(pool.map(lambda item: ref.load_letterboxed_image(
                    root,item[1],[args.q_imgsz,args.q_imgsz]),block))
                self.pixels.update({path:array for (_,path),array in zip(block,arrays)})
                pixels=torch.from_numpy(np.stack(arrays)).to(device)
                src,mask,pos=model._encode_policy_image_batch(pixels)
                projected=model.input_proj(src)
                for i,(view,_) in enumerate(block):
                    self.views[int(view)]=(projected[i].clone(),mask[i].clone(),pos[i].clone())
        self.pixels[satellite]=ref.load_letterboxed_image(root,satellite,[args.re_imgsz,args.re_imgsz])
        pixels=torch.from_numpy(self.pixels[satellite])[None].to(device)
        src,mask,pos=model._encode_policy_image_batch(pixels)
        self.satellite=(model.input_proj(src),mask,pos)

    def scalar_episode(self, model, root, satellite, spec, view_index, args, device):
        # The legacy scalar model computation remains unchanged, but the exact
        # preprocessed images are already available from this scene.
        def cached_loader(data_root, path, shape):
            pixels=self.pixels.get(path)
            if pixels is not None and tuple(pixels.shape[-2:])==tuple(shape):
                return pixels
            return ref.load_letterboxed_image(data_root,path,shape)
        return ref.run_episode(model,root,satellite,spec["line"],spec["annotation_index"],
            spec["source_row_index"],spec["target_id"],view_index,args,device,image_loader=cached_loader)

    def current(self, histories):
        return tuple(map(torch.stack, zip(*(self.views[h[-1]] for h in histories))))


def record_episode(spec, satellite, history, steps, terminal):
    last = steps[-1]
    return dict(target_id=spec["target_id"], source_row_index=spec["source_row_index"],
                scene_id=satellite, drone=spec["line"]["drone_image_path"],
                annotation_index=spec["annotation_index"], final_iou=last["iou"],
                final_box=last["pred_box"], gt_box=last["gt_box"],
                views_used=len(history), extra_views=len(history)-1,
                termination=terminal, steps=steps)


def adapter_action(model, query, decoder, visited, depth, last_views, previous_box):
    """The original full localization-context adapter with cached box history."""
    probabilities = model.class_embed(decoder).softmax(-1)[..., :-1].max(-1).values
    confidence, index = probabilities.max(1)
    boxes = model.bbox_embed(decoder).sigmoid()
    box = boxes.gather(1, index[:, None, None].expand(-1, 1, boxes.shape[-1])).squeeze(1)
    prior = box if previous_box is None else previous_box
    step_index = torch.full((len(query), 1), depth, device=query.device, dtype=decoder.dtype) / float(model.policy_num_views)
    count = visited.sum(1, keepdim=True, dtype=decoder.dtype) / float(model.policy_num_views)
    context = torch.cat((box, confidence[:, None], box-prior, step_index, count), dim=1)
    query_policy = model.policy_query_proj(model.policy_query_norm(query.mean(1)))
    satellite_policy = model.policy_sat_proj(model.policy_sat_norm(decoder.mean(1)))
    visited_policy = model.policy_visited_proj(visited.to(query.dtype))
    state = model.policy_fusion(query_policy, satellite_policy, visited_policy)
    state = state + model.policy_context_proj(model.policy_context_norm(context)) + model.policy_last_view_embed(last_views)
    return model.policy_stop_head(state), model.policy_view_head(state), box, confidence, probabilities


@torch.no_grad()
def run_scene(model, root, satellite, specs, view_index, args, device, batch_size=64):
    if model.policy_state_encoder != "adapter" or model.policy_context_features != "localization" or model.policy_state_ablation != "full":
        raise ValueError("Incremental evaluator requires the final full localization adapter")
    cache = SceneFeatures(model, root, satellite, view_index, args, device)
    available = torch.tensor(view_index["available_mask"], dtype=torch.float32, device=device)[None]
    results = {}
    ambiguous_count = 0
    for offset in range(0, len(specs), batch_size):
        block = specs[offset:offset+batch_size]
        annotations = [s["line"]["annotations"][s["annotation_index"]] for s in block]
        histories = [[int(view_index["path_to_id"][s["line"]["drone_image_path"]])] for s in block]
        target = torch.tensor([a["satellite_box"] for a in annotations], device=device, dtype=torch.float32)
        points = torch.tensor([a["drone_point"] for a in annotations], device=device, dtype=torch.float32)[:,None]
        boxes = torch.tensor([a["drone_box"] for a in annotations], device=device, dtype=torch.float32)[:,None]
        texts = [a.get("drone_sentence", "") for a in annotations]
        points, boxes, texts = apply_eval_prompt_mode(args.prompt_mode, points, boxes, texts)
        if isinstance(texts, str):
            texts = [texts] * len(block)
        query = torch.nn.functional.normalize(model.prompt_encoder(model.language_encoder(texts), points, boxes), dim=-1)
        previous_box = None
        active = list(range(len(block)))
        steps = [[] for _ in block]
        fallback = set()
        while active:
            selected = [histories[i] for i in active]
            n, depth = len(active), len(selected[0])
            visited = torch.zeros(n, 54, device=device)
            visited.scatter_(1, torch.tensor(selected, device=device), 1)
            avail = available.expand(n, -1)
            ids = torch.tensor(active, device=device)
            src, mask, pos = cache.current(selected)
            update = model.transform_query if depth==1 else model.transform_new_query
            query = update(src, mask, query, pos)[0][-1]
            sat_src, sat_mask, sat_pos = (x.expand(n,*x.shape[1:]) for x in cache.satellite)
            decoder = model.transformer(sat_src,sat_mask,query,sat_pos)[0][-1]
            stop_logits, view_logits, pred, confidence, box_scores = adapter_action(
                model,query,decoder,visited,depth,torch.tensor([h[-1] for h in selected],device=device),previous_box)
            overlap = ref.box_iou_cxcywh(pred,target.index_select(0,ids))
            stop = stop_logits.reshape(-1).sigmoid()
            action, stop_prediction, _ = two_head_action_predictions(
                stop_logits,view_logits,visited,avail,54,args.stop_threshold)
            top_scores = mask_invalid_view_logits(view_logits,visited,avail).topk(2,dim=1).values
            terminal_mask = stop_prediction | (depth >= args.max_views)
            uncertain = (depth < args.max_views) & ((stop-args.stop_threshold).abs()<STOP_MARGIN)
            uncertain |= (~terminal_mask)&((top_scores[:,0]-top_scores[:,1])<VIEW_MARGIN)
            for threshold in (.25,.5,.7):
                uncertain |= (terminal_mask | (depth==1)) & ((overlap-threshold).abs()<IOU_MARGIN)
            if box_scores.shape[1]>=2:
                best=box_scores.topk(2,dim=1).values
                uncertain |= (best[:,0]-best[:,1])<BOX_SCORE_MARGIN
            overlaps, stops, actions, stopped = overlap.tolist(),stop.tolist(),action.tolist(),stop_prediction.tolist()
            uncertain = uncertain.tolist()
            predictions, confidences, truths = pred.tolist(),confidence.tolist(),target[ids].tolist()
            next_active, keep = [], []
            for k,owner in enumerate(active):
                if uncertain[k]:
                    fallback.add(owner)
                    continue
                terminal=("max_views" if depth>=args.max_views else "policy_stop" if stopped[k] else "")
                step=dict(state_view_ids=list(histories[owner]),action="STOP" if terminal else actions[k],
                    iou=overlaps[k], best_iou=max([overlaps[k]]+[x["best_iou"] for x in steps[owner]]),
                    pred_box=predictions[k],gt_box=truths[k],stop_probability=stops[k],confidence=confidences[k])
                steps[owner].append(step)
                if terminal:
                    results[block[owner]["target_id"]]=record_episode(block[owner],satellite,histories[owner],steps[owner],terminal)
                else:
                    if actions[k] not in view_index["id_to_path"]:
                        raise RuntimeError("Policy selected an unavailable view")
                    histories[owner].append(actions[k])
                    next_active.append(owner)
                    keep.append(k)
            active=next_active
            if active:
                keep=torch.tensor(keep,device=device)
                query=query.index_select(0,keep)
                previous_box=pred.index_select(0,keep)
        for owner in sorted(fallback):
            spec=block[owner]
            results[spec["target_id"]]=cache.scalar_episode(model,root,satellite,spec,view_index,args,device)
            ambiguous_count+=1
    return [results[s["target_id"]] for s in specs],ambiguous_count


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(path)


def run(args):
    if args.candidate_manifest or args.max_scenarios is not None or args.max_episodes_per_scenario is not None:
        raise ValueError("Fast evaluator supports complete scene sets without candidate-regret diagnostics")
    started = time.monotonic()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = ref.normalize_root(args.data_root)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    torch.set_num_threads(1)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(Path(root)/args.data_file, allow_pickle=True)
    for i, row in enumerate(data):
        row["_source_row_index"] = i
    groups = ref.group_by_satellite(data)
    scenes = (json.loads(Path(args.scene_ids_file).read_text())[args.scene_ids_key]
              if args.scene_ids_file else sorted(groups))
    views = ref.build_view_index(data)
    expected = {ref.make_target_id(args.data_file, row["_source_row_index"], i)
                for scene in scenes for row in groups[scene] for i in range(len(row["annotations"]))}
    episodes_path = output/"episodes.jsonl"
    prior = []
    if episodes_path.is_file():
        prior = [json.loads(line) for line in episodes_path.open()]
        done = {row["target_id"] for row in prior}
        if len(done)!=len(prior) or not done<=expected:
            raise ValueError("Existing records do not match the evaluation split")
    else:
        done = set()
    # A stopped scalar run may contain steps of its unfinished target. Preserve
    # that log and reconstruct the completed step records before appending.
    step_path=output/"steps.jsonl"
    if prior and step_path.exists():
        backup=output/f"steps_before_fast_resume_{time.time_ns()}.jsonl"
        step_path.rename(backup)
        with step_path.open("w") as stepstream:
            for row in prior:
                keys={k:row[k] for k in ("target_id","source_row_index","scene_id","drone","annotation_index")}
                for j,step in enumerate(row["steps"]):
                    stepstream.write(json.dumps(dict(keys,step_index=j,step=step))+"\n")
    model, payload = ref.load_policy_model(args, device)
    episodes = list(prior)
    fallback = 0
    batch_size = int(os.environ.get("ACTIVEMOPT_EVAL_BATCH", "64"))
    with torch.no_grad(), episodes_path.open("a") as stream, (output/"steps.jsonl").open("a") as stepstream:
        for n, scene in enumerate(scenes, 1):
            specs = []
            for row in groups[scene]:
                for j in range(len(row["annotations"])):
                    i = row["_source_row_index"]
                    key = ref.make_target_id(args.data_file,i,j)
                    if key not in done:
                        specs.append(dict(target_id=key, source_row_index=i, annotation_index=j, line=row))
            if specs:
                rows, n_fallback = run_scene(model,root,scene,specs,views[scene],args,device,batch_size)
                fallback += n_fallback
                for row in rows:
                    stream.write(json.dumps(row)+"\n")
                    for j, step in enumerate(row["steps"]):
                        keys = {k:row[k] for k in ("target_id","source_row_index","scene_id","drone","annotation_index")}
                        stepstream.write(json.dumps(dict(keys,step_index=j,step=step))+"\n")
                    done.add(row["target_id"])
                    episodes.append(row)
                stream.flush()
                stepstream.flush()
            write_json(output/"progress.json",dict(completed_scenes=scenes[:n],
                completed_episodes=len(episodes),completed_target_ids=sorted(done),
                total_scenes=len(scenes),episodes_file=str(episodes_path)))
            if n==1 or n%5==0 or n==len(scenes):
                print("Fast evaluation",n,"/",len(scenes),"scenes",len(episodes),
                      "targets",round(time.monotonic()-started,1),"s","scalar fallback",fallback,flush=True)
    if done != expected or len(episodes) != len(expected):
        raise ValueError("Incomplete closed-loop evaluation")
    summary = ref.summarize(episodes)
    summary.update(policy_checkpoint=args.policy_checkpoint,base_weights=payload["base_weights"],
        data_file=args.data_file,max_views=args.max_views,stop_threshold=args.stop_threshold,
        prompt_mode=args.prompt_mode,max_scenarios=args.max_scenarios,
        scene_ids_file=args.scene_ids_file,scene_ids_key=args.scene_ids_key if args.scene_ids_file else "",
        candidate_manifest=args.candidate_manifest,unique_target_episodes=len(episodes),
        evaluation_backend="incremental_cached_model",scalar_fallback=fallback,
        wall_seconds=time.monotonic()-started)
    write_json(output/"summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    run(ref.parse_args())
