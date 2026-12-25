"""Generate one model/horizon shard for the paper evaluation."""
from contextlib import nullcontext
import hashlib
import json
import os

import numpy as np
import torch
import yaml

from data.agibot import materialize_genie_window
from data.agibot_dreamdojo import AgiBotConditions
from data.conditions import DroidConditions
from models.registry import build_backend
from runner import paper_genie
from runner.native import ROOT, VENDOR
from runner.paper_metrics import fdce_ma, tracking_frames
from runner.precision import isolated_reward_precision
from runner.rewards.joint import InvalidFDCE, JointReward
from runner.rewards.visual import VisualReward
from runner.rng import isolated_rng
from runner.weights import load_weights


@torch.no_grad()
def ctrl_row(backend, condition, seed, lpips, chunks):
    from models.ctrl_world.eval_rollout import replay_metrics
    actual_seed = (int(condition["condition_id"]) * 1_000_003 + seed) % (2**63 - 1)
    metrics = replay_metrics(backend, condition["sample"], actual_seed, chunks, lpips.model)
    return metrics["ssim"] + metrics["psnr"] / 32 - metrics["lpips"], metrics


@torch.inference_mode()
def run(args, ids, seeds):
    kind = args.backend
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    gpu = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(gpu)
    cfg = yaml.safe_load(os.path.expandvars((ROOT/f"configs/rl/{kind}.yaml").read_text()))
    torch.manual_seed(cfg["training"]["seed"])
    if kind == "dreamdojo":
        torch.distributed.init_process_group("nccl")
    backend = build_backend(cfg, args.output)
    if args.checkpoint:
        load_weights(backend, kind, args.checkpoint)
    backend.model.eval()
    chunks = 4 if args.horizon == "long" else 1
    n = (4 + chunks*25) if kind == "genie" else 1 + chunks*12
    conf = dict(cfg["reward"])
    if kind != "ctrlworld":
        conf.update(precision="bf16", future_start=4 if kind=="genie" else 1, future_end=n-1,
                    mean_weight=1., worst_weight=0.)
    visual = VisualReward(conf)
    joint = JointReward(visual,conf) if kind != "ctrlworld" else None
    if kind == "dreamdojo":
        reader = AgiBotConditions(args.data, args.data, VENDOR/"DreamDojo")
    if kind == "ctrlworld":
        if hasattr(backend.model.unet,"merge_and_unload"):
            backend.model.unet = backend.model.unet.merge_and_unload()
            backend.model.pipeline.unet = backend.model.unet
        backend.model.to(dtype=torch.float16)
        from data.conditions import read_index
        cases = read_index(ROOT/"splits/ctrlworld.jsonl",kind)
        reader = DroidConditions(dict(root=args.data,cases=cases),backend,"eval",14)
        norm = json.loads((ROOT/"splits/protocol.json").read_text())[kind]["action_normalizer"]
        if args.role in ("base","persistworld"):
            norm = json.loads((ROOT/"splits/droid_official_action_stat.json").read_text())
        reader.reader.bounds = np.asarray(norm["state_01"]), np.asarray(norm["state_99"])
    net = backend.model.unet if kind=="ctrlworld" else backend.model
    with (nullcontext() if args.checkpoint or kind=="ctrlworld" else net.disable_adapter()), (args.output/f"rank_{rank:03}.jsonl").open("w") as out:
        for i in range(rank,len(ids),world):
            cid = ids[i]
            if kind == "ctrlworld":
                condition = reader[i]
                if str(condition["condition_id"]) != cid:
                    raise ValueError("DROID case/seed key differs from the published index")
                gt_hash = hashlib.sha256(condition["sample"]["latent"].contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
            else:
                if kind == "genie":
                    prep = args.prep or args.output.parent.parent/"prepared"
                    if not (prep/"prep"/cid/"source.json").is_file():
                        prep = args.output.parent.parent/"prepared"
                        materialize_genie_window(args.data, prep, cid)
                    size = backend.runtime.args.data["train"]["sample_size"]
                    case = paper_genie.load_case(cid,args.data,prep,size,chunks)
                    observation, conditioning = paper_genie.prepare(backend.runtime,case)
                    gt, fps = case["gt"], 30
                else:
                    case = reader.load(cid,chunks=chunks)
                    gt, fps = {"head":case["gt"]}, case["fps"]
                gt_head = tracking_frames(gt["head"],fps,kind)
                shape = (n,384,512,3) if kind=="genie" else (n,480,640,3)
                if gt_head.shape != shape:
                    raise ValueError(f"Unexpected native head window for {cid}: {gt_head.shape}")
                gt_hash = hashlib.sha256(gt_head).hexdigest()
                frozen = (args.references/f"{kind}_{args.horizon}"/f"{cid}.npz") if args.references else None
                if frozen and frozen.is_file():
                    with np.load(frozen,allow_pickle=False) as z:
                        if str(z["gt_sha256"]) != hashlib.sha256(np.ascontiguousarray(gt_head[...,::-1])).hexdigest():
                            raise ValueError(f"Archived reference and decoded GT differ for {cid}")
                        ref = dict(frame=int(z["anchor_frame"]),anchors=z["anchors"],video_shape=shape,
                                   compact=dict(reference_tracks=z["reference_tracks"],
                                                reference_visibility=z["reference_visibility"],spatial_shape=shape[1:3]))
                else:
                    with isolated_rng(0,devices=[gpu]):
                        try:
                            ref = joint.prepare_reference({"gt":{"head":gt_head}},shape)
                        except InvalidFDCE:
                            ref = None
            for seed in seeds:
                extra = dict(gt_sha256=gt_hash)
                if kind == "ctrlworld":
                    reward, metrics = ctrl_row(backend,condition,seed,visual.metric,14)
                else:
                    if kind == "genie":
                        video = paper_genie.generate(backend.runtime,observation,conditioning,seed,chunks)
                        rgb = ((video+1)*127.5).clamp(0,255).byte().permute(0,2,3,4,1).numpy()
                        pred = dict(zip(paper_genie.CAMERAS,rgb))
                    else:
                        pred = backend.infer({"native":case},seed)
                    if pred["head"].shape != shape:
                        raise ValueError(f"Truncated prediction for {cid}")
                    with isolated_reward_precision():
                        v = visual.metrics({"gt":gt},pred)
                    metrics = {}
                    for k,values in (("psnr",v.per_view_psnr_db),("ssim",v.per_view_ssim),("lpips",v.per_view_distance)):
                        metrics[k] = float(np.mean(list(values.values())))
                        metrics.update({f"{view}/{k}":float(val) for view,val in values.items()})
                    reward = metrics["ssim"] + metrics["psnr"]/32 - metrics["lpips"]
                    error, pairs = 100., 0
                    if ref is not None:
                        head = tracking_frames(pred["head"],fps,kind)
                        with isolated_rng(0,devices=[gpu]):
                            payload = joint.prediction_payload({"head":head},ref)
                        error,pairs = fdce_ma(ref["compact"],payload)
                    metrics["fdce"] = error
                    extra = dict(gt_sha256=gt_hash, gt_pairs=pairs)
                print(json.dumps(dict(condition_id=cid,seed=seed,reward=reward,metrics=metrics,**extra),
                                 allow_nan=False),file=out,flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
