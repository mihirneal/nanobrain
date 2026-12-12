import argparse
import datetime
import functools
import gc
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import wandb
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.nn.attention import activate_flash_attention_impl, current_flash_attention_impl
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

import nanobrain.misc as misc
from nanobrain.data import (
    CrossModSessionPairSampler,
    Fomo300kDataset,
    InfiniteSampler,
    classify_mod_tags,
    load_image_metadata,
    make_batch_transform,
    modality_cap_weights,
    pathology_flags,
    plan_batch,
    session_ids,
)
from nanobrain.model import ViTMAE3D
from nanobrain.optim import CombinedOptimizer, Muon, is_muon_param

logger = logging.getLogger()

ROOT = Path(__file__).parents[2]
# brainmarks-smri data folder, shared with the eval
DATA_ROOT = Path(os.environ["BRAINMARKS_SMRI_DATA"])
DEFAULT_CONFIG = Path(__file__).parent / "config/default_pretrain.yaml"


def main(args: DictConfig):
    # setup
    process_start_time = time.monotonic()
    if args.distributed:
        # ddp under torchrun, one process per gpu. batch_size is per gpu
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(backend="nccl")
    rank, world_size = misc.get_rank(), misc.get_world_size()
    device = torch.device(args.device)
    # the ranks draw different views; rank 0's model init is broadcast by ddp
    misc.random_seed(args.seed + rank)

    if args.name and not args.output_dir.endswith(args.name):
        args.output_dir = f"{args.output_dir}/{args.name}"
    output_dir = Path(args.output_dir)

    if misc.is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        out_cfg_path = output_dir / "config.yaml"
        if out_cfg_path.exists():
            prev_cfg = OmegaConf.load(out_cfg_path)
            assert args == prev_cfg, "current config doesn't match previous config"
        else:
            OmegaConf.save(args, out_cfg_path)
    args.wandb = args.wandb and misc.is_main_process()

    misc.setup_logging(logger, output_dir / "log.txt")

    logger.info("pretraining nanobrain")
    logger.info(f"start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"cwd: {Path.cwd()}")
    logger.info(f"git: {misc.git_info()}")
    if device.type == "cuda":
        logger.info(f"gpu: {torch.cuda.get_device_name(device)}")
    logger.info(f"torch: {torch.__version__} (cuda {torch.version.cuda})")
    logger.info(f"config:\n{OmegaConf.to_yaml(args)}")

    summary_path = output_dir / "summary.json"
    if summary_path.exists() and json.loads(summary_path.read_text())["done"]:
        logger.info(f"training already done, see {summary_path}")
        return

    if args.wandb:
        wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=args.name,
            notes=args.notes,
            config=OmegaConf.to_container(args),
        )

    if misc.is_main_process():
        misc.snapshot_source(ROOT / "src", output_dir / "source.tar.gz")

    if args.flash_attention_impl:
        # e.g. FA3 (flash-attn-3), with sdpa's cudnn / mem efficient backends off so flash runs
        activate_flash_attention_impl(args.flash_attention_impl)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        logger.info(f"flash attention impl: {current_flash_attention_impl()}")

    # model
    model = ViTMAE3D.from_config(args)
    wd_init_refs = None
    if args.get("natinit") and args.natinit.get("enabled"):
        misc.load_pretrained(
            model,
            args.natinit.path,
            embed=bool(args.natinit.get("embed", True)),
            pos_scale=float(args.natinit.get("pos_scale", 1.0)),
        )
        if args.natinit.get("wd_to_init"):
            wd_init_refs = {
                n: p.detach().clone().to(device)
                for n, p in model.named_parameters()
                if n.startswith("blocks.") and p.ndim >= 2
            }
    model.to(device)
    logger.info(f"model:\n{model}")
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"num params: {num_params / 1e6:.1f}M")

    model.decoder_prune_last = bool(args.get("decoder_prune_last", False))
    batch_flops = misc.count_batch_flops(args, model, device)
    logger.info(f"flops per batch per gpu (fwd + bwd): {batch_flops / 1e12:.2f} TFLOP")

    if args.get("fp8"):
        for blk in model.blocks:
            blk.attn.fp8 = True
            blk.mlp.fp8 = True
        logger.info(f"fp8 enabled on {len(model.blocks)} encoder blocks (rowwise e4m3 fprop, bf16 bwd)")

    model_without_ddp = model
    if args.distributed:
        model = DDP(model, broadcast_buffers=False)

    if args.compile:
        if args.get("native", False):
            # compile static-shape encoder & decoder with CUDA graphs; NativeEmbed/NativeHead run per-spacing outside
            ckw = {"mode": "reduce-overhead"}
            if args.get("late_stage"):
                ckw["dynamic"] = False
            if model_without_ddp.fuse_layers:
                model_without_ddp.encode_tokens_fuse = torch.compile(model_without_ddp.encode_tokens_fuse, **ckw)
            else:
                model_without_ddp.encode_tokens = torch.compile(model_without_ddp.encode_tokens, **ckw)
            model_without_ddp.decode_features = torch.compile(model_without_ddp.decode_features, **ckw)
            logger.info(
                f"compiled {'encode_tokens_fuse' if model_without_ddp.fuse_layers else 'encode_tokens'} + decode_features ({ckw})"
            )
        else:
            # in place compile keeps the state dict keys
            model.compile()

    # optimizer
    # batch size counts sequences, following mae_st which scales by repeated samples
    total_batch_size = args.batch_size * world_size * args.num_samples * args.accum_iter
    logger.info(
        f"total batch size: {total_batch_size} = "
        f"{args.batch_size} images x {args.num_samples} samples x {args.accum_iter} accum "
        f"x {world_size} gpus"
    )

    if not args.get("lr"):
        args.lr = args.base_lr * total_batch_size / 256
        logger.info(f"lr: {args.lr:.2e} = {args.base_lr:.2e} x {total_batch_size} / 256")
    else:
        logger.info(f"lr: {args.lr:.2e}")

    optimizer = make_optimizer(args, model_without_ddp)

    dataset = Fomo300kDataset(DATA_ROOT / "fomo300k", args.train_filelist)
    logger.info(f"train dataset: {len(dataset)} images")

    sample_weights = None
    use_xmod_pairs = bool(args.get("xmod_session_pairs", False))
    use_xmod_heads = any(
        float(args.model_kwargs.get(k, 0.0) or 0.0) > 0.0
        for k in ("xmod_reg_weight", "xmod_diff_weight", "xmod_diff_dice_weight")
    )
    if args.get("modality_weights") or args.get("mask_patho_lesion") or use_xmod_pairs or use_xmod_heads:
        meta = load_image_metadata(DATA_ROOT / "fomo300k", dataset.paths)
        patho_flags = None
        raw_pu = args.get("patho_upsample", 1.0)
        patho_upsample = (
            OmegaConf.to_container(raw_pu, resolve=True)
            if isinstance(raw_pu, DictConfig)
            else raw_pu
        )
        has_pu = (
            any(float(v) != 1.0 for v in patho_upsample.values())
            if isinstance(patho_upsample, dict)
            else float(patho_upsample or 1.0) != 1.0
        )
        if args.get("mask_patho_lesion") or has_pu:
            pcols = OmegaConf.to_container(args.get("patho_collections"), resolve=True) if args.get("patho_collections") else None
            patho_flags = pathology_flags(meta, pcols)
            if args.get("mask_patho_lesion"):
                dataset.patho_flags = patho_flags
            logger.info(f"patho_flags: {int(patho_flags.sum())} / {len(dataset)} pathology scans (mask_lesion={bool(args.get('mask_patho_lesion'))}, upsample={patho_upsample})")
        if args.get("modality_weights"):
            mw = OmegaConf.to_container(args.modality_weights, resolve=True)
            sample_weights, _ = modality_cap_weights(
                meta,
                mw,
                cap=float(args.get("subject_cap", 4.0)),
                patho_flags=patho_flags,
                patho_upsample=patho_upsample,
            )
            logger.info(f"modality_weights enabled: {mw}")
        if use_xmod_pairs or use_xmod_heads:
            dataset.sess_ids = session_ids(dataset.paths)
            dataset.mod_tags = classify_mod_tags(meta)
            logger.info(
                f"xmod_phys: {int(dataset.sess_ids.max()) + 1} sessions, "
                f"T1w={(dataset.mod_tags == 0).sum()} T1c={(dataset.mod_tags == 1).sum()} "
                f"FLAIR={(dataset.mod_tags == 2).sum()} DWI={(dataset.mod_tags == 3).sum()} "
                f"b0={(dataset.mod_tags == 4).sum()} T2w={(dataset.mod_tags == 5).sum()}"
            )

    if args.epochs:
        # schedule in epochs: the step counts follow from the dataset size and the global batch
        steps_per_epoch = len(dataset) / (args.batch_size * world_size * args.accum_iter)
        args.total_steps = round(args.epochs * steps_per_epoch)
        args.warmup_steps = round(args.warmup_epochs * steps_per_epoch)
        args.decay_steps = round(args.decay_epochs * steps_per_epoch)
        logger.info(f"{args.epochs} epochs of {steps_per_epoch:.1f} steps")

    lr_schedule = make_lr_schedule(
        args.lr, args.min_lr, args.total_steps, args.warmup_steps, args.decay_steps
    )
    logger.info(
        f"lr schedule: total steps = {args.total_steps}, warmup = {args.warmup_steps}, "
        f"decay = {args.decay_steps}"
    )

    # loss scaling not needed for bfloat16 (according to timm)
    if args.amp and args.amp_dtype != "bfloat16":
        loss_scaler = torch.GradScaler(device.type)
    else:
        loss_scaler = None

    # load checkpoint/resume training
    start_step, prev_wall_time = misc.load_model(args, model_without_ddp, optimizer, loss_scaler)

    collate = functools.partial(
        plan_batch,
        target_spacing=args.target_spacing,
        clip_quantiles=tuple(args.clip_quantiles),
        concat=bool(args.get("native", False)),
    )

    xmod_pair_prefs = (
        OmegaConf.to_container(args.xmod_pair_prefs, resolve=True)
        if args.get("xmod_pair_prefs")
        else None
    )

    def build_loader(batch_size: int, start_img: int) -> DataLoader:
        sampler = InfiniteSampler(
            len(dataset),
            seed=args.seed,
            start=start_img // 2 if use_xmod_pairs else start_img,
            rank=rank,
            world_size=world_size,
            weights=sample_weights,
        )
        if use_xmod_pairs:
            assert batch_size % 2 == 0 and world_size == 1, "xmod_session_pairs requires even batch_size and single GPU"
            sampler = CrossModSessionPairSampler(
                sampler, dataset.sess_ids, dataset.mod_tags, seed=args.seed, pair_prefs=xmod_pair_prefs
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=collate,
            pin_memory=True,
            drop_last=True,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            worker_init_fn=ignore_sigterm,
        )

    train_loader = build_loader(args.batch_size, start_step * args.accum_iter * args.batch_size * world_size)
    batch_transform = make_batch_transform(
        args,
        model_without_ddp,
        token_mm=args.get("token_mm"),
        num_visible=args.num_visible,
        num_predict=args.num_predict,
    )

    # on SIGTERM (e.g. preemption) finish the current step, save and exit. resumes when relaunched
    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda signum, frame: stop_event.set())

    stats = train(
        args,
        model,
        model_without_ddp,
        train_loader,
        build_loader,
        batch_transform,
        optimizer,
        loss_scaler,
        lr_schedule,
        start_step,
        prev_wall_time,
        process_start_time,
        device,
        batch_flops,
        stop_event,
        wd_init_refs=wd_init_refs,
    )

    if args.distributed:
        dist.destroy_process_group()
    if not misc.is_main_process():
        return

    step = stats["step"]
    images = step * args.accum_iter * args.batch_size * world_size
    summary = {
        "step": step,
        "images": images,
        "epochs": images / len(dataset),
        "train_flops": step * args.accum_iter * batch_flops * world_size,
        "wall_seconds": stats["wall_time"],
        "start_step": start_step,
        "done": stats["done"],
        "stopped_by_signal": stop_event.is_set(),
        "final_loss": stats["loss"],
        "num_params": num_params,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "num_gpus": world_size,
        "cpus": len(os.sched_getaffinity(0)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "git": misc.git_info(),
    }
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"summary:\n{json.dumps(summary, indent=2)}")
    wall_time_str = datetime.timedelta(seconds=int(stats["wall_time"]))
    if stats["done"]:
        logger.info(f"done! step {step}, wall time: {wall_time_str}")
    else:
        logger.info(f"stopped by signal at step {step}. wall time: {wall_time_str}")


def train(
    args: DictConfig,
    model: nn.Module,
    model_without_ddp: nn.Module,
    data_loader: Iterable,
    build_loader: Callable,
    batch_transform: Callable,
    optimizer: torch.optim.Optimizer,
    loss_scaler: torch.GradScaler | None,
    lr_schedule: np.ndarray,
    start_step: int,
    prev_wall_time: float,
    start_time: float,
    device: torch.device,
    batch_flops: float,
    stop_event: threading.Event,
    wd_init_refs: dict[str, Tensor] | None = None,
) -> dict:
    model.train()

    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter("grad", misc.SmoothedValue())
    metric_logger.add_meter("loss", misc.SmoothedValue())
    metric_logger.add_meter(
        "vol/s", misc.SmoothedValue(window_size=1, fmt="{value:.0f} ({global_avg:.0f})")
    )
    metric_logger.add_meter(
        "tflop/s", misc.SmoothedValue(window_size=1, fmt="{value:.0f} ({global_avg:.0f})")
    )
    metric_logger.add_meter(
        "watts", misc.SmoothedValue(window_size=1, fmt="{value:.0f} ({global_avg:.0f})")
    )

    # vol/s counts all gpus, tflop/s is per gpu
    throughput = misc.ThroughputMeter(
        {"vol": args.batch_size * misc.get_world_size(), "tflop": batch_flops / 1e12},
        device=device,
    )

    # steps count optimizer updates, batches count loader batches
    total_steps = args.total_steps if not args.debug else start_step + 10
    print_freq = args.print_freq if not args.debug else 1
    print_freq_batches = print_freq * args.accum_iter
    num_batches = total_steps * args.accum_iter
    start_batch = start_step * args.accum_iter

    amp_dtype = getattr(torch, args.amp_dtype)
    output_dir = Path(args.output_dir)
    log_path = output_dir / "log.json"
    # time limit on wall time from the start of main, summed over restarts
    time_limit = args.time_limit * 60 if args.time_limit else float("inf")
    time_schedule = bool(args.get("time_schedule")) and np.isfinite(time_limit)
    time_decay_frac = float(args.get("time_decay_frac", 0.2))
    late_cfg = args.get("late_stage")
    cur_token_mm = args.get("token_mm")
    cur_nv, cur_np = args.num_visible, args.num_predict
    cur_bs = args.batch_size
    late_switched = False
    images_seen = start_step * args.accum_iter * args.batch_size * misc.get_world_size()
    wd_init_mult = (
        float(args.muon_lr_mult) * float(args.natinit.get("block_lr_mult", 1.0)) * float(args.weight_decay)
        if wd_init_refs
        else 0.0
    )
    wd_init_params = (
        [(p, wd_init_refs[n]) for n, p in model_without_ddp.named_parameters() if n in wd_init_refs]
        if wd_init_refs
        else []
    )
    wd_ps = [p for p, _ in wd_init_params]
    wd_w0s = [w0 for _, w0 in wd_init_params]
    swa_frac = float(args.get("swa_frac", 0.0))
    swa_sum: dict[str, Tensor] | None = None
    swa_n = 0

    step = start_step
    done = False
    optimizer.zero_grad()

    prep_threads = int(args.get("prep_threads", 0)) if device.type == "cuda" else 0
    if prep_threads > 0:
        sys.setswitchinterval(0.001)
    cur_transform = batch_transform

    def wrap_loader(loader, transform_fn, n_threads: int = prep_threads):
        if n_threads > 0:
            return misc.prep_thread(loader, transform_fn, device, num_threads=n_threads)
        return iter(loader)

    loader_iter = wrap_loader(data_loader, cur_transform)
    if args.get("gc_freeze", True):
        gc.collect()
        gc.freeze()

    def iter_batches():
        try:
            while True:
                yield next(loader_iter)
        finally:
            if hasattr(loader_iter, "close"):
                loader_iter.close()

    batches = metric_logger.log_every(
        iter_batches(),
        print_freq_batches,
        "Train:",
        total_steps=num_batches,
        start_step=start_batch,
    )
    for batch_idx, batch in enumerate(batches, start=start_batch):
        need_update = (batch_idx + 1) % args.accum_iter == 0
        log_step = (batch_idx + 1) % print_freq_batches == 0
        wall_now = prev_wall_time + time.monotonic() - start_time
        if time_schedule:
            if step < args.warmup_steps:
                lr = args.lr * (step / max(args.warmup_steps, 1))
            else:
                frac = wall_now / time_limit
                decay_start = 1.0 - time_decay_frac
                if frac >= decay_start:
                    t = min((frac - decay_start) / max(time_decay_frac, 1e-6), 1.0)
                    lr = args.lr + t * (args.min_lr - args.lr)
                else:
                    lr = args.lr
        else:
            lr = float(lr_schedule[min(step, len(lr_schedule) - 1)])
        if need_update:
            misc.update_lr(optimizer.param_groups, lr)

        if prep_threads == 0:
            batch = misc.send_data(batch, device)
            # run volume processing on gpu, not cpu workers, ~25x faster
            batch = cur_transform(batch)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=args.amp):
            loss = model(tokens=batch["tokens"])
            n_imgs = int(batch["tokens"]["B"])
        images_seen += n_imgs * misc.get_world_size()

        loss_for_log = loss.detach()
        torch._assert_async(torch.isfinite(loss_for_log), "non-finite loss")

        grad_norm = misc.backward_step(
            loss / args.accum_iter,
            optimizer,
            scaler=loss_scaler,
            need_update=need_update,
            max_norm=args.clip_grad,
        )
        if need_update and wd_ps:
            with torch.no_grad():
                torch._foreach_add_(wd_ps, wd_w0s, alpha=lr * wd_init_mult)

        # log tensors without syncing, values are only read on log steps
        metric_logger.update(loss=loss_for_log)
        if need_update:
            metric_logger.update(lr=lr, grad=grad_norm)

        throughput.step()
        if log_step:
            metric_logger.update(**throughput.compute())
            log_stats = {
                "step": step + 1,
                "loss": metric_logger.loss.value,
                "lr": lr,
                "grad": metric_logger.grad.value,
                "vol_per_sec": metric_logger.meters["vol/s"].value,
                "tflop_per_sec": metric_logger.meters["tflop/s"].value,
                "watts": metric_logger.meters["watts"].value,
            }
            if misc.is_main_process():
                with log_path.open("a") as f:
                    print(json.dumps(log_stats), file=f)
            if args.wandb:
                wandb.log({f"train/{k}": v for k, v in log_stats.items()}, step=step + 1)

        if not need_update:
            continue
        step += 1
        wall_time = prev_wall_time + time.monotonic() - start_time
        if swa_frac > 0.0 and np.isfinite(time_limit) and (wall_time / time_limit) >= (1.0 - swa_frac):
            if step % 10 == 0:
                with torch.no_grad():
                    if swa_sum is None:
                        swa_sum = {k: v.detach().float().cpu().clone() for k, v in model_without_ddp.state_dict().items()}
                    else:
                        for k, v in model_without_ddp.state_dict().items():
                            swa_sum[k].add_(v.detach().float().cpu())
                    swa_n += 1
        if late_cfg and not late_switched and (wall_time / time_limit) >= float(late_cfg.frac):
            late_switched = True
            cur_token_mm = int(late_cfg.token_mm)
            cur_nv = int(late_cfg.num_visible)
            cur_np = int(late_cfg.num_predict)
            cur_bs = int(late_cfg.batch_size)
            if hasattr(loader_iter, "close"):
                loader_iter.close()
            mem_msg = ""
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                if args.compile and args.get("native", False):
                    torch.compiler.reset()
                if args.get("gc_freeze", True):
                    gc.unfreeze()
                gc.collect()
                torch.cuda.empty_cache()
                if args.get("gc_freeze", True):
                    gc.freeze()
                mem_msg = (
                    f" (gpu alloc {torch.cuda.memory_allocated(device) / 1e6:.0f} MB, "
                    f"resv {torch.cuda.memory_reserved(device) / 1e6:.0f} MB)"
                )
            cur_transform = make_batch_transform(
                args,
                model_without_ddp,
                token_mm=cur_token_mm,
                num_visible=cur_nv,
                num_predict=cur_np,
            )
            # Phase 2 is compute-bound (bs=12, ~0.4 s/step); 1 prep thread avoids 3x concurrent GPU prep VRAM
            loader_iter = wrap_loader(build_loader(cur_bs, images_seen), cur_transform, n_threads=min(prep_threads, 1))
            logger.info(
                f"late_stage switch at step {step} ({wall_time / 60:.1f} min): "
                f"token_mm={cur_token_mm}, bs={cur_bs}, nv={cur_nv}, np={cur_np}{mem_msg}"
            )
        done = (not time_schedule and step == total_steps) or wall_time >= time_limit
        is_last = done or stop_event.is_set()
        if args.distributed:
            # every rank stops with rank 0, else the others hang in the next all-reduce
            flags = torch.tensor([done, is_last], dtype=torch.int32, device=device)
            dist.broadcast(flags, src=0)
            done, is_last = (bool(f) for f in flags.tolist())

        is_save_step = step % args.checkpoint_period == 0 or step in (args.checkpoint_steps or [])
        if is_save_step or is_last:
            if is_last and swa_sum is not None and swa_n > 0:
                with torch.no_grad():
                    cur_sd = model_without_ddp.state_dict()
                    avg_sd = {k: (v / swa_n).to(device=cur_sd[k].device, dtype=cur_sd[k].dtype) for k, v in swa_sum.items()}
                    model_without_ddp.load_state_dict(avg_sd)
                logger.info(f"loaded SWA averaged weights ({swa_n} snapshots)")
            misc.save_model(args, step, model_without_ddp, optimizer, loss_scaler, wall_time)

        if is_last:
            if hasattr(loader_iter, "close"):
                loader_iter.close()
            break

    logger.info(f"Averaged stats: {metric_logger}")
    return {
        "step": step,
        "done": done,
        "wall_time": prev_wall_time + time.monotonic() - start_time,
        "loss": metric_logger.loss.median,
    }


def make_optimizer(args: DictConfig, model: nn.Module):
    # cast or else it corrupts the checkpoint
    betas = tuple(args.betas) if args.betas is not None else None
    block_lr_mult = (
        float(args.natinit.get("block_lr_mult", 1.0))
        if (args.get("natinit") and args.natinit.get("enabled"))
        else 1.0
    )
    if args.optimizer == "adamw":
        param_groups = misc.get_param_groups(model)
        misc.update_lr(param_groups, args.lr)
        misc.update_wd(param_groups, args.weight_decay)
        return torch.optim.AdamW(param_groups, betas=betas, fused=args.fused_adamw)
    assert args.optimizer == "muon", f"unknown optimizer {args.optimizer}"
    # muon for the block matrices, adamw for the rest (embeddings, head, norms, biases)
    muon_names = [
        n
        for n, p in model.named_parameters()
        if is_muon_param(n, p, args.muon_encoder_only, args.muon_decoder_only, args.muon_all_matrices)
    ]
    logger.info(f"muon params: {len(muon_names)} matrices (enc block_lr_mult={block_lr_mult})")
    adamw_groups = misc.get_param_groups(model, skip_names=set(muon_names))
    params = dict(model.named_parameters())
    enc_muon = [params[n] for n in muon_names if n.startswith("blocks.")]
    other_muon = [params[n] for n in muon_names if not n.startswith("blocks.")]
    muon_groups = []
    if enc_muon:
        muon_groups.append(
            {"params": enc_muon, "lr_multiplier": args.muon_lr_mult * block_lr_mult, "wd_multiplier": 1.0}
        )
    if other_muon:
        muon_groups.append(
            {"params": other_muon, "lr_multiplier": args.muon_lr_mult, "wd_multiplier": 1.0}
        )
    for groups in (adamw_groups, muon_groups):
        misc.update_lr(groups, args.lr)
        misc.update_wd(groups, args.weight_decay)
    return CombinedOptimizer(
        [
            torch.optim.AdamW(adamw_groups, betas=betas, fused=args.fused_adamw),
            Muon(muon_groups, momentum=args.muon_momentum, fused=args.muon_fused),
        ]
    )


def ignore_sigterm(worker_id: int):
    # `timeout` signals the whole process group. workers keep loading until the main process exits
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def make_lr_schedule(
    lr: float, min_lr: float, total_steps: int, warmup_steps: int, decay_steps: int
) -> np.ndarray:
    warmup = np.linspace(0.0, lr, warmup_steps, endpoint=False)
    stable = np.full(total_steps - warmup_steps - decay_steps, lr)
    decay = np.linspace(lr, min_lr, decay_steps)
    return np.concatenate([warmup, stable, decay])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--overrides", type=str, default=None, nargs="+")
    args = parser.parse_args()
    cfg = OmegaConf.load(DEFAULT_CONFIG)
    if args.config:
        cfg = OmegaConf.unsafe_merge(cfg, OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.unsafe_merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg)
