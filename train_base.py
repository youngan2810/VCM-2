#!/usr/bin/env python3
"""Train one DCVC-RT machine-base model with random QP -> interpolated lambda.

Design goals:
- Keep the SVC base-layer objective: rate + lambda * YOLO feature MSE.
- Keep DCVC-RT variable-rate training: one random base QP in [0, 63] per batch,
  hierarchical QP offsets for P-frames, and one QP-adaptive model.
- Train DMC + cloned YOLOv5 front-end; freeze DMCI + YOLO teacher.
- Preserve temporal back-propagation through the loss-bearing P-frame group.
- Persist every-batch logs, epoch curves, resumable checkpoints and early stop.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from vcm_training.checkpoints import (
    CHECKPOINT_SCHEMA,
    atomic_torch_save,
    build_checkpoint,
    capture_rng,
    load_resume,
    restore_rng,
)
from vcm_training.dataset import VimeoSeptuplet, deterministic_subset_indices, seed_worker
from vcm_training.distributed import all_gather_object, reduce_mean, setup, sync_int
from vcm_training.early_stopping import EarlyStopper
from vcm_training.logging_utils import BatchLogger, OptionalComet, plot_curves, save_history
from vcm_training.rate_control import (
    LambdaSchedule,
    QP_MAX,
    QP_MIN,
    hierarchical_distortion_weights,
    hierarchical_qps,
    schedule_self_check,
    validate_qp_tables,
)
from vcm_training.system import MachineBaseSystem
from vcm_training.training_extensions import install_training_extensions
from vcm_training.upstream import configure_dcvc
from vcm_training.yolo_features import (
    extract_teacher_feature,
    freeze_batchnorm_running_stats,
    load_teacher_and_clone,
)


DEFAULT_VAL_QPS = (0, 21, 42, 63)


def parse_args():
    p = argparse.ArgumentParser(
        description="DCVC-RT VCM: single model, random QP -> geometric lambda"
    )
    p.add_argument("--dataset", help="Vimeo-90K Septuplet root", required=False)
    p.add_argument("--dcvc_rt_root", default="./dcvc_rt")
    p.add_argument("--yolov5_root", default="./third_party/yolov5")
    p.add_argument("--image_ckpt", default="./weights/cvpr2025_image.pth.tar")
    p.add_argument("--video_ckpt", default="./weights/cvpr2025_video.pth.tar")
    p.add_argument("--yolo_weights", default="./weights/yolov5s.pt")
    p.add_argument("--output_dir", default="./runs/random_qp_lambda")

    # Training setup. N=5 is intentionally the paper-style loss-bearing group.
    p.add_argument("--epochs", type=int, default=30, help="maximum epochs")
    p.add_argument("--batch_size", type=int, default=4, help="global batch across all DDP ranks")
    p.add_argument("--p_frames", type=int, default=5, choices=range(1, 7))
    p.add_argument("--crop_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)

    # One-model rate control. Defaults preserve the current repository's 1 -> 64 map.
    p.add_argument("--lambda_min", type=float, default=1.0)
    p.add_argument("--lambda_max", type=float, default=64.0)
    p.add_argument("--qp_min", type=int, default=QP_MIN, choices=range(0, 64))
    p.add_argument("--qp_max", type=int, default=QP_MAX, choices=range(0, 64))

    # Validation is deterministic and deliberately bounded for practical early-stop feedback.
    p.add_argument("--validation_list", default="sep_testlist.txt")
    p.add_argument("--val_qps", type=int, nargs="+", default=list(DEFAULT_VAL_QPS))
    p.add_argument("--max_val_sequences", type=int, default=128,
                   help="0 = use the entire validation list")

    # Early stopping: plateau OR explicit train/val divergence.
    p.add_argument("--min_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_delta_rel", type=float, default=0.002)
    p.add_argument("--overfit_patience", type=int, default=3)
    p.add_argument("--overfit_val_rel", type=float, default=0.02)
    p.add_argument("--overfit_train_rel", type=float, default=0.002)

    # Stability: BN affine remains trainable but running stats stay pretrained.
    p.add_argument("--freeze_bn_stats", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--resume", nargs="?", const="auto",
                   help="resume; omit path to use output_dir/last.pth.tar")
    p.add_argument("--comet", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--comet_project", default="dcvc-rt-vcm")
    p.add_argument("--experiment_name", default="random_qp_lambda_single_model")
    p.add_argument("--self_check", action="store_true")
    p.add_argument("--check_dataset", action="store_true")
    return p.parse_args()


def validate_args(args, world_size):
    positive = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "p_frames": args.p_frames,
        "crop_size": args.crop_size,
        "learning_rate": args.learning_rate,
        "grad_clip": args.grad_clip,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
    }
    invalid = [k for k, v in positive.items() if v <= 0]
    if invalid:
        raise ValueError(f"Must be positive: {', '.join(invalid)}")
    if args.workers < 0 or args.weight_decay < 0 or args.max_val_sequences < 0:
        raise ValueError("workers/weight_decay/max_val_sequences cannot be negative")
    for name in ("min_delta_rel", "overfit_val_rel", "overfit_train_rel"):
        if getattr(args, name) < 0:
            raise ValueError(f"{name} cannot be negative")
    if args.overfit_patience <= 0:
        raise ValueError("overfit_patience must be positive")
    if args.batch_size % world_size:
        raise ValueError("Global --batch_size must be divisible by DDP world size")
    if args.qp_min != 0 or args.qp_max != 63:
        raise ValueError(
            "This DCVC-RT model has 64 trained rate points; use QP range 0..63 "
            "to preserve the intended variable-rate training distribution."
        )
    if args.min_epochs > args.epochs:
        raise ValueError("min_epochs cannot exceed epochs")
    if any(qp < args.qp_min or qp > args.qp_max for qp in args.val_qps):
        raise ValueError("Validation QPs must lie inside training QP range")


def config_dict(args):
    # Store only JSON-serializable values. Paths are kept as strings for auditability.
    return {
        "dataset": str(args.dataset) if args.dataset else None,
        "dcvc_rt_root": str(args.dcvc_rt_root),
        "yolov5_root": str(args.yolov5_root),
        "image_ckpt": str(args.image_ckpt),
        "video_ckpt": str(args.video_ckpt),
        "yolo_weights": str(args.yolo_weights),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "p_frames": args.p_frames,
        "crop_size": args.crop_size,
        "workers": args.workers,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "amp": args.amp,
        "seed": args.seed,
        "lambda_min": args.lambda_min,
        "lambda_max": args.lambda_max,
        "qp_min": args.qp_min,
        "qp_max": args.qp_max,
        "validation_list": args.validation_list,
        "val_qps": list(args.val_qps),
        "max_val_sequences": args.max_val_sequences,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "min_delta_rel": args.min_delta_rel,
        "overfit_patience": args.overfit_patience,
        "overfit_val_rel": args.overfit_val_rel,
        "overfit_train_rel": args.overfit_train_rel,
        "freeze_bn_stats": args.freeze_bn_stats,
        "objective": "mean_t[BPP_t + lambda(base_qp)*w_t*FeatureMSE_t]",
        "lambda_mapping": "geometric",
        "qp_sampling": "uniform_integer_0_63_per_global_batch",
        "hierarchical_qp_offsets": [0, 8, 0, 4, 0, 4, 0, 4],
        "distortion_weights": [0.5, 1.2, 0.5, 0.9],
        "feature_frontend": "YOLOv5s layers 0..4",
        "accuracy_curve": "feature_cosine_similarity_proxy_not_map",
    }


def set_seed(seed, rank):
    value = int(seed) + int(rank)
    random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(value)


def move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def amp_context(enabled, device):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def fp32_context(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


def make_grad_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def prepare_datasets(args, rank, world_size, device):
    train_ds = VimeoSeptuplet(
        args.dataset,
        crop_size=args.crop_size,
        p_frames=args.p_frames,
        list_name="sep_trainlist.txt",
        random_crop=True,
        random_temporal_window=True,
        seed=args.seed,
    )
    val_full = VimeoSeptuplet(
        args.dataset,
        crop_size=args.crop_size,
        p_frames=args.p_frames,
        list_name=args.validation_list,
        random_crop=False,
        random_temporal_window=False,
        seed=args.seed + 999,
    )
    selected = deterministic_subset_indices(
        len(val_full), args.max_val_sequences, args.seed + 999
    )
    val_ds = VimeoSeptuplet(
        args.dataset,
        crop_size=args.crop_size,
        p_frames=args.p_frames,
        list_name=args.validation_list,
        random_crop=False,
        random_temporal_window=False,
        indices=selected,
        seed=args.seed + 999,
    )
    per_rank_batch = args.batch_size // world_size
    if len(train_ds) < args.batch_size or len(val_ds) < args.batch_size:
        raise ValueError("Train/validation sets must each contain at least one global batch")

    # Always use DistributedSampler, including world_size=1. Its set_epoch()
    # makes sample order reproducible at epoch boundaries and therefore resume-safe.
    train_sampler = DistributedSampler(
        train_ds, num_replicas=world_size, rank=rank,
        shuffle=True, seed=args.seed, drop_last=False,
    )
    val_sampler = DistributedSampler(
        val_ds, num_replicas=world_size, rank=rank,
        shuffle=False, seed=args.seed + 999, drop_last=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=per_rank_batch,
        shuffle=False,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        # Workers are restarted each epoch so dataset.set_epoch() is visible in
        # every worker. This is slightly slower but makes resume deterministic.
        persistent_workers=False,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=per_rank_batch,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=False,
        worker_init_fn=seed_worker,
    )
    return train_loader, val_loader, train_sampler


def build_models(args, device):
    DMCI, DMC, get_state_dict, rgb2ycbcr, ycbcr2rgb = configure_dcvc(args.dcvc_rt_root)
    image_model = DMCI().to(device)
    video_model = DMC().to(device)
    image_model.load_state_dict(get_state_dict(args.image_ckpt), strict=True)
    video_model.load_state_dict(get_state_dict(args.video_ckpt), strict=True)
    install_training_extensions(image_model, video_model)

    image_model.eval()
    for p in image_model.parameters():
        p.requires_grad_(False)

    teacher, teacher_front, clone = load_teacher_and_clone(
        args.yolov5_root, args.yolo_weights, device
    )
    teacher.eval()
    teacher_front.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in teacher_front.parameters():
        p.requires_grad_(False)

    system = MachineBaseSystem(video_model, clone, ycbcr2rgb).to(device)
    system.train()
    if args.freeze_bn_stats:
        freeze_batchnorm_running_stats(system.cloned_frontend)
    return image_model, teacher_front, system, rgb2ycbcr


def forward_group(
    model,
    system,
    image_model,
    teacher_front,
    rgb2ycbcr,
    sequences,
    base_qp,
    lambda_task,
    p_frames,
):
    # New clip = new temporal state. Frame 0 is a frozen intra-coded reference.
    system.video_model.clear_dpb()
    system.video_model.set_curr_poc(0)
    # Keep the frozen reference codec and frozen teacher targets in fp32 even
    # when DMC/clone training uses AMP. This avoids changing the supervision or
    # temporal reference just because mixed precision was enabled for memory.
    with torch.no_grad(), fp32_context(sequences.device):
        ref_ycbcr = image_model.forward_reconstruction(
            rgb2ycbcr(sequences[:, 0].float()), base_qp
        )
    system.video_model.add_ref_frame(None, ref_ycbcr)

    rgb_p = sequences[:, 1 : 1 + p_frames]
    with fp32_context(sequences.device):
        ycbcr_p = torch.stack(
            [rgb2ycbcr(rgb_p[:, i].float()) for i in range(p_frames)], dim=1
        )
    with torch.no_grad(), fp32_context(sequences.device):
        targets = torch.stack(
            [extract_teacher_feature(teacher_front, rgb_p[:, i].float()) for i in range(p_frames)],
            dim=1,
        )

    qps = hierarchical_qps(system.video_model, base_qp, p_frames)
    validate_qp_tables(system.video_model, qps)
    weights = hierarchical_distortion_weights(p_frames)
    return model(ycbcr_p, targets, qps, lambda_task, weights)


@torch.no_grad()
def validate_epoch(
    model,
    system,
    image_model,
    teacher_front,
    rgb2ycbcr,
    loader,
    schedule,
    args,
    device,
    rank,
    world_size,
):
    # Validation is fully deterministic and evaluates EVERY selected clip at
    # EVERY validation QP. This avoids content/QP assignment bias and makes the
    # early-stop metric an actual uniform mean over the requested operating points.
    system.eval()
    per_qp = {
        int(qp): torch.zeros(5, device=device, dtype=torch.float64)
        for qp in args.val_qps
    }
    progress = tqdm(loader, desc="validation", disable=rank != 0, leave=False)
    for sequences in progress:
        sequences = sequences.to(device, non_blocking=True)
        for base_qp in args.val_qps:
            base_qp = int(base_qp)
            lam = schedule(base_qp)
            with amp_context(args.amp, device):
                out = forward_group(
                    model, system, image_model, teacher_front, rgb2ycbcr,
                    sequences, base_qp, lam, args.p_frames,
                )
            system.video_model.clear_dpb()
            per_qp[base_qp] += torch.tensor(
                [
                    float(out["loss"]),
                    float(out["bpp"]),
                    float(out["feature_mse"]),
                    float(out["feature_similarity"]),
                    1.0,
                ],
                device=device,
                dtype=torch.float64,
            )

    for sums in per_qp.values():
        if world_size > 1:
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)

    total = torch.zeros(5, device=device, dtype=torch.float64)
    result = {}
    for qp in args.val_qps:
        qp = int(qp)
        sums = per_qp[qp]
        count = sums[4].item()
        if count <= 0:
            raise RuntimeError(f"Validation produced no complete batch for QP {qp}")
        total += sums
        result.update({
            f"val_qp{qp}_loss": (sums[0] / count).item(),
            f"val_qp{qp}_bpp": (sums[1] / count).item(),
            f"val_qp{qp}_feature_mse": (sums[2] / count).item(),
            f"val_qp{qp}_feature_similarity_pct": (100.0 * sums[3] / count).item(),
        })

    count = total[4].item()
    result.update({
        "val_loss": (total[0] / count).item(),
        "val_bpp": (total[1] / count).item(),
        "val_feature_mse": (total[2] / count).item(),
        "val_feature_similarity_pct": (100.0 * total[3] / count).item(),
    })

    system.train()
    if args.freeze_bn_stats:
        freeze_batchnorm_running_stats(system.cloned_frontend)
    return result


def build_eval_checkpoint(epoch, system, cfg, record, stop_reason=""):
    return {
        "schema_version": CHECKPOINT_SCHEMA,
        "epoch": int(epoch),
        "state_dict": system.video_model.state_dict(),
        "cloned_frontend_state_dict": system.cloned_frontend.state_dict(),
        "trainable_components": ["dcvc_rt_dmc", "yolov5_frontend_0_4"],
        "frozen_components": ["dcvc_rt_dmci", "yolov5_teacher"],
        "lambda_range": [cfg["lambda_min"], cfg["lambda_max"]],
        "lambda_mapping": "geometric_qp",
        "qp_sampling": ["uniform", 0, 63],
        "hierarchical_qp": True,
        "hierarchical_qp_offsets": cfg["hierarchical_qp_offsets"],
        "hierarchical_distortion_weights": cfg["distortion_weights"],
        "objective": cfg["objective"],
        "selection": {
            "metric": "deterministic_vimeo_validation_loss",
            "record": record,
            "stop_reason": stop_reason,
        },
    }


def run_self_check(args):
    schedule = LambdaSchedule(args.lambda_min, args.lambda_max, 0, 63)
    schedule_self_check(schedule)
    landmarks = schedule.landmarks()
    assert math.isclose(landmarks[0], args.lambda_min)
    assert math.isclose(landmarks[63], args.lambda_max)
    if math.isclose(args.lambda_min, 1.0) and math.isclose(args.lambda_max, 64.0):
        for qp, expected in ((0, 1.0), (21, 4.0), (42, 16.0), (63, 64.0)):
            assert math.isclose(schedule(qp), expected, rel_tol=1e-9)
    from vcm_training.losses import feature_cosine_similarity, feature_mse, machine_rd_loss
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[1.0, 0.0]])
    assert feature_mse(a, b).item() == 0.0
    assert math.isclose(feature_cosine_similarity(a, b).item(), 1.0)
    loss = machine_rd_loss([torch.tensor(1.0)], [torch.tensor(2.0)], 2.0, [0.5])
    assert math.isclose(loss.item(), 3.0)
    stopper = EarlyStopper(min_epochs=2, patience=2, min_delta_rel=0.0)
    assert stopper.update(1, 1.0, 1.0)[0]
    assert not stopper.update(2, 0.9, 1.0)[1]
    assert stopper.update(3, 0.8, 1.0)[1]
    print("Self-check passed")
    print("Lambda landmarks:", {q: round(v, 8) for q, v in landmarks.items()})


def train(args):
    device, rank, world_size, local_rank = setup(args.device)
    validate_args(args, world_size)
    set_seed(args.seed, rank)
    cfg = config_dict(args)
    schedule = LambdaSchedule(args.lambda_min, args.lambda_max, args.qp_min, args.qp_max)
    schedule_self_check(schedule)

    output = Path(args.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print("Device/world:", device, world_size)
        print("Objective:", cfg["objective"])
        print("Lambda landmarks:", {q: round(v, 6) for q, v in schedule.landmarks().items()})

    train_loader, val_loader, train_sampler = prepare_datasets(args, rank, world_size, device)
    image_model, teacher_front, system, rgb2ycbcr = build_models(args, device)

    trainable = [p for p in system.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = make_grad_scaler(args.amp and device.type == "cuda")

    wrapped = DDP(
        system,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
    ) if world_size > 1 else system

    early = EarlyStopper(
        min_epochs=args.min_epochs,
        patience=args.patience,
        min_delta_rel=args.min_delta_rel,
        overfit_patience=args.overfit_patience,
        overfit_val_rel=args.overfit_val_rel,
        overfit_train_rel=args.overfit_train_rel,
    )
    history = []
    start_epoch = 1
    global_step = 0
    last_path = output / "last.pth.tar"
    best_train_path = output / "best_train_state.pth.tar"
    best_eval_path = output / "best.pth"
    batch_csv = output / "batch_log.csv"

    if args.resume:
        resume_path = last_path if args.resume == "auto" else Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = load_resume(resume_path, system, optimizer, scaler, cfg)
        move_optimizer_state(optimizer, device)
        rng_states = ckpt.get("rng_states", [])
        if len(rng_states) != world_size:
            raise ValueError("Resume requires the same DDP world size")
        restore_rng(rng_states[rank], device)
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        history = list(ckpt.get("history", []))
        early = EarlyStopper(
            min_epochs=args.min_epochs,
            patience=args.patience,
            min_delta_rel=args.min_delta_rel,
            overfit_patience=args.overfit_patience,
            overfit_val_rel=args.overfit_val_rel,
            overfit_train_rel=args.overfit_train_rel,
            state=ckpt.get("early_stop_state"),
        )
        if rank == 0:
            print(f"Resumed {resume_path} after epoch {start_epoch - 1}")

    batch_logger = BatchLogger(batch_csv, append=bool(args.resume)) if rank == 0 else None
    comet = OptionalComet(
        enabled=args.comet and rank == 0,
        project_name=args.comet_project,
        experiment_name=args.experiment_name,
        params=cfg,
    )

    if start_epoch > args.epochs or early.state.stopped:
        if rank == 0:
            print("Nothing to train: requested epochs already reached or checkpoint already stopped.")
        if batch_logger:
            batch_logger.close()
        comet.end()
        return

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            train_sampler.set_epoch(epoch)
            train_loader.dataset.set_epoch(epoch)
            system.train()
            if args.freeze_bn_stats:
                freeze_batchnorm_running_stats(system.cloned_frontend)

            epoch_sums = torch.zeros(5, device=device, dtype=torch.float64)
            progress = tqdm(
                train_loader,
                desc=f"epoch {epoch}/{args.epochs}",
                disable=rank != 0,
            )
            for batch_idx, sequences in enumerate(progress, start=1):
                sampled = random.randint(args.qp_min, args.qp_max) if rank == 0 else 0
                base_qp = sync_int(sampled, device, rank, world_size)
                lam = schedule(base_qp)
                sequences = sequences.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with amp_context(args.amp, device):
                    out = forward_group(
                        wrapped, system, image_model, teacher_front, rgb2ycbcr,
                        sequences, base_qp, lam, args.p_frames,
                    )

                if scaler.is_enabled():
                    scaler.scale(out["loss"]).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable, args.grad_clip, error_if_nonfinite=True
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    out["loss"].backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable, args.grad_clip, error_if_nonfinite=True
                    )
                    optimizer.step()
                system.video_model.clear_dpb()

                values = reduce_mean(
                    [
                        float(out["loss"].detach()),
                        float(out["bpp"].detach()),
                        float(out["feature_mse"].detach()),
                        float(out["feature_similarity"].detach()),
                        float(grad_norm),
                    ],
                    device,
                    world_size,
                )
                loss_v, bpp_v, mse_v, sim_v, grad_v = values
                epoch_sums += torch.tensor(
                    [loss_v, bpp_v, mse_v, sim_v, 1.0], device=device, dtype=torch.float64
                )
                global_step += 1

                if rank == 0:
                    row = {
                        "epoch": epoch,
                        "batch": batch_idx,
                        "global_step": global_step,
                        "base_qp": base_qp,
                        "lambda_task": lam,
                        "loss": loss_v,
                        "bpp": bpp_v,
                        "feature_mse": mse_v,
                        "feature_similarity_pct": 100.0 * sim_v,
                        "grad_norm": grad_v,
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                    batch_logger.log(row)
                    comet.log_batch(
                        {
                            "batch/loss": loss_v,
                            "batch/bpp": bpp_v,
                            "batch/feature_mse": mse_v,
                            "batch/feature_similarity_pct": 100.0 * sim_v,
                            "batch/grad_norm": grad_v,
                            "batch/base_qp": base_qp,
                            "batch/lambda": lam,
                        },
                        step=global_step,
                        epoch=epoch,
                    )
                    progress.set_postfix(
                        loss=f"{loss_v:.4f}",
                        bpp=f"{bpp_v:.4f}",
                        fmse=f"{mse_v:.5f}",
                        fsim=f"{100.0 * sim_v:.2f}%",
                        qp=base_qp,
                        lam=f"{lam:.3f}",
                    )

            count = epoch_sums[4].item()
            if count <= 0:
                raise RuntimeError("Training produced no complete batch")
            train_record = {
                "epoch": epoch,
                "loss": (epoch_sums[0] / count).item(),
                "bpp": (epoch_sums[1] / count).item(),
                "feature_mse": (epoch_sums[2] / count).item(),
                "feature_similarity_pct": (100.0 * epoch_sums[3] / count).item(),
            }
            val_record = validate_epoch(
                wrapped, system, image_model, teacher_front, rgb2ycbcr,
                val_loader, schedule, args, device, rank, world_size,
            )
            record = {**train_record, **val_record}
            history.append(record)

            improved, should_stop, reason = early.update(
                epoch, record["loss"], record["val_loss"]
            )
            rng_states = all_gather_object(capture_rng(device), world_size)

            if rank == 0:
                save_history(history, output / "epoch_history.json", output / "epoch_history.csv")
                plot_paths = plot_curves(history, output)
                checkpoint = build_checkpoint(
                    epoch=epoch,
                    system=system,
                    optimizer=optimizer,
                    scaler=scaler,
                    history=history,
                    early_stop_state=early.state_dict(),
                    global_step=global_step,
                    rng_states=rng_states,
                    config=cfg,
                )
                atomic_torch_save(checkpoint, last_path)
                if improved:
                    atomic_torch_save(checkpoint, best_train_path)
                    atomic_torch_save(
                        build_eval_checkpoint(epoch, system, cfg, record, reason),
                        best_eval_path,
                    )
                comet.log_epoch(
                    {
                        "epoch/train_loss": record["loss"],
                        "epoch/val_loss": record["val_loss"],
                        "epoch/train_bpp": record["bpp"],
                        "epoch/val_bpp": record["val_bpp"],
                        "epoch/train_feature_mse": record["feature_mse"],
                        "epoch/val_feature_mse": record["val_feature_mse"],
                        "epoch/train_feature_similarity_pct": record["feature_similarity_pct"],
                        "epoch/val_feature_similarity_pct": record["val_feature_similarity_pct"],
                    },
                    epoch=epoch,
                )
                for path in plot_paths:
                    comet.log_asset(path)
                print(
                    f"\nEpoch {epoch}: train_loss={record['loss']:.6f}, "
                    f"val_loss={record['val_loss']:.6f}, "
                    f"val_feature_similarity={record['val_feature_similarity_pct']:.3f}% "
                    f"{'[BEST]' if improved else ''}"
                )
                print(
                    f"EarlyStop: best_epoch={early.state.best_epoch}, "
                    f"bad_epochs={early.state.bad_epochs}/{args.patience}, "
                    f"overfit_epochs={early.state.overfit_epochs}/{args.overfit_patience}"
                )

            # Every rank must stop on the same epoch.
            stop_flag = sync_int(1 if should_stop else 0, device, rank, world_size)
            if stop_flag:
                if rank == 0:
                    summary = {
                        "stopped_epoch": epoch,
                        "best_epoch": early.state.best_epoch,
                        "best_val_loss": early.state.best_val,
                        "reason": reason,
                        "max_epochs": args.epochs,
                    }
                    (output / "stop_summary.json").write_text(
                        json.dumps(summary, indent=2), encoding="utf-8"
                    )
                    print(f"EARLY STOP at epoch {epoch}: {reason}")
                    print(f"Best checkpoint: {best_eval_path}")
                break
            if world_size > 1:
                dist.barrier()
        else:
            if rank == 0:
                summary = {
                    "stopped_epoch": args.epochs,
                    "best_epoch": early.state.best_epoch,
                    "best_val_loss": early.state.best_val,
                    "reason": "max_epochs_reached",
                    "max_epochs": args.epochs,
                }
                (output / "stop_summary.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
    finally:
        if batch_logger is not None:
            batch_logger.close()
        comet.end()
        system.video_model.clear_dpb()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    if args.self_check:
        run_self_check(args)
        sys.exit(0)
    if not args.dataset:
        raise ValueError("--dataset is required unless --self_check is used")
    if args.check_dataset:
        sample = VimeoSeptuplet(
            args.dataset, crop_size=args.crop_size, p_frames=args.p_frames
        )[0]
        expected = (1 + args.p_frames, 3, args.crop_size, args.crop_size)
        assert tuple(sample.shape) == expected, (sample.shape, expected)
        print("Dataset check passed:", tuple(sample.shape))
        sys.exit(0)
    train(args)
