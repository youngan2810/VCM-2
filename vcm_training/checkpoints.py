import os
import random
from pathlib import Path

import torch


CHECKPOINT_SCHEMA = 10


def capture_rng(device):
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def build_checkpoint(
    epoch,
    system,
    optimizer,
    scaler,
    history,
    early_stop_state,
    global_step,
    rng_states,
    config,
):
    return {
        "schema_version": CHECKPOINT_SCHEMA,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "state_dict": system.video_model.state_dict(),
        "cloned_frontend_state_dict": system.cloned_frontend.state_dict(),
        "optimizer": optimizer.state_dict(),
        "grad_scaler": scaler.state_dict() if scaler is not None else None,
        "history": history,
        "early_stop_state": early_stop_state,
        "rng_states": rng_states,
        "config": config,
        "trainable_components": ["dcvc_rt_dmc", "yolov5_frontend_0_4"],
        "frozen_components": ["dcvc_rt_dmci", "yolov5_teacher"],
        "objective": "mean_t[BPP_t + lambda(base_qp)*w_t*FeatureMSE_t]",
    }


def load_resume(path, system, optimizer, scaler, expected_config):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    schema = ckpt.get("schema_version")
    if schema not in (9, CHECKPOINT_SCHEMA):
        raise ValueError("Unsupported checkpoint schema")
    stored = ckpt.get("config", {})
    compatibility_keys = [
        "lambda_min", "lambda_max", "p_frames", "crop_size", "batch_size",
        "qp_min", "qp_max", "freeze_bn_stats", "learning_rate", "weight_decay",
        "grad_clip", "amp", "seed", "val_qps", "max_val_sequences",
        "min_epochs", "patience", "min_delta_rel", "overfit_patience",
        "overfit_val_rel", "overfit_train_rel", "validation_list",
        "dcvc_rt_root", "yolov5_root", "image_ckpt", "yolo_weights",
    ]
    mismatches = [k for k in compatibility_keys if stored.get(k) != expected_config.get(k)]
    if mismatches:
        raise ValueError(f"Resume config differs for: {', '.join(mismatches)}")
    system.video_model.load_state_dict(ckpt["state_dict"], strict=True)
    system.cloned_frontend.load_state_dict(ckpt["cloned_frontend_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("grad_scaler") is not None:
        scaler.load_state_dict(ckpt["grad_scaler"])
    return ckpt
