import os

import torch
import torch.distributed as dist


def setup(device_name="cuda"):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size == 1:
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device(device_name), rank, world_size, local_rank
    if not torch.cuda.is_available():
        raise RuntimeError("DDP requires CUDA/NCCL")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    return torch.device("cuda", local_rank), rank, world_size, local_rank


def sync_int(value, device, rank, world_size):
    if world_size == 1:
        return int(value)
    tensor = torch.tensor(int(value) if rank == 0 else 0, device=device, dtype=torch.int64)
    dist.broadcast(tensor, 0)
    return int(tensor.item())


def reduce_mean(values, device, world_size):
    tensor = torch.tensor(values, device=device, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= world_size
    return tensor.tolist()


def all_gather_object(value, world_size):
    if world_size == 1:
        return [value]
    out = [None] * world_size
    dist.all_gather_object(out, value)
    return out
