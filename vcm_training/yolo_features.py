import copy
import contextlib
import sys
from pathlib import Path

import torch
from torch import nn

FRONTEND_LAST_LAYER = 4


@contextlib.contextmanager
def trusted_torch_load_compat():
    """Compatibility for trusted official YOLOv5 .pt files on PyTorch >=2.6."""
    original = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = _load
    try:
        yield
    finally:
        torch.load = original


def load_teacher_and_clone(yolov5_root, weights, device):
    yolov5_root = Path(yolov5_root).resolve()
    expected = yolov5_root / "models" / "experimental.py"
    if not expected.is_file():
        raise FileNotFoundError(f"Invalid YOLOv5 root: {yolov5_root}")
    if str(yolov5_root) not in sys.path:
        sys.path.insert(0, str(yolov5_root))

    import models.experimental as experimental_module
    imported_path = Path(experimental_module.__file__).resolve()
    if yolov5_root not in imported_path.parents:
        raise RuntimeError(
            f"Imported YOLO 'models' from {imported_path}, not {yolov5_root}. "
            "Restart the Python process to clear a cached top-level models package."
        )
    attempt_load = experimental_module.attempt_load

    with trusted_torch_load_compat():
        teacher = attempt_load(str(weights), device=device, fuse=False).to(device).eval()

    model_seq = teacher.model
    if len(model_seq) <= FRONTEND_LAST_LAYER:
        raise ValueError("YOLO model does not expose layers 0..4")

    frontend_layers = list(model_seq.children())[: FRONTEND_LAST_LAYER + 1]
    # The first five layers of YOLOv5s v7.0 consume only the immediately
    # preceding tensor (f == -1), so nn.Sequential is exactly valid here.
    bad_routes = [
        (idx, getattr(layer, "f", -1))
        for idx, layer in enumerate(frontend_layers)
        if getattr(layer, "f", -1) != -1
    ]
    if bad_routes:
        raise ValueError(
            "Selected YOLO front-end is not purely sequential; unsupported routes: "
            + str(bad_routes)
        )

    teacher_front = nn.Sequential(*frontend_layers).to(device)
    teacher_front.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in teacher_front.parameters():
        p.requires_grad_(False)

    clone = copy.deepcopy(teacher_front).to(device)
    for p in clone.parameters():
        p.requires_grad_(True)
    freeze_batchnorm_running_stats(clone)
    return teacher, teacher_front, clone


def freeze_batchnorm_running_stats(module: nn.Module):
    """Keep pretrained BN running statistics stable for tiny codec batches.

    Affine gamma/beta remain trainable. This prevents small-batch BN statistics
    from drifting while respecting the paper's trainable cloned front-end.
    """
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()


@torch.no_grad()
def extract_teacher_feature(teacher_front: nn.Module, image: torch.Tensor):
    return teacher_front(image).detach()
