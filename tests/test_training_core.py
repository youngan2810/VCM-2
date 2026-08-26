import math
import sys
import types
from pathlib import Path

import torch

from vcm_training.early_stopping import EarlyStopper
from vcm_training.losses import feature_cosine_similarity, feature_mse, machine_rd_loss
from vcm_training.rate_control import (
    LambdaSchedule,
    hierarchical_distortion_weights,
    hierarchical_qps,
    schedule_self_check,
)
from vcm_training.training_extensions import gaussian_bits
from vcm_training.upstream import force_pytorch_training_paths


def test_default_lambda_landmarks():
    s = LambdaSchedule(1.0, 64.0)
    schedule_self_check(s)
    assert math.isclose(s(0), 1.0)
    assert math.isclose(s(21), 4.0)
    assert math.isclose(s(42), 16.0)
    assert math.isclose(s(63), 64.0)


def test_feature_objective():
    target = torch.tensor([[1.0, 0.0]])
    rec = torch.tensor([[1.0, 0.0]])
    assert feature_mse(rec, target).item() == 0.0
    assert math.isclose(feature_cosine_similarity(rec, target).item(), 1.0)
    loss = machine_rd_loss([torch.tensor(0.25)], [torch.tensor(2.0)], 4.0, [0.5])
    assert math.isclose(loss.item(), 4.25)


def test_five_frame_weights():
    assert hierarchical_distortion_weights(5) == (0.5, 1.2, 0.5, 0.9, 0.5)


def test_hierarchical_qp_sequence():
    class FakeVideo:
        qp_shift = (0, 8, 4)

        def shift_qp(self, qp, idx):
            return qp + self.qp_shift[idx]

    assert hierarchical_qps(FakeVideo(), 20, 5) == (28, 20, 24, 20, 24)


def test_plateau_early_stop():
    e = EarlyStopper(min_epochs=3, patience=2, min_delta_rel=0.0)
    improved, stopped, _ = e.update(1, 1.0, 1.0)
    assert improved and not stopped
    assert not e.update(2, 0.9, 1.0)[1]
    improved, stopped, reason = e.update(3, 0.8, 1.0)
    assert not improved and stopped and reason == "validation_plateau"


def test_overfit_early_stop():
    e = EarlyStopper(
        min_epochs=3,
        patience=10,
        min_delta_rel=0.0,
        overfit_patience=2,
        overfit_val_rel=0.01,
        overfit_train_rel=0.01,
    )
    e.update(1, 1.0, 1.0)
    assert not e.update(2, 0.95, 1.02)[1]
    _, stopped, reason = e.update(3, 0.90, 1.03)
    assert stopped and reason == "overfit_divergence"


def test_entropy_bits_stay_finite_for_fp16_inputs():
    # This specifically protects the --amp path: 1e-9 cannot be represented in
    # fp16, so the probability/CDF calculation must be promoted to fp32.
    values = torch.tensor([[[[20.0]]]], dtype=torch.float16, requires_grad=True)
    scales = torch.tensor([[[[0.11]]]], dtype=torch.float16, requires_grad=True)
    mask = torch.ones_like(values)
    bits = gaussian_bits(values, scales, mask)
    assert bits.dtype == torch.float32
    assert torch.isfinite(bits)
    bits.backward()
    assert values.grad is not None


def test_force_pytorch_training_paths_disables_all_copied_flags(tmp_path, monkeypatch):
    root = tmp_path / "DCVC-RT"
    module_specs = {
        "src.layers.cuda_inference": root / "src/layers/cuda_inference.py",
        "src.layers.layers": root / "src/layers/layers.py",
        "src.models.image_model": root / "src/models/image_model.py",
        "src.models.video_model": root / "src/models/video_model.py",
    }
    for parent in ("src", "src.layers", "src.models"):
        module = types.ModuleType(parent)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, parent, module)
    for name, filename in module_specs.items():
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text("# fake\n")
        module = types.ModuleType(name)
        module.__file__ = str(filename)
        module.CUSTOMIZED_CUDA_INFERENCE = True
        monkeypatch.setitem(sys.modules, name, module)

    assert force_pytorch_training_paths(root)
    for name in module_specs:
        assert sys.modules[name].CUSTOMIZED_CUDA_INFERENCE is False


def test_checkpoint_contains_grad_scaler_and_roundtrips(tmp_path):
    from vcm_training.checkpoints import (
        CHECKPOINT_SCHEMA, atomic_torch_save, build_checkpoint, load_resume,
    )

    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.video_model = torch.nn.Linear(2, 2)
            self.cloned_frontend = torch.nn.Linear(2, 2)

    class FakeScaler:
        def __init__(self, state):
            self.state = dict(state)

        def state_dict(self):
            return dict(self.state)

        def load_state_dict(self, state):
            self.state = dict(state)

    cfg = {
        "lambda_min": 1.0, "lambda_max": 64.0, "p_frames": 5,
        "crop_size": 256, "batch_size": 4, "qp_min": 0, "qp_max": 63,
        "freeze_bn_stats": True, "learning_rate": 1e-6, "weight_decay": 0.0,
        "grad_clip": 1.0, "amp": True, "seed": 1, "val_qps": [0, 21, 42, 63],
        "max_val_sequences": 128, "min_epochs": 10, "patience": 5,
        "min_delta_rel": 0.002, "overfit_patience": 3, "overfit_val_rel": 0.02,
        "overfit_train_rel": 0.002, "validation_list": "sep_testlist.txt",
        "dcvc_rt_root": "dcvc", "yolov5_root": "yolo",
        "image_ckpt": "i.pth", "yolo_weights": "y.pt",
    }
    system = Holder()
    optimizer = torch.optim.Adam(system.parameters(), lr=1e-6)
    scaler = FakeScaler({"scale": 1024.0})
    payload = build_checkpoint(
        1, system, optimizer, scaler, [], {}, 5, [], cfg
    )
    assert payload["schema_version"] == CHECKPOINT_SCHEMA
    path = tmp_path / "resume.pth.tar"
    atomic_torch_save(payload, path)

    restored = Holder()
    restored_opt = torch.optim.Adam(restored.parameters(), lr=1e-6)
    restored_scaler = FakeScaler({"scale": 1.0})
    load_resume(path, restored, restored_opt, restored_scaler, cfg)
    assert restored_scaler.state == {"scale": 1024.0}
