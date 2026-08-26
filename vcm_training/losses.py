import torch
import torch.nn.functional as F


def feature_mse(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if reconstructed.shape != target.shape:
        raise ValueError(
            f"Feature shapes differ: reconstructed={tuple(reconstructed.shape)} "
            f"target={tuple(target.shape)}"
        )
    return F.mse_loss(reconstructed, target)


def feature_cosine_similarity(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean sample-wise cosine similarity, used only as an accuracy-like proxy.

    This is NOT mAP and is not part of the paper loss. It is logged because the
    unlabeled Vimeo training set does not provide detection labels.
    """
    if reconstructed.shape != target.shape:
        raise ValueError("Feature shapes must match")
    a = reconstructed.flatten(1)
    b = target.flatten(1)
    return F.cosine_similarity(a, b, dim=1, eps=1e-8).mean()


def machine_rd_loss(rates, distortions, lambda_task: float, distortion_weights=None):
    if not rates or len(rates) != len(distortions):
        raise ValueError("rates/distortions must have the same non-zero length")
    if distortion_weights is None:
        distortion_weights = (1.0,) * len(rates)
    if len(distortion_weights) != len(rates):
        raise ValueError("distortion_weights length must match rates")
    per_frame = [
        rate + float(lambda_task) * float(weight) * distortion
        for rate, distortion, weight in zip(rates, distortions, distortion_weights)
    ]
    return torch.stack(per_frame).mean()
