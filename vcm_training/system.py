import torch
from torch import nn

from .losses import feature_cosine_similarity, feature_mse, machine_rd_loss


class MachineBaseSystem(nn.Module):
    """DCVC-RT DMC + trainable YOLOv5 cloned front-end."""

    def __init__(self, video_model, cloned_frontend, ycbcr2rgb):
        super().__init__()
        self.video_model = video_model
        self.cloned_frontend = cloned_frontend
        self._ycbcr2rgb = ycbcr2rgb

    def forward(self, ycbcr_frames, target_features, qps, lambda_task, distortion_weights):
        rates, distortions, similarities = [], [], []
        for idx, qp in enumerate(qps):
            rec_ycbcr, rate = self.video_model.forward_train(ycbcr_frames[:, idx], int(qp))
            rec_rgb = self._ycbcr2rgb(rec_ycbcr.float())
            rec_feature = self.cloned_frontend(rec_rgb)
            target = target_features[:, idx]
            distortions.append(feature_mse(rec_feature, target))
            # Diagnostic only. Detach it so the requested accuracy-like curve
            # does not keep an unnecessary autograd graph for all P-frames.
            with torch.no_grad():
                similarities.append(
                    feature_cosine_similarity(rec_feature.detach(), target.detach())
                )
            rates.append(rate)

        loss = machine_rd_loss(rates, distortions, lambda_task, distortion_weights)
        return {
            "loss": loss,
            "bpp": torch.stack(rates).mean(),
            "feature_mse": torch.stack(distortions).mean(),
            "feature_similarity": torch.stack(similarities).mean(),
        }
