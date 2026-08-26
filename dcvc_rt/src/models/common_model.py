# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""DCVC-RT common model primitives required for differentiable training."""
import math
import torch
import torch.nn.functional as F
from torch import nn

from ..layers.cuda_inference import replicate_pad
from .entropy_models import BitEstimator, GaussianEncoder


class CompressionModel(nn.Module):
    def __init__(self, z_channel, extra_qp=0):
        super().__init__()
        self.z_channel = z_channel
        self.entropy_coder = None
        self.bit_estimator_z = BitEstimator(64 + extra_qp, z_channel)
        self.gaussian_encoder = GaussianEncoder()
        self.masks = {}
        self.cuda_streams = {}

    @staticmethod
    def get_qp_num():
        return 64

    @staticmethod
    def get_padding_size(height, width, p=64):
        new_h = (height + p - 1) // p * p
        new_w = (width + p - 1) // p * p
        return new_w - width, new_h - height

    @staticmethod
    def get_downsampled_shape(height, width, p):
        new_h = (height + p - 1) // p * p
        new_w = (width + p - 1) // p * p
        return int(new_h / p + 0.5), int(new_w / p + 0.5)

    def pad_for_y(self, y):
        _, _, h, w = y.size()
        padding_r, padding_b = self.get_padding_size(h, w, 4)
        return replicate_pad(y, padding_b, padding_r)

    def separate_prior(self, params, is_video=False):
        if is_video:
            quant_step, scales, means = params.chunk(3, 1)
            quant_step = torch.clamp_min(quant_step, 0.5)
            return 1.0 / quant_step, quant_step, scales, means
        q = params[:, :2, :, :]
        q_enc, q_dec = (torch.sigmoid(q) * 1.5 + 0.5).chunk(2, 1)
        scales, means = params[:, 2:, :, :].chunk(2, 1)
        return q_enc, q_dec, scales, means

    @staticmethod
    def get_one_mask(micro_mask, height, width, dtype, device):
        mask = torch.tensor(micro_mask, dtype=dtype, device=device)
        mask = mask.repeat((height + 1) // 2, (width + 1) // 2)
        return mask[:height, :width][None, None]

    def get_mask_4x(self, batch, channel, height, width, dtype, device):
        key = f"{batch}_{channel}_{width}_{height}_4x"
        with torch.no_grad():
            if key not in self.masks:
                if channel % 4:
                    raise ValueError("4x prior requires channel divisible by 4")
                m = torch.ones((batch, channel // 4, height, width), dtype=dtype, device=device)
                m0 = self.get_one_mask(((1, 0), (0, 0)), height, width, dtype, device)
                m1 = self.get_one_mask(((0, 1), (0, 0)), height, width, dtype, device)
                m2 = self.get_one_mask(((0, 0), (1, 0)), height, width, dtype, device)
                m3 = self.get_one_mask(((0, 0), (0, 1)), height, width, dtype, device)
                self.masks[key] = [
                    torch.cat((m*m0, m*m1, m*m2, m*m3), 1),
                    torch.cat((m*m3, m*m2, m*m1, m*m0), 1),
                    torch.cat((m*m2, m*m3, m*m0, m*m1), 1),
                    torch.cat((m*m1, m*m0, m*m3, m*m2), 1),
                ]
        return self.masks[key]

    def get_mask_2x(self, batch, channel, height, width, dtype, device):
        key = f"{batch}_{channel}_{width}_{height}_2x"
        with torch.no_grad():
            if key not in self.masks:
                if channel % 2:
                    raise ValueError("2x prior requires channel divisible by 2")
                m = torch.ones((batch, channel // 2, height, width), dtype=dtype, device=device)
                m0 = self.get_one_mask(((1, 0), (0, 1)), height, width, dtype, device)
                m1 = self.get_one_mask(((0, 1), (1, 0)), height, width, dtype, device)
                self.masks[key] = [torch.cat((m*m0, m*m1), 1), torch.cat((m*m1, m*m0), 1)]
        return self.masks[key]

    # The following are kept in the bundled source for transparent standalone
    # training. vcm_training.training_extensions uses equivalent FP32-safe
    # implementations under AMP.
    @staticmethod
    def quantize_ste(x):
        return x + (torch.round(x) - x).detach()

    @staticmethod
    def get_gaussian_bits(values, scales, mask):
        values = values.float()
        scales = scales.float().clamp(0.11, 16.0)
        mask = mask.float()
        denominator = scales * math.sqrt(2.0)
        upper = 0.5 * (1.0 + torch.erf((values + 0.5) / denominator))
        lower = 0.5 * (1.0 + torch.erf((values - 0.5) / denominator))
        return (-torch.log2((upper-lower).clamp_min(1e-9)) * mask).sum()

    def quantize_z_and_get_bits(self, z, qp):
        z_hat = self.quantize_ste(z)
        idx = torch.full((z.shape[0],), int(qp), dtype=torch.long, device=z.device)
        zf = z.float()
        upper = self.bit_estimator_z(zf + 0.5, idx)
        lower = self.bit_estimator_z(zf - 0.5, idx)
        return z_hat, -torch.log2((upper-lower).clamp_min(1e-9)).sum()

    def forward_prior_train_2x(self, y, common_params, y_spatial_prior):
        q_dec, scales, means = common_params.chunk(3, 1)
        q_dec = q_dec.clamp_min(0.5)
        y = y / q_dec
        b, c, h, w = y.shape
        masks = self.get_mask_2x(b, c, h, w, y.dtype, y.device)
        y_hat = 0
        bits = 0
        for idx, mask in enumerate(masks):
            residual = (y - means) * mask
            bits = bits + self.get_gaussian_bits(residual, scales, mask)
            y_hat = y_hat + (self.quantize_ste(residual) + means) * mask
            if idx == 0:
                scales, means = y_spatial_prior(torch.cat((y_hat, common_params), 1)).chunk(2, 1)
        return y_hat * q_dec, bits

    def forward_prior_train_4x(self, y, common_params, reduction, adaptor1, adaptor2, adaptor3, spatial_prior):
        q_enc, q_dec, scales, means = self.separate_prior(common_params, False)
        reduced = reduction(common_params)
        y = y * q_enc
        b, c, h, w = y.shape
        masks = self.get_mask_4x(b, c, h, w, y.dtype, y.device)
        adaptors = (adaptor1, adaptor2, adaptor3)
        y_hat = 0
        bits = 0
        for idx, mask in enumerate(masks):
            residual = (y - means) * mask
            bits = bits + self.get_gaussian_bits(residual, scales, mask)
            y_hat = y_hat + (self.quantize_ste(residual) + means) * mask
            if idx < 3:
                params = torch.cat((y_hat, reduced), 1)
                scales, means = spatial_prior(adaptors[idx](params)).chunk(2, 1)
        return y_hat * q_dec, bits
