"""Differentiable training paths for upstream DCVC-RT commit 819c219.

The released DCVC-RT repository primarily exposes entropy-coded inference.
This module adds the minimal STE/rate-estimation forwards required to fine-tune
DMC end-to-end for the machine-feature objective, without modifying the
upstream source tree.

Important: vcm_training.upstream.force_pytorch_training_paths() disables the
upstream inference-only CUDA proxies before these forwards are used. The custom
proxies in upstream commit 819c219 are not training-safe.
"""
import contextlib
import math
from types import MethodType

import torch


def quantize_ste(x):
    return x + (torch.round(x) - x).detach()


def _autocast_off(tensor):
    if tensor.device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


def gaussian_bits(values, scales, mask):
    """Float32 entropy estimate even when the surrounding forward uses AMP.

    CDF differences can be much smaller than fp16's subnormal range. Computing
    log-probabilities in fp16 can therefore create zeros/inf and destabilize
    training. Gradients still flow through the float() casts.
    """
    with _autocast_off(values):
        values_f = values.float()
        scales_f = scales.float().clamp(0.11, 16.0)
        mask_f = mask.float()
        denominator = scales_f * math.sqrt(2.0)
        upper = 0.5 * (1.0 + torch.erf((values_f + 0.5) / denominator))
        lower = 0.5 * (1.0 + torch.erf((values_f - 0.5) / denominator))
        return (-torch.log2((upper - lower).clamp_min(1e-9)) * mask_f).sum()


def quantize_z_and_bits(model, z, qp):
    z_hat = quantize_ste(z)
    # Keep probability estimation in fp32 under AMP for the same reason as
    # gaussian_bits(). The quantized latent itself stays in the model dtype.
    with _autocast_off(z):
        z_f = z.float()
        index = torch.full((z.shape[0],), int(qp), dtype=torch.long, device=z.device)
        upper = model.bit_estimator_z(z_f + 0.5, index)
        lower = model.bit_estimator_z(z_f - 0.5, index)
        bits = -torch.log2((upper - lower).clamp_min(1e-9)).sum()
    return z_hat, bits


def forward_prior_train_2x(model, y, common_params, spatial_prior):
    q_dec, scales, means = common_params.chunk(3, 1)
    q_dec = q_dec.clamp_min(0.5)
    y = y / q_dec
    b, c, h, w = y.shape
    masks = model.get_mask_2x(b, c, h, w, y.dtype, y.device)
    y_hat = 0
    bits = 0
    for idx, mask in enumerate(masks):
        residual = (y - means) * mask
        bits = bits + gaussian_bits(residual, scales, mask)
        current = (quantize_ste(residual) + means) * mask
        y_hat = y_hat + current
        if idx == 0:
            scales, means = spatial_prior(torch.cat((y_hat, common_params), 1)).chunk(2, 1)
    return y_hat * q_dec, bits


def forward_prior_train_4x(model, y, common_params, reduction, adaptor1, adaptor2, adaptor3, spatial_prior):
    q_enc, q_dec, scales, means = model.separate_prior(common_params, False)
    reduced = reduction(common_params)
    y = y * q_enc
    b, c, h, w = y.shape
    masks = model.get_mask_4x(b, c, h, w, y.dtype, y.device)
    adaptors = (adaptor1, adaptor2, adaptor3)
    y_hat = 0
    bits = 0
    for idx, mask in enumerate(masks):
        residual = (y - means) * mask
        bits = bits + gaussian_bits(residual, scales, mask)
        y_hat = y_hat + (quantize_ste(residual) + means) * mask
        if idx < 3:
            params = torch.cat((y_hat, reduced), 1)
            scales, means = spatial_prior(adaptors[idx](params)).chunk(2, 1)
    return y_hat * q_dec, bits


def _reconstruct_prior_4x_no_rate(model, y, common_params, reduction, adaptor1, adaptor2, adaptor3, spatial_prior):
    """Quantized reconstruction path for the frozen DMCI reference.

    No entropy-rate term is needed because DMCI is frozen and the I/reference
    frame is not part of the machine loss. Avoiding CDF calculations saves a
    noticeable amount of work every training batch while preserving the same
    rounded forward values (force_zero_thres is not used during training).
    """
    q_enc, q_dec, scales, means = model.separate_prior(common_params, False)
    reduced = reduction(common_params)
    y = y * q_enc
    b, c, h, w = y.shape
    masks = model.get_mask_4x(b, c, h, w, y.dtype, y.device)
    adaptors = (adaptor1, adaptor2, adaptor3)
    y_hat = 0
    for idx, mask in enumerate(masks):
        residual = (y - means) * mask
        # Actual DCVC entropy symbols are int8; clamp the frozen reference path
        # to the same representable interval. No gradient is required here.
        quantized = torch.round(residual).clamp(-128.0, 127.0)
        y_hat = y_hat + (quantized + means) * mask
        if idx < 3:
            params = torch.cat((y_hat, reduced), 1)
            scales, means = spatial_prior(adaptors[idx](params)).chunk(2, 1)
    return y_hat * q_dec


def dmc_forward_train(self, x, qp):
    q_encoder = self.q_encoder[qp:qp + 1]
    q_decoder = self.q_decoder[qp:qp + 1]
    q_feature = self.q_feature[qp:qp + 1]
    q_recon = self.q_recon[qp:qp + 1]

    feature = self.apply_feature_adaptor()
    ctx, ctx_t = self.feature_extractor(feature, q_feature)
    y = self.encoder(x, ctx, q_encoder)
    z = self.hyper_encoder(self.pad_for_y(y))
    z_hat, z_bits = quantize_z_and_bits(self, z, qp)
    params = self.res_prior_param_decoder(z_hat, ctx_t)
    y_hat, y_bits = forward_prior_train_2x(self, y, params, self.y_spatial_prior)
    feature = self.decoder(y_hat, ctx, q_decoder)
    x_hat = self.recon_generation_net(feature, q_recon).clamp(0, 1)

    # Crucial: keep the feature tensor attached to the graph so gradients from
    # later P-frames propagate through the temporal reference within the clip.
    self.add_ref_frame(feature, None)
    bpp = (y_bits + z_bits) / (x.shape[0] * x.shape[2] * x.shape[3])
    return x_hat, bpp


def dmci_forward_reconstruction(self, x, qp):
    q_enc = self.q_scale_enc[qp:qp + 1]
    q_dec = self.q_scale_dec[qp:qp + 1]
    y = self.enc(x, q_enc)
    z = self.hyper_enc(self.pad_for_y(y))
    z_hat = torch.round(z).clamp(-128.0, 127.0)
    params = self.y_prior_fusion(self.hyper_dec(z_hat))
    params = params[:, :, : y.shape[2], : y.shape[3]].contiguous()
    y_hat = _reconstruct_prior_4x_no_rate(
        self, y, params, self.y_spatial_prior_reduction,
        self.y_spatial_prior_adaptor_1, self.y_spatial_prior_adaptor_2,
        self.y_spatial_prior_adaptor_3, self.y_spatial_prior,
    )
    return self.dec(y_hat, q_dec).clamp(0, 1)


def install_training_extensions(image_model, video_model):
    image_model.forward_reconstruction = MethodType(dmci_forward_reconstruction, image_model)
    video_model.forward_train = MethodType(dmc_forward_train, video_model)
    return image_model, video_model
