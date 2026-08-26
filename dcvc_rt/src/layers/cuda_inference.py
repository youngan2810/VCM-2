"""PyTorch-safe DCVC-RT compatibility layer for training.

The project deliberately disables inference-only fused CUDA proxies during
fine-tuning.  The functions below retain the public API expected by the
released DCVC-RT Python modules, while the differentiable training path uses
ordinary PyTorch operations.
"""
import torch
import torch.nn.functional as F

CUSTOMIZED_CUDA_INFERENCE = False


def round_and_to_int8(z):
    z_hat = torch.clamp(torch.round(z), -128.0, 127.0)
    return z_hat, z_hat.to(torch.int8)


def replicate_pad(x, padding_b, padding_r):
    if padding_b == 0 and padding_r == 0:
        return x
    return F.pad(x, (0, int(padding_r), 0, int(padding_b)), mode="replicate")


def clamp_reciprocal_with_quant(q_dec, y, min_val):
    q_dec = torch.clamp_min(q_dec, min_val)
    return q_dec, y * torch.reciprocal(q_dec)


def add_and_multiply(y_hat_0, y_hat_1, q_dec):
    return (y_hat_0 + y_hat_1) * q_dec


def process_with_mask(y, scales, means, mask, force_zero_thres=None):
    scales_hat = scales * mask
    means_hat = means * mask
    y_res = (y - means_hat) * mask
    y_q = torch.round(y_res)
    if force_zero_thres is not None:
        y_q = y_q * (scales_hat > force_zero_thres)
    y_q = torch.clamp(y_q, -128.0, 127.0)
    y_hat = y_q + means_hat
    return y_res, y_q, y_hat, scales_hat


def combine_for_reading_2x(x, mask, inplace=False):
    x = x * mask
    x0, x1 = x.chunk(2, 1)
    return x0 + x1


def restore_y_2x(y_q_r, means, mask):
    # Inference-only helper; kept for source/API completeness.
    channel = means.shape[1]
    half = channel // 2
    expanded = torch.cat((y_q_r, y_q_r), dim=1)
    return (expanded + means) * mask


def restore_y_2x_with_cat_after(y_q_r, means, mask, common_params):
    y_hat = restore_y_2x(y_q_r, means, mask)
    return y_hat, torch.cat((y_hat, common_params), dim=1)


def restore_y_4x(y_q_r, means, mask):
    expanded = torch.cat((y_q_r, y_q_r, y_q_r, y_q_r), dim=1)
    return (expanded + means) * mask


def build_index_dec(scales, scale_min, scale_max, log_scale_min, log_step_recip, force_zero_thres=None):
    scales = scales.reshape(-1).clamp(scale_min, scale_max)
    idx = ((torch.log(scales) - log_scale_min) * log_step_recip).round().clamp(0, 127).to(torch.int32)
    skip = None
    if force_zero_thres is not None:
        skip = scales > force_zero_thres
    return idx, skip


def build_index_enc(symbols, scales, scale_min, scale_max, log_scale_min, log_step_recip, force_zero_thres=None):
    # Real entropy coding is not used in training. This exists only to preserve
    # the released module API if somebody imports it.
    return symbols.to(torch.int16)


def bias_quant(x, bias, quant_step):
    return (x + bias.view(1, -1, 1, 1)) * quant_step


def bias_pixel_shuffle_8(x, bias):
    x = x + bias.view(1, -1, 1, 1)
    return F.pixel_shuffle(x, 8).clamp(0.0, 1.0)
