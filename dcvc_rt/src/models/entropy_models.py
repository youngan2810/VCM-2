"""Training-compatible entropy modules with DCVC-RT checkpoint key layout."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class EntropyCoder:
    """Placeholder for bitstream coding.

    Full entropy coding is not needed by the training path. Checkpoints contain
    no learnable parameters in this class. Evaluation can use the upstream
    Microsoft DCVC repository later without changing the training checkpoint.
    """
    def __init__(self):
        self.encoder = None
        self.decoder = None


class Bitparm(nn.Module):
    def __init__(self, qp_num, channel, final=False):
        super().__init__()
        self.final = final
        self.h = nn.Parameter(torch.nn.init.normal_(
            torch.empty([qp_num, channel, 1, 1]), 0, 0.01))
        self.b = nn.Parameter(torch.nn.init.normal_(
            torch.empty([qp_num, channel, 1, 1]), 0, 0.01))
        if not final:
            self.a = nn.Parameter(torch.nn.init.normal_(
                torch.empty([qp_num, channel, 1, 1]), 0, 0.01))
        else:
            self.a = None

    def forward(self, x, index):
        h = torch.index_select(self.h, 0, index)
        b = torch.index_select(self.b, 0, index)
        x = x * F.softplus(h) + b
        if self.final:
            return x
        a = torch.index_select(self.a, 0, index)
        return x + torch.tanh(x) * torch.tanh(a)


class AEHelper:
    def __init__(self):
        self.entropy_coder = None
        self.cdf_group_index = None
        self._offset = None
        self._quantized_cdf = None
        self._cdf_length = None


class BitEstimator(AEHelper, nn.Module):
    def __init__(self, qp_num, channel):
        nn.Module.__init__(self)
        AEHelper.__init__(self)
        self.f1 = Bitparm(qp_num, channel)
        self.f2 = Bitparm(qp_num, channel)
        self.f3 = Bitparm(qp_num, channel)
        self.f4 = Bitparm(qp_num, channel, True)
        self.qp_num = qp_num
        self.channel = channel

    def forward(self, x, index):
        return self.get_cdf(x, index)

    def get_logits_cdf(self, x, index):
        x = self.f1(x, index)
        x = self.f2(x, index)
        x = self.f3(x, index)
        x = self.f4(x, index)
        return x

    def get_cdf(self, x, index):
        return torch.sigmoid(self.get_logits_cdf(x, index))


class GaussianEncoder:
    """No-parameter compatibility object; rate training is implemented in PyTorch."""
    def __init__(self):
        self.scale_min = 0.11
        self.scale_max = 16.0
        self.scale_level = 128
        self.log_scale_min = math.log(self.scale_min)
        self.log_scale_max = math.log(self.scale_max)
        self.log_scale_step = (self.log_scale_max - self.log_scale_min) / (self.scale_level - 1)
        self.log_step_recip = 1.0 / self.log_scale_step
        self.force_zero_thres = None
