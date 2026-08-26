import torch

YCBCR_WEIGHTS = {"ITU-R_BT.709": (0.2126, 0.7152, 0.0722)}


def rgb2ycbcr(rgb, is_bgr=False):
    if is_bgr:
        b, g, r = rgb.chunk(3, -3)
    else:
        r, g, b = rgb.chunk(3, -3)
    kr, kg, kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    y = kr * r + kg * g + kb * b
    cb = 0.5 * (b - y) / (1 - kb) + 0.5
    cr = 0.5 * (r - y) / (1 - kr) + 0.5
    return torch.cat((y, cb, cr), dim=-3).clamp(0.0, 1.0)


def ycbcr2rgb(ycbcr, is_bgr=False, clamp=True):
    y, cb, cr = ycbcr.chunk(3, -3)
    kr, kg, kb = YCBCR_WEIGHTS["ITU-R_BT.709"]
    r = y + (2 - 2 * kr) * (cr - 0.5)
    b = y + (2 - 2 * kb) * (cb - 0.5)
    g = (y - kr * r - kb * b) / kg
    rgb = torch.cat((b, g, r), dim=-3) if is_bgr else torch.cat((r, g, b), dim=-3)
    return rgb.clamp(0.0, 1.0) if clamp else rgb
