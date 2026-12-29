"""AFG-WNet () and the Paper I design scaled to 256 bits.

Notation (manuscript Section 3.1). x in [0,1]^{3xHxW}, H = W = 256, message m in {0,1}^K, K = 256.
A0/S0: fixed three-level CDF 9/7 lifting analysis/synthesis (Paper I's transform without learned operators).
Level l in {1,2,3} has detail sub-bands D_l = (LH_l, HL_l, HH_l) of size H/2^l (9 channels for RGB); the deepest
level also has LL_3 (12 channels in total).

Encoder variants (``mode``):
  p1         Paper I design: residual predicted for the deepest level only, spatial strength map alpha(x).
  afg        AFG-WNet: residual predicted for every level, scaled per sub-band and location by a learned
             perceptual mask J_l (JND), and per level by a learned payload allocation g_l.
  afg_nojnd  ablation: AFG-WNet without the JND mask (J_l = 1).
  afg23      AFG-WNet with the payload restricted to levels 2 and 3 (finest level excluded).
  afgj       AFG-WNet with a JPEG-aware perceptual mask (the texture/luminance prior is weighted by the JPEG
             survival of the cover's sub-band energy, which is also an input of the mask network) and sub-band-wise
             payload allocation: one learned gain per (level, orientation) group (LL3, LH_l, HL_l, HH_l).
  afg_noalloc ablation: AFG-WNet restricted to the deepest level (no multi-scale allocation), with the JND mask.

Decoder: learned lifting analysis A_theta (Paper I, initialised at A0); ``multiscale=True`` reads every level
through per-level stems that bring all levels to the deepest resolution, otherwise only the deepest level
(Paper I). The residual is projected onto the target PSNR during training and at evaluation (Paper I, Eq. 2).
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transforms import LiftingWavelet, n_params

MODES = ("p1", "afg", "afg_nojnd", "afg_noalloc", "afg23", "afgj")


def cbr(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class MessageMap(nn.Module):
    """K bits -> 16 x 16 map -> nearest upsampling to the band size -> conv features (MBRS-type processor)."""

    def __init__(self, bits: int, ch: int = 16):
        super().__init__()
        self.fc = nn.Linear(bits, 16 * 16)
        self.ch = ch
        self.conv = cbr(1, ch)

    def forward(self, m: torch.Tensor, size: int) -> torch.Tensor:
        z = self.fc(m * 2 - 1).view(-1, 1, 16, 16)
        f = size // 16
        z = z.repeat_interleave(f, dim=2).repeat_interleave(f, dim=3)
        return self.conv(z)


class Attention(nn.Module):
    """Paper I spatial strength map alpha(x) in (0, 1)."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(cbr(3, hidden), cbr(hidden, hidden), nn.Conv2d(hidden, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x * 2 - 1))


def local_activity(b: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Local standard deviation of each sub-band channel (k x k window, reflect padding)."""
    p = k // 2
    bp = F.pad(b, (p, p, p, p), mode="reflect")
    mu = F.avg_pool2d(bp, k, stride=1)
    mu2 = F.avg_pool2d(bp * bp, k, stride=1)
    return (mu2 - mu * mu).clamp_min(0).sqrt()


def cover_jpeg(x: torch.Tensor, q: int = 50) -> torch.Tensor:
    """Real JPEG of the cover (no gradient): nvJPEG on the GPU, libjpeg on the CPU."""
    with torch.no_grad():
        if x.is_cuda:
            try:
                from torchvision.io import decode_jpeg, encode_jpeg
                u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8)
                enc = [e.cpu() for e in encode_jpeg(list(u8), quality=q)]  # decode_jpeg needs CPU byte tensors
                return torch.stack(decode_jpeg(enc, device=x.device)).float() / 255
            except Exception:  # noqa: BLE001
                pass
        from .attacks import jpeg
        return jpeg(x.cpu(), q).to(x.device)


def survival(b: torch.Tensor, bj: torch.Tensor, k: int = 3) -> torch.Tensor:
    """JPEG survival map S in [0, 1] (Eq. 4b): fraction of local sub-band energy of the cover that remains after
    JPEG at quality 50, s = 1 - |b - b_jpeg|^2 / (|b|^2 + eps), smoothed over k x k."""
    p = k // 2
    num = F.avg_pool2d(F.pad((b - bj) ** 2, (p, p, p, p), mode="reflect"), k, stride=1)
    den = F.avg_pool2d(F.pad(b ** 2, (p, p, p, p), mode="reflect"), k, stride=1)
    return (1 - num / (den + 1e-4)).clamp(0, 1)


class JNDMask(nn.Module):
    """Learned sub-band perceptual mask J_l (Eq. 4).

    Classical prior J0: texture masking by local sub-band activity and luminance masking by the local
    luminance of the approximation (Watson-type form), normalised to unit mean per image and channel:
        J0 = (eps + act)^{0.6} * (0.5 + |lum - 0.5|)^{0.65}.
    A small network predicts a multiplicative correction c in (0, 2) initialised at 1, so J = J0 * c starts at
    the classical model and is learned end to end with the watermarking objective."""

    def __init__(self, channels: int, hidden: int = 32, jpeg_aware: bool = False):
        super().__init__()
        self.jpeg_aware = jpeg_aware
        cin = (3 if jpeg_aware else 2) * channels + 1
        self.net = nn.Sequential(nn.Conv2d(cin, hidden, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(hidden, channels, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def prior(bands: torch.Tensor, lum: torch.Tensor) -> torch.Tensor:
        act = local_activity(bands)
        j0 = (1e-3 + act).pow(0.6) * (0.5 + (lum - 0.5).abs()).pow(0.65)
        return j0 / j0.mean(dim=(2, 3), keepdim=True).clamp_min(1e-8)

    def forward(self, bands: torch.Tensor, lum: torch.Tensor, surv: torch.Tensor = None):
        j0 = self.prior(bands.detach(), lum)
        feats = [bands, j0, lum]
        if self.jpeg_aware:  # JPEG-aware prior: texture/luminance masking weighted by JPEG survival (Eq. 4c)
            j0 = j0 * (0.25 + surv)
            j0 = j0 / j0.mean(dim=(2, 3), keepdim=True).clamp_min(1e-8)
            feats = [bands, j0, surv, lum]
        c = 2.0 * torch.sigmoid(self.net(torch.cat(feats, dim=1)))
        return j0 * c, j0


class Encoder(nn.Module):
    def __init__(self, mode: str, bits: int, levels: int = 3, hidden: int = 64):
        super().__init__()
        assert mode in MODES, mode
        self.mode, self.levels = mode, levels
        self.t = LiftingWavelet(levels, "cdf97", learned=False)  # fixed A0 / S0
        self.msg = MessageMap(bits)
        # levels that carry payload (1-based); the deepest level always does
        if mode in ("p1", "afg_noalloc"):
            self.active = [levels]
        elif mode == "afg23":  # payload in levels 2..L only (finest level excluded)
            self.active = list(range(2, levels + 1))
        else:
            self.active = list(range(1, levels + 1))
        self.body = nn.ModuleDict()
        self.out = nn.ModuleDict()
        self.jnd = nn.ModuleDict()
        for l in self.active:
            c = 12 if l == levels else 9
            self.body[str(l)] = nn.Sequential(cbr(c + 16, hidden), cbr(hidden, hidden), cbr(hidden, hidden))
            self.out[str(l)] = nn.Conv2d(hidden, c, 1)
            if mode in ("afg", "afg_noalloc", "afg23", "afgj"):
                self.jnd[str(l)] = JNDMask(c, jpeg_aware=mode == "afgj")
        # payload allocation logits a_l (Eq. 5); uniform at initialisation
        self.groups = [4 if l == levels else 3 for l in self.active] if mode == "afgj" else [1] * len(self.active)
        self.alloc = (nn.Parameter(torch.zeros(sum(self.groups))) if mode in ("afg", "afg_nojnd", "afg23", "afgj")
                      else None)
        self.att = Attention() if mode == "p1" else None

    def allocation(self) -> torch.Tensor:
        if self.alloc is None:
            return torch.ones(len(self.active))
        return torch.softmax(self.alloc, 0) * self.alloc.numel()

    def residual(self, x: torch.Tensor, m: torch.Tensor, return_maps: bool = False):
        bands = self.t.analysis(x)
        bands_j = self.t.analysis(cover_jpeg(x)) if self.mode == "afgj" else None
        new = [list(b) for b in bands]
        g = self.allocation().to(x.device)
        maps = {}
        for i, l in enumerate(self.active):
            b = bands[l - 1]
            cur = torch.cat(b if l == self.levels else b[1:], dim=1)
            size = cur.shape[-1]
            delta = self.out[str(l)](self.body[str(l)](torch.cat([cur, self.msg(m, size)], dim=1)))
            if str(l) in self.jnd:
                lum = F.interpolate(x.mean(1, keepdim=True), size=size, mode="area")
                surv = None
                if bands_j is not None:
                    bj = bands_j[l - 1]
                    surv = survival(cur, torch.cat(bj if l == self.levels else bj[1:], dim=1))
                j, j0 = self.jnd[str(l)](cur, lum, surv)
                delta = delta * j
                if return_maps:
                    maps[l] = (j.detach(), j0.detach())
            k0 = sum(self.groups[:i])
            gi = g[k0:k0 + self.groups[i]]
            delta = delta * (gi.repeat_interleave(3).view(1, -1, 1, 1) if self.groups[i] > 1 else gi)
            parts = (cur + delta).chunk(4 if l == self.levels else 3, dim=1)
            if l == self.levels:
                new[l - 1] = list(parts)
            else:
                new[l - 1][1:] = list(parts)
        r = self.t.synthesis([tuple(b) for b in new]) - x
        if self.att is not None:
            r = self.att(x) * r
        return (r, maps) if return_maps else r


class Decoder(nn.Module):
    def __init__(self, bits: int, levels: int = 3, multiscale: bool = False, hidden: int = 64,
                 lift_hidden: int = 16):
        super().__init__()
        self.levels, self.multiscale = levels, multiscale
        self.t = LiftingWavelet(levels, "cdf97", learned=True, hidden=lift_hidden)  # A_theta, init at A0
        if multiscale:
            self.stems = nn.ModuleList()
            for l in range(1, levels + 1):
                c = 12 if l == levels else 9
                down = [cbr(hidden // 2, hidden // 2, stride=2) for _ in range(levels - l)]
                self.stems.append(nn.Sequential(cbr(c, hidden // 2), *down))
            cin = hidden // 2 * levels
        else:
            cin = 12
        self.body = nn.Sequential(cbr(cin, hidden), cbr(hidden, hidden), cbr(hidden, hidden), cbr(hidden, hidden),
                                  nn.Conv2d(hidden, 4, 3, padding=1))
        self.fc = nn.Linear(4 * 16 * 16, bits)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        bands = self.t.analysis(y * 2 - 1)
        deep = torch.cat(bands[-1], dim=1)
        if self.multiscale:
            feats = []
            for l, stem in enumerate(self.stems, start=1):
                b = bands[l - 1]
                feats.append(stem(torch.cat(b if l == self.levels else b[1:], dim=1)))
            h = torch.cat(feats, dim=1)
        else:
            h = deep
        h = self.body(h)
        h = F.adaptive_avg_pool2d(h, 16)
        return self.fc(h.flatten(1))


# Convolution widths chosen so that every variant has approximately the parameter count of AFG-WNet
# (capacity-matched comparison; counts are reported in the results).
WIDTH = {"afg": 64, "afg_nojnd": 68, "p1": 102, "afg_noalloc": 101, "afg23": 73, "afgj": 64}


class WMNet(nn.Module):
    def __init__(self, mode: str, bits: int = 256, levels: int = 3):
        super().__init__()
        self.mode = mode
        h = WIDTH[mode]
        self.encoder = Encoder(mode, bits, levels, hidden=h)
        self.decoder = Decoder(bits, levels, multiscale=mode in ("afg", "afg_nojnd", "afg23", "afgj"), hidden=h)

    def total_params(self) -> int:
        return n_params(self)


def project_to_psnr(x: torch.Tensor, r: torch.Tensor, target_psnr: float, eps: float = 1e-12) -> torch.Tensor:
    """Paper I Eq. 2: rescale each residual to the MSE of the target PSNR (images in [0, 1])."""
    mse_t = 10.0 ** (-target_psnr / 10.0)
    cur = r.pow(2).mean(dim=(1, 2, 3), keepdim=True)
    return x + r * torch.sqrt(mse_t / (cur + eps))
