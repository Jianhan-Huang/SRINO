from math import exp, pi
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian(window_size: int, sigma: float) -> torch.Tensor:
    gauss = torch.tensor(
        [exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)],
        dtype=torch.float32,
    )
    return gauss / gauss.sum()


def _create_window(window_size: int, channel: int, sigma: float = 1.5) -> torch.Tensor:
    window_1d = _gaussian(window_size, sigma).unsqueeze(1)
    window_2d = window_1d.mm(window_1d.t()).float().unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channel, 1, window_size, window_size).contiguous()


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


class SSIMLoss(nn.Module):
    def __init__(self, win_size=11, win_sigma=1.5, size_average=True, channel=3):
        super().__init__()
        self.window_size = win_size
        self.size_average = size_average
        self.channel = channel
        self.win_sigma = win_sigma
        self.register_buffer("window", _create_window(win_size, channel, win_sigma), persistent=False)

    def forward(self, img1, img2):
        _, channel, _, _ = img1.size()
        if channel != self.channel or self.window.dtype != img1.dtype or self.window.device != img1.device:
            self.window = _create_window(self.window_size, channel, self.win_sigma).to(
                device=img1.device,
                dtype=img1.dtype,
            )
            self.channel = channel
        return 1 - _ssim(img1, img2, self.window, self.window_size, channel, self.size_average)


class SAMLoss(nn.Module):
    def forward(self, img1, img2):
        if img1.shape != img2.shape:
            raise ValueError("Input images must have the same dimensions.")
        if img1.ndim != 4 or img1.shape[1] <= 1:
            raise ValueError("Input dimension should be BxCxHxW and n_channels should be greater than 1.")

        img1 = img1.to(torch.float64)
        img2 = img2.to(torch.float64)
        inner_product = (img1 * img2).sum(dim=1)
        norm1 = torch.sqrt((img1**2).sum(dim=1))
        norm2 = torch.sqrt((img2**2).sum(dim=1))
        eps = torch.finfo(torch.float64).eps
        cos_theta = inner_product / (norm1 * norm2 + eps)
        cos_theta = torch.clamp(cos_theta, min=0, max=1)
        return (1 - cos_theta).mean()


class FreqLoss(nn.Module):
    def forward(self, img1, img2):
        fft_img1 = torch.fft.rfft2(img1, dim=(-2, -1), norm="ortho")
        fft_img2 = torch.fft.rfft2(img2, dim=(-2, -1), norm="ortho")
        loss_amp = F.l1_loss(fft_img1.abs(), fft_img2.abs())
        loss_phase = F.l1_loss(
            self._phase_normalize(fft_img1.angle()),
            self._phase_normalize(fft_img2.angle()),
        )
        return 0.5 * loss_amp + 0.5 * loss_phase

    @staticmethod
    def _phase_normalize(phase):
        return torch.clamp((phase + pi) / (2 * pi), min=0, max=1)


class LossWrapper(nn.Module):
    def __init__(self, weighted_ratio=(1.0, 1.0), **losses):
        super().__init__()
        if len(weighted_ratio) != len(losses):
            raise ValueError("weighted_ratio length must match losses length.")
        self.names = list(losses.keys())
        self.weighted_ratio = weighted_ratio
        for name, loss in losses.items():
            setattr(self, name, loss)

    def forward(self, pred, gt):
        loss = 0.0
        for i, name in enumerate(self.names):
            loss = loss + getattr(self, name)(pred, gt) * self.weighted_ratio[i]
        return loss


class HistLayer(nn.Module):
    def __init__(self, in_channels, num_bins=64):
        super().__init__()
        bin_edges = np.linspace(-0.05, 1.05, num_bins + 1)
        centers = bin_edges[:-1] + (bin_edges[1] - bin_edges[0]) / 2
        width = (bin_edges[1] - bin_edges[0]) / 2

        self.bin_centers_conv = nn.Conv2d(in_channels, num_bins * in_channels, 1, groups=in_channels)
        self.bin_widths_conv = nn.Conv2d(
            num_bins * in_channels,
            num_bins * in_channels,
            1,
            groups=num_bins * in_channels,
        )
        self.threshold = nn.Threshold(1, 0)

        with torch.no_grad():
            self.bin_centers_conv.weight.fill_(1)
            self.bin_centers_conv.bias.copy_(-torch.tensor(centers, dtype=torch.float32))
            self.bin_widths_conv.weight.fill_(-1)
            self.bin_widths_conv.bias.fill_(width)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, input_image):
        hist = self.bin_centers_conv(input_image).abs()
        hist = self.bin_widths_conv(hist)
        hist = torch.pow(torch.full_like(hist, 1.01), hist)
        hist = self.threshold(hist)
        hist = F.avg_pool2d(hist, kernel_size=hist.shape[-2:])
        return torch.flatten(hist, 1)


def _emd_loss(hist1, hist2):
    return (torch.cumsum(hist1, dim=1) - torch.cumsum(hist2, dim=1)).abs().sum(1).mean()


class HistogramLoss(nn.Module):
    def __init__(self, loss_fn: Callable = _emd_loss, num_bins: int = 64):
        super().__init__()
        self.histlayer = HistLayer(in_channels=1, num_bins=num_bins)
        self.loss_fn = loss_fn

    def _extract_hist(self, image) -> list[torch.Tensor]:
        return [self.histlayer(image[:, ch : ch + 1]) for ch in range(image.shape[1])]

    def forward(self, input, reference):
        hists_input = self._extract_hist(input)
        hists_reference = self._extract_hist(reference)
        loss = input.new_tensor(0.0)
        for hist_input, hist_reference in zip(hists_input, hists_reference):
            loss = loss + self.loss_fn(hist_input, hist_reference)
        return loss / max(len(hists_input), 1)


class BetaNLLLoss(nn.Module):
    def forward(self, target, mean, variance, beta):
        variance = F.softplus(variance).clamp_min(1e-6)
        loss = 0.5 * ((target - mean) ** 2 / variance + variance.log())
        if beta > 0:
            loss = loss * variance.detach() ** beta
        return loss.mean()


class HybridL1SSIM(nn.Module):
    def __init__(self, channel=31, weighted_r=(1.0, 0.1)):
        super().__init__()
        self.loss = LossWrapper(weighted_r, l1=nn.L1Loss(), ssim=SSIMLoss(channel=channel))

    def forward(self, pred, gt):
        return self.loss(pred, gt)


class HybridL1SSIMSAM(nn.Module):
    def __init__(self, channel=8, weighted_r=(1.0, 0.1, 0.1)):
        super().__init__()
        self.loss = LossWrapper(weighted_r, l1=nn.L1Loss(), ssim=SSIMLoss(channel=channel), sam=SAMLoss())
        self.histloss = HistogramLoss(num_bins=64)

    def forward(self, pred, gt):
        return self.loss(pred, gt) + 0.1 * self.histloss(pred, gt)


class HybridL1Frequency(nn.Module):
    def __init__(self, weighted_r=(1.0, 0.1)):
        super().__init__()
        self.loss = LossWrapper(weighted_r, l1=nn.L1Loss(), freq=FreqLoss())

    def forward(self, pred, gt):
        return self.loss(pred, gt)
