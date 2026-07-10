from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.misc import safe_torch_load


def _set_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    module.requires_grad_(requires_grad)


def _get_grid(shape: tuple[int, int, int], device: torch.device, length: float = 1.0) -> torch.Tensor:
    batch, height, width = shape
    grid_x = torch.linspace(0, length, width, device=device).view(1, 1, width, 1)
    grid_y = torch.linspace(0, length, height, device=device).view(1, height, 1, 1)
    grid_x = grid_x.expand(batch, height, width, 1)
    grid_y = grid_y.expand(batch, height, width, 1)
    return torch.cat((grid_x, grid_y), dim=-1)


def apply_blur_kernel(fused_img: torch.Tensor, blur_kernel: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = fused_img.shape
    kernel_size = blur_kernel.shape[-1]
    padding = kernel_size // 2
    kernel = blur_kernel.repeat_interleave(channels, dim=0)
    fused_img = F.pad(fused_img, (padding,) * 4, mode="reflect")
    fused_img = fused_img.reshape(1, batch * channels, height + 2 * padding, width + 2 * padding)
    output = F.conv2d(fused_img, kernel, groups=batch * channels)
    return output.reshape(batch, channels, height, width)


class M2PNet(nn.Module):
    def __init__(
        self,
        lms_channel: int = 8,
        pan_channel: int = 1,
        hidden_channels: int = 32,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(lms_channel, hidden_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=padding)
        self.conv3 = nn.Conv2d(hidden_channels, pan_channel, kernel_size, padding=padding)

    def forward(self, ms: torch.Tensor) -> torch.Tensor:
        base = ms.mean(dim=1, keepdim=True)
        x = F.relu(self.conv1(ms), inplace=True)
        x = F.relu(self.conv2(x), inplace=True)
        return base + self.conv3(x)


class KENet(nn.Module):
    def __init__(
        self,
        lms_channel: int = 8,
        pan_channel: int = 1,
        inner_channel: int = 64,
        down_size: int = 8,
        kernel_size: int = 11,
    ) -> None:
        super().__init__()
        in_channels = lms_channel + pan_channel
        self.kernel_size = kernel_size
        self.down_size = down_size
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, inner_channel, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2, stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(inner_channel, inner_channel, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2, stride=2),
        )
        self.fc = nn.Sequential(
            nn.Linear(inner_channel * down_size**2, inner_channel // 2),
            nn.GELU(),
            nn.Linear(inner_channel // 2, kernel_size**2),
            nn.Softmax(dim=1),
        )

    def forward(self, lms: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        x = self.conv2(self.conv1(torch.cat((lms, pan), dim=1)))
        height, width = x.shape[-2:]
        if height < self.down_size or width < self.down_size:
            raise ValueError(
                f"KENet feature size {(height, width)} must be at least "
                f"{(self.down_size, self.down_size)}."
            )
        if height % self.down_size != 0 or width % self.down_size != 0:
            raise ValueError(
                f"KENet feature size {(height, width)} must be divisible by "
                f"{(self.down_size, self.down_size)} for deterministic pooling."
            )
        kernel_size = (height // self.down_size, width // self.down_size)
        x = F.avg_pool2d(x, kernel_size=kernel_size, stride=kernel_size)
        x = self.fc(torch.flatten(x, 1))
        return x.view(-1, 1, self.kernel_size, self.kernel_size)


class DepthwiseSeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2 if padding is None else padding
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class ResBlock(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.conv1 = DepthwiseSeparableConv2d(channels, channels)
        self.conv2 = DepthwiseSeparableConv2d(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.gelu(self.conv1(x)))


class AuxiliaryNet(nn.Module):
    def __init__(self, lms_channel: int, pan_channel: int, channels: int = 64) -> None:
        super().__init__()
        self.lms_proj = nn.Conv2d(lms_channel, channels, 3, padding=1, bias=False)
        self.pan_proj = nn.Conv2d(pan_channel, channels, 3, padding=1, bias=False)
        self.spatial_residual_proj = nn.Conv2d(pan_channel, channels, 3, padding=1, bias=False)
        self.fusion_proj = nn.Conv2d(channels * 3, channels, 1, bias=False)
        self.to_hrms = DepthwiseSeparableConv2d(channels, lms_channel, kernel_size=5)
        self.backbone = nn.Sequential(*(ResBlock(channels) for _ in range(4)))

    def forward(
        self,
        lms: torch.Tensor,
        pan: torch.Tensor,
        spatial_residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.cat(
            (
                F.gelu(self.lms_proj(lms)),
                F.gelu(self.pan_proj(pan)),
                F.gelu(self.spatial_residual_proj(spatial_residual)),
            ),
            dim=1,
        )
        features = self.backbone(F.gelu(self.fusion_proj(features)))
        return features, self.to_hrms(features) + lms


class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, out_channels: int | None = None, ratio: int = 16) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        reduced_channels = in_channels // min(in_channels, ratio)
        self.fc1 = nn.Conv2d(in_channels, reduced_channels, 1, bias=False)
        self.fc2 = nn.Conv2d(reduced_channels, out_channels, 1, bias=False)

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_size = x.shape[-2:]
        average = F.avg_pool2d(x, kernel_size=spatial_size)
        maximum = F.max_pool2d(x, kernel_size=spatial_size)
        return torch.sigmoid(self._project(average) + self._project(maximum))


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, noise_level: torch.Tensor) -> torch.Tensor:
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        return torch.cat((torch.sin(encoding), torch.cos(encoding)), dim=-1)


class FeatureWiseModulation(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        return x + self.proj(time_embedding)[:, :, None, None]


class LayerNorm(nn.Module):
    def __init__(self, shape: tuple[int, ...], eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.weight * (x - mean) / (std + self.eps) + self.bias


class GalerkinAttention(nn.Module):
    def __init__(self, channels: int, heads: int, activation: nn.Module) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")
        self.head_channels = channels // heads
        self.heads = heads
        self.channels = channels
        self.qkv_proj = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.o_proj1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.o_proj2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.kln = LayerNorm((heads, 1, self.head_channels))
        self.vln = LayerNorm((heads, 1, self.head_channels))
        self.activation1 = activation
        self.activation2 = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        qkv = self.qkv_proj(x).permute(0, 2, 3, 1)
        qkv = qkv.reshape(batch, height * width, self.heads, 3 * self.head_channels)
        query, key, value = qkv.permute(0, 2, 1, 3).chunk(3, dim=-1)
        key = self.kln(key)
        value = self.vln(value)
        value = torch.matmul(key.transpose(-2, -1), value) / (height * width)
        value = torch.matmul(query, value)
        value = value.permute(0, 2, 1, 3).reshape(batch, height, width, channels)
        value = value.permute(0, 3, 1, 2) + x
        value = self.o_proj2(self.activation1(self.o_proj1(value))) + x
        return self.activation2(value)


class GalerkinBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        heads: int = 8,
        mlp_ratio: int = 4,
        activation: nn.Module | None = None,
    ) -> None:
        super().__init__()
        activation = nn.GELU() if activation is None else activation
        self.attn = GalerkinAttention(channels, heads, activation)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels * mlp_ratio, 1),
            activation,
            nn.Conv2d(channels * mlp_ratio, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x)
        return x + self.mlp(x)


class GalerkinBackbone(nn.Module):
    def __init__(
        self,
        channels: int,
        num_blocks: int = 6,
        heads: int = 8,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            GalerkinBlock(channels, heads=heads, mlp_ratio=mlp_ratio) for _ in range(num_blocks)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class SRINOBase(nn.Module):
    def __init__(
        self,
        *,
        in_channel: int = 8,
        out_channel: int = 8,
        lms_channel: int = 8,
        inner_channel: int = 64,
        self_condition: bool = True,
        width: int = 64,
        hinote_heads: int = 8,
        hinote_blocks: int = 6,
        hinote_mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.self_condition = self_condition
        self.width = width
        self.time_mlp = nn.Sequential(
            PositionalEncoding(inner_channel),
            nn.Linear(inner_channel, inner_channel * 4),
            nn.SiLU(),
            nn.Linear(inner_channel * 4, inner_channel),
        )

        input_channels = in_channel + lms_channel + 2
        if self_condition:
            input_channels += out_channel
        self.input_proj = nn.Conv2d(input_channels, width, 5, padding=2)
        self.backbone = GalerkinBackbone(
            width,
            num_blocks=hinote_blocks,
            heads=hinote_heads,
            mlp_ratio=hinote_mlp_ratio,
        )
        self.time_modulation = FeatureWiseModulation(inner_channel, width)
        self.residual_head = nn.Sequential(
            nn.Conv2d(width, width, 5, padding=2),
            nn.GELU(),
            nn.Conv2d(width, out_channel, 3, padding=1),
        )
        self.variance_head = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, out_channel, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: dict[str, torch.Tensor] | None = None,
        self_cond: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if cond is None or "gt" not in cond:
            raise ValueError("SRINOBase.forward requires cond['gt']")

        batch, _, height, width = x.shape
        features = [x]
        if self.self_condition:
            self_cond = torch.zeros_like(x) if self_cond is None else self_cond
            features.append(self_cond)
        features.extend((cond["gt"], _get_grid((batch, height, width), x.device).permute(0, 3, 1, 2)))

        hidden = self.input_proj(torch.cat(features, dim=1))
        hidden = self.time_modulation(hidden, self.time_mlp(t))
        hidden = self.backbone(hidden)
        return {"out": self.residual_head(hidden), "variance": self.variance_head(hidden)}


class SRINO(SRINOBase):
    def __init__(
        self,
        *,
        in_channel: int = 8,
        out_channel: int = 8,
        lms_channel: int = 8,
        pan_channel: int = 1,
        pretrained_stage1: str | None = None,
        pretrained_kenet: str | None = None,
        pretrained_m2p: str | None = None,
        freeze_subnets: bool = True,
        residual_scale: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(
            in_channel=in_channel,
            out_channel=out_channel,
            lms_channel=lms_channel,
            **kwargs,
        )
        self.residual_scale = float(residual_scale)
        width = self.width
        inject_num = len(self.backbone.blocks)

        self.auxiliary_net = AuxiliaryNet(lms_channel, pan_channel, width)
        self.feature_proj = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(inject_num))
        self.cross_modal_fuse = nn.ModuleList(
            DepthwiseSeparableConv2d(width * 2, width) for _ in range(inject_num)
        )
        self.noisy_feature_fuse = nn.ModuleList(
            DepthwiseSeparableConv2d(width * 2, width) for _ in range(inject_num)
        )
        self.kenet = KENet(lms_channel, pan_channel)
        self.m2p_net = M2PNet(lms_channel, pan_channel)
        self.spatial_residual_proj = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(pan_channel, width, 3, padding=1),
                nn.GELU(),
                DepthwiseSeparableConv2d(width, width, kernel_size=5),
            )
            for _ in range(inject_num)
        )
        self.spectral_residual_proj = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(lms_channel, width, 3, padding=1),
                nn.GELU(),
                DepthwiseSeparableConv2d(width, width),
            )
            for _ in range(inject_num)
        )
        self.spectral_residual_fuse = nn.ModuleList(
            nn.Conv2d(width * 2, width, 1) for _ in range(inject_num)
        )
        self.spatial_residual_fuse = nn.ModuleList(
            nn.Conv2d(width * 2, width, 1) for _ in range(inject_num)
        )
        self.spatial_residual_enhance = nn.ModuleList(
            nn.Sequential(
                DepthwiseSeparableConv2d(width, width, kernel_size=5),
                nn.GELU(),
                DepthwiseSeparableConv2d(width, width, kernel_size=5),
                nn.GELU(),
                DepthwiseSeparableConv2d(width, width, kernel_size=5),
                nn.GELU(),
                nn.Conv2d(width, width, 1),
            )
            for _ in range(inject_num)
        )
        self.spectral_channel_attn = nn.ModuleList(
            ChannelAttention(width) for _ in range(inject_num)
        )

        if pretrained_stage1 is not None:
            self.load_state_dict(safe_torch_load(pretrained_stage1, map_location="cpu"), strict=False)
            for module in (
                self.time_mlp,
                self.time_modulation,
                self.input_proj,
                self.backbone,
                self.residual_head,
                self.variance_head,
            ):
                _set_requires_grad(module, False)

        if pretrained_kenet is not None:
            self.kenet.load_state_dict(safe_torch_load(pretrained_kenet, map_location="cpu"))
            if freeze_subnets:
                _set_requires_grad(self.kenet, False)

        if pretrained_m2p is not None:
            self.m2p_net.load_state_dict(safe_torch_load(pretrained_m2p, map_location="cpu"))
            if freeze_subnets:
                _set_requires_grad(self.m2p_net, False)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: dict[str, torch.Tensor] | None = None,
        self_cond: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if cond is None or "lms" not in cond or "pan" not in cond:
            raise ValueError("SRINO.forward requires cond with 'lms' and 'pan'")

        lms, pan = cond["lms"], cond["pan"]
        batch, _, height, width = x.shape
        self_cond = torch.zeros_like(x) if self_cond is None else self_cond
        x_start = self_cond * self.residual_scale + lms
        spatial_residual = pan - self.m2p_net(x_start)
        spectral_residual = apply_blur_kernel(x_start, self.kenet(lms, pan)) - lms

        features = [x]
        if self.self_condition:
            features.append(self_cond)
        auxiliary_features, hrms = self.auxiliary_net(lms, pan, pan - self.m2p_net(lms))
        features.extend((hrms, _get_grid((batch, height, width), x.device).permute(0, 3, 1, 2)))

        hidden = self.input_proj(torch.cat(features, dim=1))
        hidden = self.time_modulation(hidden, self.time_mlp(t))
        for index, block in enumerate(self.backbone.blocks):
            conditioned = self.cross_modal_fuse[index](
                torch.cat((self.feature_proj[index](hidden), auxiliary_features), dim=1)
            )
            conditioned = self.noisy_feature_fuse[index](torch.cat((hidden, conditioned), dim=1))

            spatial_features = self.spatial_residual_proj[index](spatial_residual)
            spatial_features = self.spatial_residual_fuse[index](
                torch.cat((conditioned, spatial_features), dim=1)
            )
            conditioned = conditioned + self.spatial_residual_enhance[index](spatial_features)

            spectral_features = self.spectral_residual_proj[index](spectral_residual)
            spectral_features = self.spectral_residual_fuse[index](
                torch.cat((conditioned, spectral_features), dim=1)
            )
            channel_map = self.spectral_channel_attn[index](spectral_features)
            hidden = block(conditioned * channel_map + conditioned)

        return {"out": self.residual_head(hidden), "variance": self.variance_head(hidden)}
