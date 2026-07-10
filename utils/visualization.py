import numpy as np
import torch


def to_unit_range(x: torch.Tensor, data_range: tuple[float, float]) -> torch.Tensor:
    low, high = data_range
    return ((x.detach().float().cpu() - low) / (high - low)).clamp(0, 1)


def _rgb_channels(num_channels: int, configured_channels: list[int]) -> list[int]:
    defaults = {8: [4, 2, 1], 4: [2, 1, 0], 3: [0, 1, 2]}
    return defaults.get(num_channels, configured_channels[:3])


def rgb_tensor_to_uint8(
    x: torch.Tensor,
    rgb_channels: list[int],
    data_range: tuple[float, float],
    *,
    normalized: bool = True,
    lower_percentile: float = 0.01,
    upper_percentile: float = 0.99,
) -> np.ndarray:
    x = to_unit_range(x, data_range) if normalized else x.detach().float().cpu().clamp(0, 1)
    if x.ndim == 4:
        x = x[0]
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    elif x.shape[0] >= 3:
        x = x[_rgb_channels(x.shape[0], rgb_channels)]
    else:
        x = x.repeat(3, 1, 1)

    channels, height, width = x.shape
    sorted_x = torch.sort(x.reshape(channels, height * width), dim=1).values
    low_index = min(max(int(height * width * lower_percentile), 0), height * width - 1)
    high_index = min(max(int(height * width * upper_percentile), 0), height * width - 1)
    low = sorted_x[:, low_index].view(channels, 1, 1)
    high = sorted_x[:, high_index].view(channels, 1, 1)
    x = ((x - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
    return (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def gray_tensor_to_uint8(
    x: torch.Tensor,
    data_range: tuple[float, float],
    *,
    normalized: bool = True,
) -> np.ndarray:
    x = to_unit_range(x, data_range) if normalized else x.detach().float().cpu().clamp(0, 1)
    if x.ndim == 4:
        x = x[0]
    if x.ndim == 3:
        x = x.mean(dim=0)
    return (x.numpy() * 255.0).round().astype(np.uint8)
