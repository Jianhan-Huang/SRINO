from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from scipy import ndimage, signal


@dataclass(frozen=True)
class EvaluationConfig:
    sensor: str
    ratio: int
    block_size: int
    threshold_values: bool
    radiometric_resolution: int
    max_value: float
    reduced_crop_border: int
    reduced_metrics: tuple[str, ...]
    full_crop_border: int
    full_metrics: tuple[str, ...]

    @classmethod
    def from_runtime_config(cls, cfg) -> "EvaluationConfig":
        evaluation = cfg.evaluation
        return cls(
            sensor=str(evaluation.sensor),
            ratio=int(evaluation.ratio),
            block_size=int(evaluation.block_size),
            threshold_values=bool(evaluation.threshold_values),
            radiometric_resolution=int(evaluation.radiometric_resolution),
            max_value=float(evaluation.max_value),
            reduced_crop_border=int(evaluation.reduced.crop_border),
            reduced_metrics=tuple(str(name) for name in evaluation.reduced.metrics),
            full_crop_border=int(evaluation.full.crop_border),
            full_metrics=tuple(str(name) for name in evaluation.full.metrics),
        )


@dataclass
class MetricSummary:
    metric_names: tuple[str, ...]
    records: list[dict[str, float]] = field(default_factory=list)

    def add(self, record: dict[str, float]) -> None:
        self.records.append({name: float(record[name]) for name in self.metric_names})

    @property
    def count(self) -> int:
        return len(self.records)

    def means(self) -> dict[str, float]:
        if not self.records:
            return {name: 0.0 for name in self.metric_names}
        return {
            name: float(np.mean([record[name] for record in self.records]))
            for name in self.metric_names
        }

    def stds(self) -> dict[str, float]:
        if len(self.records) <= 1:
            return {name: 0.0 for name in self.metric_names}
        return {
            name: float(np.std([record[name] for record in self.records], ddof=1))
            for name in self.metric_names
        }

    def flat_summary(self) -> dict[str, float]:
        means = self.means()
        stds = self.stds()
        out: dict[str, float] = {}
        for name in self.metric_names:
            out[name] = means[name]
            out[f"{name}_std"] = stds[name]
        return out

    def format_record(self, record: dict[str, float]) -> str:
        return " | ".join(f"{name}: {record[name]:.6f}" for name in self.metric_names)

    def format_summary(self) -> str:
        summary = self.flat_summary()
        parts = []
        for name in self.metric_names:
            parts.append(f"{name}: {summary[name]:.6f}")
            parts.append(f"{name}_std: {summary[f'{name}_std']:.6f}")
        return " | ".join(parts)


def to_hwc_array(x) -> np.ndarray:
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None
    if torch is not None and isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    array = np.asarray(x, dtype=np.float64)
    if array.ndim == 4:
        if array.shape[0] != 1:
            raise ValueError(f"expected a single image batch, got shape {array.shape}")
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"expected CHW or HWC image, got shape {array.shape}")
    if array.shape[0] <= 16 and array.shape[1] > 16 and array.shape[2] > 16:
        array = np.transpose(array, (1, 2, 0))
    return array.astype(np.float64, copy=False)


def chw_to_hwc(x: np.ndarray) -> np.ndarray:
    array = np.asarray(x)
    if array.ndim != 3:
        raise ValueError(f"expected CHW array, got shape {array.shape}")
    return np.transpose(array, (1, 2, 0)).astype(np.float64, copy=False)


def _mean2(x: np.ndarray) -> float:
    return float(np.mean(x))


def _std2(x: np.ndarray) -> float:
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    if flat.size <= 1:
        return 0.0
    return float(np.std(flat, ddof=1))


def _crop_for_reduced(image: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return image
    start = border - 1
    stop = -border
    return image[start:stop, start:stop, :]


def _threshold(image: np.ndarray, radiometric_resolution: int) -> np.ndarray:
    limit = float(2**radiometric_resolution)
    return np.clip(image, 0.0, limit)


def _filter2_valid(kernel: np.ndarray, image: np.ndarray) -> np.ndarray:
    return signal.convolve2d(image, np.rot90(kernel, 2), mode="valid")


def _uint16_like_matlab(x: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(x, nan=0.0, posinf=65535.0, neginf=0.0)
    values = np.clip(values, 0.0, 65535.0)
    return np.floor(values + 0.5).astype(np.uint16).astype(np.float64)


def universal_image_quality(img1: np.ndarray, img2: np.ndarray, block_size: int) -> tuple[float, np.ndarray]:
    img1 = np.asarray(img1, dtype=np.float64)
    img2 = np.asarray(img2, dtype=np.float64)
    if img1.shape != img2.shape:
        raise ValueError(f"image shapes must match, got {img1.shape} and {img2.shape}")

    n = float(block_size * block_size)
    kernel = np.ones((block_size, block_size), dtype=np.float64)
    img1_sum = _filter2_valid(kernel, img1)
    img2_sum = _filter2_valid(kernel, img2)
    img1_sq_sum = _filter2_valid(kernel, img1 * img1)
    img2_sq_sum = _filter2_valid(kernel, img2 * img2)
    img12_sum = _filter2_valid(kernel, img1 * img2)

    img12_sum_mul = img1_sum * img2_sum
    img12_sq_sum_mul = img1_sum * img1_sum + img2_sum * img2_sum
    numerator = 4.0 * (n * img12_sum - img12_sum_mul) * img12_sum_mul
    denominator1 = n * (img1_sq_sum + img2_sq_sum) - img12_sq_sum_mul
    denominator = denominator1 * img12_sq_sum_mul

    quality_map = np.ones_like(denominator, dtype=np.float64)
    index = (denominator1 == 0) & (img12_sq_sum_mul != 0)
    quality_map[index] = 2.0 * img12_sum_mul[index] / img12_sq_sum_mul[index]
    index = denominator != 0
    quality_map[index] = numerator[index] / denominator[index]
    return _mean2(quality_map), quality_map


def q_average(reference: np.ndarray, image: np.ndarray, block_size: int) -> float:
    return float(
        np.mean(
            [
                universal_image_quality(reference[:, :, band], image[:, :, band], block_size)[0]
                for band in range(reference.shape[2])
            ]
        )
    )


def spectral_angle_mapper(reference: np.ndarray, image: np.ndarray) -> float:
    if reference.shape != image.shape:
        raise ValueError(f"image shapes must match, got {reference.shape} and {image.shape}")
    dot = np.sum(reference * image, axis=2)
    norm = np.sqrt(np.sum(reference * reference, axis=2) * np.sum(image * image, axis=2))
    valid = norm != 0
    if not np.any(valid):
        return 0.0
    cosines = np.clip(dot[valid] / norm[valid], -1.0, 1.0)
    return float(np.real(np.mean(np.arccos(cosines))) * 180.0 / np.pi)


def ergas(reference: np.ndarray, image: np.ndarray, ratio: int) -> float:
    error = reference - image
    total = 0.0
    for band in range(error.shape[2]):
        mean = _mean2(reference[:, :, band])
        if mean == 0:
            mean = np.finfo(np.float64).eps
        total += _mean2(error[:, :, band] ** 2) / (mean * mean)
    return float((100.0 / ratio) * np.sqrt(total / error.shape[2]))


def spatial_correlation(fused: np.ndarray, reference: np.ndarray) -> float:
    if fused.shape != reference.shape:
        raise ValueError(f"image shapes must match, got {fused.shape} and {reference.shape}")
    sobel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)
    fused_grad = np.zeros((fused.shape[0] - 2, fused.shape[1] - 2, fused.shape[2]), dtype=np.float64)
    ref_grad = np.zeros_like(fused_grad)
    for band in range(fused.shape[2]):
        fused_center = fused[1:-1, 1:-1, band]
        ref_center = reference[1:-1, 1:-1, band]
        fused_y = ndimage.correlate(fused_center, sobel, mode="constant", cval=0.0)
        fused_x = ndimage.correlate(fused_center, sobel.T, mode="constant", cval=0.0)
        ref_y = ndimage.correlate(ref_center, sobel, mode="constant", cval=0.0)
        ref_x = ndimage.correlate(ref_center, sobel.T, mode="constant", cval=0.0)
        fused_grad[:, :, band] = np.sqrt(fused_y * fused_y + fused_x * fused_x)
        ref_grad[:, :, band] = np.sqrt(ref_y * ref_y + ref_x * ref_x)
    denominator = np.sqrt(np.sum(fused_grad**2)) * np.sqrt(np.sum(ref_grad**2))
    if denominator == 0:
        return 0.0
    return float(np.sum(fused_grad * ref_grad) / denominator)


def peak_signal_to_noise_ratio(reference: np.ndarray, image: np.ndarray) -> float:
    values = []
    for band in range(reference.shape[2]):
        mse = _mean2((reference[:, :, band] - image[:, :, band]) ** 2)
        values.append(10.0 * np.log10(1.0 / mse) if mse > 0 else np.inf)
    return float(np.mean(values))


def _normalize_block(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = _mean2(x)
    std = _std2(x)
    if std == 0:
        std = np.finfo(np.float64).eps
    return ((x - mean) / std) + 1.0, mean, std


def _onion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = a.shape[0]
    if n <= 1:
        return a * b
    half = n // 2
    a1 = a[:half]
    a2 = a[half:].copy()
    a2[1:] *= -1.0
    b1 = b[:half]
    b2 = b[half:].copy()
    b2[1:] *= -1.0
    if n == 2:
        return np.concatenate((a1 * b1 - b2 * a2, a1 * b2 + b1 * a2))
    a1_conj = a1.copy()
    a1_conj[1:] *= -1.0
    a2_conj = a2.copy()
    a2_conj[1:] *= -1.0
    return np.concatenate(
        (
            _onion_multiply(a1, b1) - _onion_multiply(b2, a2_conj),
            _onion_multiply(a1_conj, b2) + _onion_multiply(b1, a2),
        )
    )


def _onion_multiply_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = a.shape[2]
    if n <= 1:
        return a * b
    half = n // 2
    a1 = a[:, :, :half]
    a2 = a[:, :, half:].copy()
    a2[:, :, 1:] *= -1.0
    b1 = b[:, :, :half]
    b2 = b[:, :, half:].copy()
    b2[:, :, 1:] *= -1.0
    if n == 2:
        return np.concatenate((a1 * b1 - b2 * a2, a1 * b2 + b1 * a2), axis=2)
    a1_conj = a1.copy()
    a1_conj[:, :, 1:] *= -1.0
    a2_conj = a2.copy()
    a2_conj[:, :, 1:] *= -1.0
    return np.concatenate(
        (
            _onion_multiply_2d(a1, b1) - _onion_multiply_2d(b2, a2_conj),
            _onion_multiply_2d(a1_conj, b2) + _onion_multiply_2d(b1, a2),
        ),
        axis=2,
    )


def _onions_quality(reference_block: np.ndarray, image_block: np.ndarray, block_size: int) -> np.ndarray:
    reference = reference_block.astype(np.float64, copy=True)
    image = image_block.astype(np.float64, copy=True)
    image[:, :, 1:] *= -1.0
    channels = reference.shape[2]

    for band in range(channels):
        reference[:, :, band], mean, std = _normalize_block(reference[:, :, band])
        if mean == 0:
            if band == 0:
                image[:, :, band] = image[:, :, band] - mean + 1.0
            else:
                image[:, :, band] = -(-image[:, :, band] - mean + 1.0)
        elif band == 0:
            image[:, :, band] = ((image[:, :, band] - mean) / std) + 1.0
        else:
            image[:, :, band] = -(((-image[:, :, band] - mean) / std) + 1.0)

    reference_mean = np.mean(reference, axis=(0, 1))
    image_mean = np.mean(image, axis=(0, 1))
    reference_mean_norm = float(np.sqrt(np.sum(reference_mean**2)))
    image_mean_norm = float(np.sqrt(np.sum(image_mean**2)))
    reference_norm = np.sqrt(np.sum(reference**2, axis=2))
    image_norm = np.sqrt(np.sum(image**2, axis=2))

    mean_bias_denominator = reference_mean_norm**2 + image_mean_norm**2
    mean_bias = 0.0 if mean_bias_denominator == 0 else 2.0 * reference_mean_norm * image_mean_norm / mean_bias_denominator

    n = float(block_size * block_size)
    int1 = n / (n - 1.0) * _mean2(reference_norm**2)
    int2 = n / (n - 1.0) * _mean2(image_norm**2)
    variance_term = int1 + int2 - n / (n - 1.0) * (reference_mean_norm**2 + image_mean_norm**2)
    if variance_term == 0:
        out = np.zeros(channels, dtype=np.float64)
        out[-1] = mean_bias
        return out

    product = _onion_multiply_2d(reference, image)
    mean_product = _onion_multiply(reference_mean, image_mean)
    qv = np.array([n / (n - 1.0) * _mean2(product[:, :, band]) for band in range(channels)])
    return (qv - n / (n - 1.0) * mean_product) * mean_bias * (2.0 / variance_term)


def q2n(reference: np.ndarray, image: np.ndarray, block_size: int, shift: int | None = None) -> tuple[float, np.ndarray]:
    if reference.shape != image.shape:
        raise ValueError(f"image shapes must match, got {reference.shape} and {image.shape}")
    if shift is None:
        shift = block_size
    rows, cols, channels = reference.shape
    step_rows = int(np.ceil(rows / shift))
    step_cols = int(np.ceil(cols / shift))
    if step_cols <= 0:
        step_rows = 1
        step_cols = 1
    pad_rows = (step_rows - 1) * shift + block_size - rows
    pad_cols = (step_cols - 1) * shift + block_size - cols
    if pad_rows or pad_cols:
        reference = np.pad(reference, ((0, pad_rows), (0, pad_cols), (0, 0)), mode="symmetric")
        image = np.pad(image, ((0, pad_rows), (0, pad_cols), (0, 0)), mode="symmetric")

    reference = _uint16_like_matlab(reference)
    image = _uint16_like_matlab(image)
    if np.ceil(np.log2(channels)) - np.log2(channels) != 0:
        padded_channels = 2 ** int(np.ceil(np.log2(channels)))
        channel_pad = padded_channels - channels
        reference = np.pad(reference, ((0, 0), (0, 0), (0, channel_pad)), mode="constant")
        image = np.pad(image, ((0, 0), (0, 0), (0, channel_pad)), mode="constant")
        channels = padded_channels

    values = np.zeros((step_rows, step_cols, channels), dtype=np.float64)
    for row in range(step_rows):
        row_start = row * shift
        for col in range(step_cols):
            col_start = col * shift
            values[row, col, :] = _onions_quality(
                reference[row_start : row_start + block_size, col_start : col_start + block_size, :],
                image[row_start : row_start + block_size, col_start : col_start + block_size, :],
                block_size,
            )
    q2n_map = np.sqrt(np.sum(values**2, axis=2))
    return _mean2(q2n_map), q2n_map


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    axis = np.arange(size, dtype=np.float64) - (size - 1.0) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel[kernel < np.finfo(np.float64).eps * np.max(kernel)] = 0.0
    return kernel / np.sum(kernel)


def _fsamp2_uniform(response: np.ndarray) -> np.ndarray:
    shifted = np.rot90(np.fft.fftshift(np.rot90(response, 2)), 2)
    kernel = np.fft.fftshift(np.fft.ifft2(shifted))
    if np.max(np.abs(np.imag(kernel))) < np.sqrt(np.finfo(np.float64).eps):
        kernel = np.real(kernel)
    return np.rot90(kernel, 2)


def _fwind1_huang(response: np.ndarray, window_1d: np.ndarray) -> np.ndarray:
    size = len(window_1d)
    t = np.linspace(-1.0, 1.0, size)
    grid_x, grid_y = np.meshgrid(t, t)
    radius = np.sqrt(grid_x * grid_x + grid_y * grid_y)
    window_2d = np.interp(np.clip(radius, -1.0, 1.0), t, window_1d)
    window_2d[(radius < t[0]) | (radius > t[-1])] = 0.0
    return _fsamp2_uniform(response) * window_2d


def _sensor_gnyq(sensor: str, channels: int) -> np.ndarray:
    sensor_key = sensor.upper()
    if sensor_key == "QB":
        values = np.array([0.34, 0.32, 0.30, 0.22], dtype=np.float64)
    elif sensor_key == "IKONOS":
        values = np.array([0.26, 0.28, 0.29, 0.28], dtype=np.float64)
    elif sensor_key in {"GEOEYE1", "WV4"}:
        values = np.array([0.23, 0.23, 0.23, 0.23], dtype=np.float64)
    elif sensor_key == "WV2":
        values = np.array([0.35] * 7 + [0.27], dtype=np.float64)
    elif sensor_key == "WV3":
        values = np.array([0.325, 0.355, 0.360, 0.350, 0.365, 0.360, 0.335, 0.315], dtype=np.float64)
    else:
        values = np.full(channels, 0.3, dtype=np.float64)
    if values.size != channels:
        values = np.resize(values, channels)
    return values


def mtf_filter(image: np.ndarray, sensor: str, ratio: int) -> np.ndarray:
    image = to_hwc_array(image)
    size = 41
    fcut = 1.0 / ratio
    gnyq = _sensor_gnyq(sensor, image.shape[2])
    window = np.kaiser(size, 0.5)
    out = np.zeros_like(image, dtype=np.float64)
    for band, value in enumerate(gnyq):
        alpha = np.sqrt(((size - 1) * (fcut / 2.0)) ** 2 / (-2.0 * np.log(value)))
        desired = _gaussian_kernel(size, alpha)
        desired = desired / np.max(desired)
        kernel = np.real(_fwind1_huang(desired, window))
        out[:, :, band] = ndimage.correlate(image[:, :, band], kernel, mode="nearest")
    return out


def _cubic_kernel(x: np.ndarray) -> np.ndarray:
    abs_x = np.abs(x)
    abs_x2 = abs_x * abs_x
    abs_x3 = abs_x2 * abs_x
    weights = np.zeros_like(abs_x, dtype=np.float64)
    mask1 = abs_x <= 1
    weights[mask1] = 1.5 * abs_x3[mask1] - 2.5 * abs_x2[mask1] + 1.0
    mask2 = (abs_x > 1) & (abs_x <= 2)
    weights[mask2] = -0.5 * abs_x3[mask2] + 2.5 * abs_x2[mask2] - 4.0 * abs_x[mask2] + 2.0
    return weights


def _reflect_indices(indices: np.ndarray, length: int) -> np.ndarray:
    if length == 1:
        return np.zeros_like(indices)
    period = 2 * length
    reflected = np.mod(indices, period)
    reflected = np.where(reflected >= length, period - reflected - 1, reflected)
    return reflected.astype(np.int64)


def _resize_weights(in_length: int, out_length: int, antialias: bool) -> tuple[np.ndarray, np.ndarray]:
    scale = out_length / in_length
    kernel_width = 4.0
    if antialias and scale < 1.0:
        kernel_width = kernel_width / scale
    x = (np.arange(out_length, dtype=np.float64) + 0.5) / scale + 0.5
    left = np.floor(x - kernel_width / 2.0)
    max_taps = int(np.ceil(kernel_width)) + 2
    indices = left[:, None] + np.arange(max_taps, dtype=np.float64)[None, :]
    distance = x[:, None] - indices
    if antialias and scale < 1.0:
        weights = scale * _cubic_kernel(scale * distance)
    else:
        weights = _cubic_kernel(distance)
    weights_sum = np.sum(weights, axis=1, keepdims=True)
    weights = np.divide(weights, weights_sum, out=np.zeros_like(weights), where=weights_sum != 0)
    valid = np.any(np.abs(weights) > 0, axis=0)
    indices = indices[:, valid].astype(np.int64) - 1
    weights = weights[:, valid]
    return _reflect_indices(indices, in_length), weights


def resize_bicubic(image: np.ndarray, output_shape: tuple[int, int], antialias: bool) -> np.ndarray:
    image = to_hwc_array(image)
    out_rows, out_cols = output_shape
    row_indices, row_weights = _resize_weights(image.shape[0], out_rows, antialias)
    col_indices, col_weights = _resize_weights(image.shape[1], out_cols, antialias)
    tmp = np.zeros((out_rows, image.shape[1], image.shape[2]), dtype=np.float64)
    for row in range(out_rows):
        tmp[row, :, :] = np.tensordot(row_weights[row], image[row_indices[row], :, :], axes=(0, 0))
    out = np.zeros((out_rows, out_cols, image.shape[2]), dtype=np.float64)
    for col in range(out_cols):
        out[:, col, :] = np.tensordot(col_weights[col], tmp[:, col_indices[col], :], axes=(0, 1))
    return out


def interp23tap(image: np.ndarray, ratio: int) -> np.ndarray:
    image = to_hwc_array(image)
    if 2 ** round(np.log2(float(ratio))) != ratio:
        raise ValueError("interp23tap only supports power-of-two ratios")
    rows, cols, channels = image.shape
    coeff = 2.0 * np.array(
        [
            0.5,
            0.305334091185,
            0.0,
            -0.072698593239,
            0.0,
            0.021809577942,
            0.0,
            -0.005192756653,
            0.0,
            0.000807762146,
            0.0,
            -0.000060081482,
        ],
        dtype=np.float64,
    )
    coeff = np.concatenate((coeff[:0:-1], coeff))
    out = image
    first = True
    for level in range(1, ratio // 2 + 1):
        upsampled = np.zeros((2**level * rows, 2**level * cols, channels), dtype=np.float64)
        if first:
            upsampled[1::2, 1::2, :] = out
            first = False
        else:
            upsampled[0::2, 0::2, :] = out
        for band in range(channels):
            filtered = ndimage.convolve1d(upsampled[:, :, band].T, coeff, axis=0, mode="wrap").T
            upsampled[:, :, band] = ndimage.convolve1d(filtered, coeff, axis=0, mode="wrap")
        out = upsampled
    return out


def _uqi(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    covariance = np.cov(x, y, ddof=1)
    denominator = (covariance[0, 0] + covariance[1, 1]) * (mean_x * mean_x + mean_y * mean_y)
    if denominator == 0:
        return 0.0
    return float(4.0 * covariance[0, 1] * mean_x * mean_y / denominator)


def _block_uqi_map(img1: np.ndarray, img2: np.ndarray, block_size: int) -> np.ndarray:
    rows, cols = img1.shape
    if rows % block_size != 0 or cols % block_size != 0:
        raise ValueError(f"image shape {(rows, cols)} must be divisible by block size {block_size}")
    out = np.zeros((rows // block_size, cols // block_size), dtype=np.float64)
    for row in range(out.shape[0]):
        row_start = row * block_size
        for col in range(out.shape[1]):
            col_start = col * block_size
            out[row, col] = _uqi(
                img1[row_start : row_start + block_size, col_start : col_start + block_size],
                img2[row_start : row_start + block_size, col_start : col_start + block_size],
            )
    return out


def spectral_distortion(fused: np.ndarray, upsampled_ms: np.ndarray, config: EvaluationConfig) -> tuple[float, np.ndarray]:
    degraded = mtf_filter(fused, config.sensor, config.ratio)
    q2n_index, q2n_map = q2n(upsampled_ms, degraded, config.block_size, config.block_size)
    return 1.0 - q2n_index, 1.0 - q2n_map


def spatial_distortion(
    fused: np.ndarray,
    upsampled_ms: np.ndarray,
    low_resolution_ms: np.ndarray,
    pan: np.ndarray,
    config: EvaluationConfig,
    exponent: int = 1,
) -> tuple[float, np.ndarray]:
    del low_resolution_ms
    pan_2d = pan[:, :, 0]
    low_shape = (pan_2d.shape[0] // config.ratio, pan_2d.shape[1] // config.ratio)
    pan_low = resize_bicubic(pan_2d[:, :, None], low_shape, antialias=True)
    pan_filtered = interp23tap(pan_low, config.ratio)[:, :, 0]

    total = 0.0
    maps = []
    for band in range(fused.shape[2]):
        high_map = _block_uqi_map(fused[:, :, band], pan_2d, config.block_size)
        low_map = _block_uqi_map(upsampled_ms[:, :, band], pan_filtered, config.block_size)
        total += abs(_mean2(high_map) - _mean2(low_map)) ** exponent
        maps.append(np.abs(high_map - low_map))
    distortion_map = np.mean(np.stack(maps, axis=2), axis=2)
    return float((total / fused.shape[2]) ** (1.0 / exponent)), distortion_map


def hqnr(
    fused: np.ndarray,
    low_resolution_ms: np.ndarray,
    upsampled_ms: np.ndarray,
    pan: np.ndarray,
    config: EvaluationConfig,
) -> tuple[float, float, float, np.ndarray]:
    d_lambda, d_lambda_map = spectral_distortion(fused, upsampled_ms, config)
    d_s, d_s_map = spatial_distortion(fused, upsampled_ms, low_resolution_ms, pan, config)
    d_lambda_map_hr = resize_bicubic(d_lambda_map[:, :, None], pan.shape[:2], antialias=False)[:, :, 0]
    d_s_map_hr = resize_bicubic(d_s_map[:, :, None], pan.shape[:2], antialias=False)[:, :, 0]
    quality_map = (1.0 - d_lambda_map_hr) * (1.0 - d_s_map_hr)
    return float((1.0 - d_lambda) * (1.0 - d_s)), float(d_lambda), float(d_s), quality_map


class ReducedResolutionEvaluator:
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.summary = MetricSummary(config.reduced_metrics)

    def evaluate(self, fused, reference) -> dict[str, float]:
        fused_img = to_hwc_array(fused)
        reference_img = to_hwc_array(reference)
        if np.max(reference_img) > 1.0:
            reference_img = reference_img / self.config.max_value
            fused_img = fused_img / self.config.max_value
        reference_img = _crop_for_reduced(reference_img, self.config.reduced_crop_border)
        fused_img = _crop_for_reduced(fused_img, self.config.reduced_crop_border)
        if self.config.threshold_values:
            fused_img = _threshold(fused_img, self.config.radiometric_resolution)

        values = {
            "q2n": q2n(
                reference_img * self.config.max_value,
                fused_img * self.config.max_value,
                self.config.block_size,
                self.config.block_size,
            )[0],
            "q_avg": q_average(reference_img, fused_img, self.config.block_size),
            "sam": spectral_angle_mapper(reference_img, fused_img),
            "ergas": ergas(reference_img, fused_img, self.config.ratio),
            "scc": spatial_correlation(fused_img, reference_img),
            "psnr": peak_signal_to_noise_ratio(reference_img, fused_img),
        }
        record = {name: values[name] for name in self.config.reduced_metrics}
        self.summary.add(record)
        return record


class FullResolutionEvaluator:
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.summary = MetricSummary(config.full_metrics)

    def evaluate(self, fused, low_resolution_ms, upsampled_ms, pan) -> dict[str, float]:
        fused_img = to_hwc_array(fused)
        low_resolution_img = to_hwc_array(low_resolution_ms)
        upsampled_img = to_hwc_array(upsampled_ms)
        pan_img = to_hwc_array(pan)
        if self.config.threshold_values:
            fused_img = _threshold(fused_img, self.config.radiometric_resolution)
        hqnr_value, d_lambda, d_s, _ = hqnr(
            fused_img,
            low_resolution_img,
            upsampled_img,
            pan_img,
            self.config,
        )
        values = {"d_lambda": d_lambda, "d_s": d_s, "hqnr": hqnr_value}
        record = {name: values[name] for name in self.config.full_metrics}
        self.summary.add(record)
        return record


def metric_names_with_std(metric_names: Iterable[str]) -> tuple[str, ...]:
    out = []
    for name in metric_names:
        out.extend((name, f"{name}_std"))
    return tuple(out)
