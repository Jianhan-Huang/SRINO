import math

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from utils.loss_utils import BetaNLLLoss, HybridL1Frequency, HybridL1SSIM, HybridL1SSIMSAM


SUPPORTED_LOSSES = ("l1", "l2", "l1ssim", "l1ssimsam", "l1freq", "beta_nll")


def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas


def make_beta_schedule(
    schedule,
    n_timestep,
    linear_start=1e-4,
    linear_end=2e-2,
    cosine_s=8e-3,
):
    if schedule == "quad":
        return np.linspace(linear_start**0.5, linear_end**0.5, n_timestep, dtype=np.float64) ** 2
    if schedule == "linear":
        return np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)
    if schedule == "warmup10":
        return _warmup_beta(linear_start, linear_end, n_timestep, 0.1)
    if schedule == "warmup50":
        return _warmup_beta(linear_start, linear_end, n_timestep, 0.5)
    if schedule == "const":
        return linear_end * np.ones(n_timestep, dtype=np.float64)
    if schedule == "jsd":
        return 1.0 / np.linspace(n_timestep, 1, n_timestep, dtype=np.float64)
    if schedule == "cosine":
        timesteps = torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + cosine_s
        alphas = torch.cos(timesteps / (1 + cosine_s) * math.pi / 2).pow(2)
        alphas = alphas / alphas[0]
        return (1 - alphas[1:] / alphas[:-1]).clamp(max=0.999)
    raise ValueError(f"unsupported beta schedule: {schedule}")


def extract(values, timesteps, shape):
    batch = timesteps.shape[0]
    values = values.gather(-1, timesteps)
    return values.reshape(batch, *((1,) * (len(shape) - 1)))


def condition_reference(condition):
    if "lms" in condition:
        return condition["lms"]
    if "gt" in condition:
        return condition["gt"]
    raise KeyError("condition must contain 'lms' or 'gt'")


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        denoise_fn,
        channels=3,
        loss_type="l1ssim",
        self_condition_prob=0.5,
        p2_loss_weight_gamma=0.0,
        p2_loss_weight_k=1,
    ):
        super().__init__()
        if loss_type not in SUPPORTED_LOSSES:
            raise ValueError(f"unsupported loss type: {loss_type}")
        if not 0.0 <= float(self_condition_prob) <= 1.0:
            raise ValueError("self_condition_prob must be in [0, 1]")

        self.channels = channels
        self.model = denoise_fn
        self.loss_type = loss_type
        self.self_condition = self.model.self_condition
        self.self_condition_prob = float(self_condition_prob)
        self.p2_loss_weight_gamma = p2_loss_weight_gamma
        self.p2_loss_weight_k = p2_loss_weight_k
        self.loss_func = self._make_loss(loss_type)

    def _make_loss(self, loss_type):
        if loss_type == "l1":
            return nn.L1Loss()
        if loss_type == "l2":
            return nn.MSELoss()
        if loss_type == "l1ssim":
            return HybridL1SSIM(channel=self.channels)
        if loss_type == "l1freq":
            return HybridL1Frequency()
        if loss_type == "l1ssimsam":
            return HybridL1SSIMSAM()
        return BetaNLLLoss()

    def set_new_noise_schedule(self, betas):
        if isinstance(betas, torch.Tensor):
            betas = betas.detach().cpu().numpy()
        betas = np.asarray(betas)
        alphas_cumprod = np.cumprod(1.0 - betas, axis=0)

        self.num_timesteps = int(betas.shape[0])
        self.register_buffer("betas", torch.as_tensor(betas, dtype=torch.float32))
        self.register_buffer("alphas_cumprod", torch.as_tensor(alphas_cumprod, dtype=torch.float32))
        self.register_buffer(
            "sqrt_alphas_cumprod",
            torch.as_tensor(np.sqrt(alphas_cumprod), dtype=torch.float32),
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.as_tensor(np.sqrt(1.0 - alphas_cumprod), dtype=torch.float32),
        )
        p2_loss_weight = (
            self.p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod)
        ) ** -self.p2_loss_weight_gamma
        self.register_buffer(
            "p2_loss_weight",
            torch.as_tensor(p2_loss_weight, dtype=torch.float32),
        )

    def predict_noise_from_start(self, x_t, t, x_start):
        return (
            x_t - extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x_start
        ) / extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape).clamp_min(1e-12)

    def model_predictions(self, x, t, condition, self_cond=None):
        model_out = self.model(x, t, cond=condition, self_cond=self_cond)
        return model_out["out"], model_out["variance"]

    @staticmethod
    def space_timesteps(num_timesteps, section_counts):
        if isinstance(section_counts, str):
            if section_counts.startswith("ddim"):
                desired_count = int(section_counts[4:])
                if not 1 <= desired_count <= num_timesteps:
                    raise ValueError(
                        f"ddim step count must be in [1, {num_timesteps}], got {desired_count}"
                    )
                return set(np.linspace(0, num_timesteps - 1, desired_count, dtype=np.int64))
            section_counts = [int(count) for count in section_counts.split(",")]

        size_per = num_timesteps // len(section_counts)
        extra = num_timesteps % len(section_counts)
        start = 0
        steps = []
        for index, section_count in enumerate(section_counts):
            size = size_per + (index < extra)
            if size < section_count:
                raise ValueError(f"cannot divide section of {size} steps into {section_count}")
            stride = 1 if section_count <= 1 else (size - 1) / (section_count - 1)
            steps.extend(start + round(step * stride) for step in range(section_count))
            start += size
        return set(steps)

    @torch.no_grad()
    def ddim_sample(self, x, t, t_prev, condition, self_cond=None, eta=0.0):
        pred_x_start, pred_variance = self.model_predictions(x, t, condition, self_cond)
        if (t_prev < 0).all():
            return pred_x_start, pred_variance, pred_x_start

        noise_pred = self.predict_noise_from_start(x, t, pred_x_start)
        alpha = extract(self.alphas_cumprod, t, x.shape)
        alpha_prev = extract(self.alphas_cumprod, t_prev.clamp_min(0), x.shape)
        sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha)) * torch.sqrt(
            1 - alpha / alpha_prev
        )
        noise = torch.randn_like(x) if eta > 0 else torch.zeros_like(x)
        mean = pred_x_start * torch.sqrt(alpha_prev)
        mean = mean + torch.sqrt((1 - alpha_prev - sigma**2).clamp_min(0.0)) * noise_pred
        return mean + sigma * noise, pred_variance, pred_x_start

    @torch.no_grad()
    def ddim_sample_loop(self, condition, section_counts="ddim300", eta=0.0):
        steps = sorted(self.space_timesteps(self.num_timesteps, section_counts), reverse=True)
        step_pairs = [(step, steps[index + 1] if index + 1 < len(steps) else -1) for index, step in enumerate(steps)]

        reference = condition_reference(condition)
        batch, _, height, width = reference.shape
        image = torch.randn(
            (batch, self.channels, height, width),
            device=self.betas.device,
        )
        pred_x_start = None
        pred_variance = None
        for step, previous_step in tqdm(
            step_pairs,
            desc="ddim sampling loop time step",
            total=len(step_pairs),
        ):
            self_cond = pred_x_start if self.self_condition else None
            image, pred_variance, pred_x_start = self.ddim_sample(
                image,
                torch.full((batch,), step, device=image.device, dtype=torch.long),
                torch.full((batch,), previous_step, device=image.device, dtype=torch.long),
                condition,
                self_cond,
                eta,
            )
            if self.self_condition:
                pred_x_start = pred_x_start.detach()
        return image, pred_variance

    def q_sample(self, x_start, t, noise=None):
        noise = torch.randn_like(x_start) if noise is None else noise
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def p_losses(self, x_start, noise=None, cond=None):
        batch = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch,), device=x_start.device)
        noise = torch.randn_like(x_start) if noise is None else noise
        x_noisy = self.q_sample(x_start, t, noise)

        x_self_cond = None
        if self.self_condition and torch.rand(1).item() < self.self_condition_prob:
            with torch.no_grad():
                x_self_cond = self.model(x_noisy, t, cond=cond)["out"].detach()

        model_out = self.model(x_noisy, t, cond=cond, self_cond=x_self_cond)
        reconstruction = model_out["out"]
        if self.loss_type == "beta_nll":
            loss = self.loss_func(x_start, reconstruction, model_out["variance"], 0.5)
        else:
            loss = self.loss_func(x_start, reconstruction)
        loss = (loss * extract(self.p2_loss_weight, t, loss.shape)).mean()
        return loss, reconstruction

    def forward(self, x, mode="train", *args, **kwargs):
        if mode == "train":
            return self.p_losses(x, *args, **kwargs)
        if mode == "ddim_sample":
            return self.ddim_sample_loop(x, *args, **kwargs)
        raise ValueError("mode must be 'train' or 'ddim_sample'")
