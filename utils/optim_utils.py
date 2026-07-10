import torch
from torch import nn


class EmaUpdater:
    def __init__(
        self,
        model: nn.Module,
        ema_model: nn.Module,
        decay: float = 0.9999,
        start_iter: int = 0,
    ) -> None:
        self.model = model
        self.ema_model = ema_model
        self.decay = decay
        self.start_iter = start_iter

    @torch.no_grad()
    def update(self, iteration: int) -> None:
        use_ema = iteration > self.start_iter
        for parameter, ema_parameter in zip(
            self.model.model.parameters(),
            self.ema_model.model.parameters(),
        ):
            if use_ema:
                ema_parameter.lerp_(parameter, 1 - self.decay)
            else:
                ema_parameter.copy_(parameter)

    @property
    def ema_state_dict(self):
        return self.ema_model.model.state_dict()
