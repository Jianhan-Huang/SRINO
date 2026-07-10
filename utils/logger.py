import logging
import os
import sys

from torch.utils.tensorboard import SummaryWriter


class TensorboardLogger:
    def __init__(self, tensorboard_dir: str, log_path: str) -> None:
        os.makedirs(tensorboard_dir, exist_ok=True)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.writer = SummaryWriter(tensorboard_dir)
        self.logger = logging.getLogger(f"SRINO.{os.path.abspath(log_path)}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False
        self.logger.handlers.clear()

        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(logging.INFO)
        stream_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(stream_handler)

    def print(self, message: str, level: int = logging.INFO) -> None:
        self.logger.log(level, message)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, tag: str, values: dict, step: int) -> None:
        for name, value in values.items():
            self.writer.add_scalar(f"{tag}/{name}", value, step)

    def close(self) -> None:
        self.writer.close()
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
