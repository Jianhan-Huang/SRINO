import numpy as np
import torch
import torch.utils.data as data


class PanDataset(data.Dataset):
    def __init__(
        self,
        h5_file,
        *,
        full_res=False,
        division=2047.0,
        data_range=(0.0, 1.0),
        channels=None,
    ):
        super().__init__()
        self.full_res = full_res
        self.data_range = tuple(float(v) for v in data_range)
        if len(self.data_range) != 2 or self.data_range[0] >= self.data_range[1]:
            raise ValueError("data_range must contain two ascending values.")
        if division <= 0:
            raise ValueError("division must be positive.")

        required_keys = ("pan", "ms", "lms") if full_res else ("pan", "ms", "lms", "gt")
        missing = [key for key in required_keys if key not in h5_file]
        if missing:
            raise KeyError(f"H5 file is missing required key(s): {', '.join(missing)}")

        self.pan = self._read_array(h5_file, "pan")
        self.ms = self._read_array(h5_file, "ms")
        self.lms = self._read_array(h5_file, "lms")
        if not full_res:
            self.gt = self._read_array(h5_file, "gt")

        self._validate_shapes(channels)
        self.size = self.ms.shape[0]

        self.pan = self._normalize(self.pan, division, self.data_range)
        self.ms = self._normalize(self.ms, division, self.data_range)
        self.lms = self._normalize(self.lms, division, self.data_range)
        if not full_res:
            self.gt = self._normalize(self.gt, division, self.data_range)

    @staticmethod
    def _read_array(h5_file, key):
        array = np.asarray(h5_file[key], dtype=np.float32)
        if array.ndim != 4:
            raise ValueError(f"H5 key '{key}' must be 4D [N, C, H, W], got shape {array.shape}.")
        return array

    @staticmethod
    def _normalize(x, division, data_range):
        lo, hi = data_range
        return torch.as_tensor(x, dtype=torch.float32) / division * (hi - lo) + lo

    def _validate_shapes(self, channels):
        arrays = {"pan": self.pan, "ms": self.ms, "lms": self.lms}
        if hasattr(self, "gt"):
            arrays["gt"] = self.gt

        sample_counts = {name: arr.shape[0] for name, arr in arrays.items()}
        if len(set(sample_counts.values())) != 1:
            raise ValueError(f"H5 sample counts do not match: {sample_counts}")
        if self.pan.shape[1] != 1:
            raise ValueError(f"PAN channel count must be 1, got {self.pan.shape[1]}.")
        for name in ("ms", "lms", "gt"):
            if hasattr(self, name):
                arr = getattr(self, name)
                if channels is not None and arr.shape[1] != channels:
                    raise ValueError(f"{name} channel count must be {channels}, got {arr.shape[1]}.")
        if hasattr(self, "gt") and self.gt.shape[2:] != self.lms.shape[2:]:
            raise ValueError(
                f"gt and lms spatial shapes must match, got {self.gt.shape[2:]} and {self.lms.shape[2:]}."
            )
        if self.pan.shape[2:] != self.lms.shape[2:]:
            raise ValueError(
                f"pan and lms spatial shapes must match, got {self.pan.shape[2:]} and {self.lms.shape[2:]}."
            )

    def __getitem__(self, item):
        dict_data = {
            "pan": self.pan[item],
            "ms": self.ms[item],
            "lms": self.lms[item],
        }
        if hasattr(self, "gt"):
            dict_data["gt"] = self.gt[item]
        return dict_data

    def __len__(self):
        return self.size

    def __repr__(self):
        mode = "full-resolution" if self.full_res else "reduced-resolution"
        return f"PanDataset(num={self.size}, mode={mode}, data_range={self.data_range})"
