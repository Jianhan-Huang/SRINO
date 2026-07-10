from __future__ import annotations

import csv
import os

import numpy as np
from scipy.io import savemat

from utils.metric import metric_names_with_std


def save_metric_outputs(output_dir: str, metric_names: tuple[str, ...], records: list[dict[str, float]]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    summary_names = metric_names_with_std(metric_names)

    with open(os.path.join(output_dir, "metrics_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("index", *metric_names))
        for index, record in enumerate(records):
            writer.writerow((index, *[f"{record[name]:.12g}" for name in metric_names]))

    means = {name: float(np.mean([record[name] for record in records])) for name in metric_names}
    stds = {
        name: float(np.std([record[name] for record in records], ddof=1)) if len(records) > 1 else 0.0
        for name in metric_names
    }
    summary_values = []
    for name in metric_names:
        summary_values.extend((means[name], stds[name]))

    with open(os.path.join(output_dir, "metrics_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(summary_names)
        writer.writerow([f"{value:.12g}" for value in summary_values])

    with open(os.path.join(output_dir, "metrics_summary.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(summary_names) + "\n")
        f.write(" ".join(f"{value:.12g}" for value in summary_values) + "\n")

    per_image = np.array([[record[name] for name in metric_names] for record in records], dtype=np.float64)
    savemat(
        os.path.join(output_dir, "metrics_summary.mat"),
        {
            "per_image_metrics": per_image,
            "summary_metrics": np.array(summary_values, dtype=np.float64).reshape(1, -1),
            "metric_names": np.array(metric_names, dtype="U"),
            "summary_names": np.array(summary_names, dtype="U"),
        },
    )
