import csv
import json
import math
import time
from pathlib import Path


class BatchLogger:
    def __init__(self, path, append=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = [
            "time", "epoch", "batch", "global_step", "base_qp", "lambda_task",
            "loss", "bpp", "feature_mse", "feature_similarity_pct", "grad_norm", "lr",
        ]
        exists = self.path.is_file() and self.path.stat().st_size > 0
        self.file = self.path.open("a" if append else "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)
        if not (append and exists):
            self.writer.writeheader()
            self.file.flush()

    def log(self, row):
        payload = {key: row.get(key, "") for key in self.fieldnames}
        payload["time"] = payload.get("time") or time.strftime("%Y-%m-%d %H:%M:%S")
        self.writer.writerow(payload)
        self.file.flush()

    def close(self):
        self.file.close()


class OptionalComet:
    def __init__(self, enabled, project_name, experiment_name, params):
        self.exp = None
        if not enabled:
            return
        try:
            from comet_ml import Experiment
            self.exp = Experiment(project_name=project_name, auto_output_logging="simple")
            self.exp.set_name(experiment_name)
            self.exp.log_parameters(params)
        except Exception as exc:
            print(f"[WARN] Comet disabled: {exc}")
            self.exp = None

    def log_batch(self, metrics, step, epoch):
        if self.exp is not None:
            self.exp.log_metrics(metrics, step=step, epoch=epoch)

    def log_epoch(self, metrics, epoch):
        if self.exp is not None:
            self.exp.log_metrics(metrics, epoch=epoch)

    def log_asset(self, path):
        if self.exp is not None and Path(path).is_file():
            self.exp.log_asset(str(path))

    def end(self):
        if self.exp is not None:
            self.exp.end()


def save_history(history, json_path, csv_path):
    Path(json_path).write_text(json.dumps(history, indent=2), encoding="utf-8")
    if not history:
        return
    fields = sorted({key for row in history for key in row})
    with Path(csv_path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def plot_curves(history, output_dir):
    if not history:
        return []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [x["epoch"] for x in history]
    plots = []

    def draw(filename, train_key, val_key, ylabel, title):
        path = output_dir / filename
        fig = plt.figure(figsize=(8, 5))
        plt.plot(epochs, [x.get(train_key, math.nan) for x in history], marker="o", label="train")
        plt.plot(epochs, [x.get(val_key, math.nan) for x in history], marker="s", label="validation")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        plots.append(path)

    draw("curve_loss.png", "loss", "val_loss", "R + lambda*FeatureMSE", "Training / Validation Loss")
    draw(
        "curve_accuracy_proxy.png", "feature_similarity_pct", "val_feature_similarity_pct",
        "Cosine similarity (%)", "Feature Accuracy Proxy (not mAP)",
    )
    draw("curve_feature_mse.png", "feature_mse", "val_feature_mse", "Feature MSE", "Feature Distortion")
    draw("curve_bpp.png", "bpp", "val_bpp", "Estimated BPP", "Estimated Rate")
    return plots
