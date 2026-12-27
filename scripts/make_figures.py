#!/usr/bin/env python
"""从结果文件生成报告图，输出到 results/figures。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
MAIN_RESULTS = RESULTS_DIR / "main_results.csv"
TRAINING_CURVES = RESULTS_DIR / "training_curves.csv"
EFFICIENCY_JSON = RESULTS_DIR / "efficiency" / "efficiency.json"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
FIGURES_DIR = RESULTS_DIR / "figures"

MODEL_ORDER = [
    "resnet18",
    "mobilenet_v3_small",
    "efficientvim_mini",
    "efficientvim_mini_conv",
]
MODEL_LABELS = {
    "resnet18": "ResNet-18",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "efficientvim_mini": "EfficientViM-mini",
    "efficientvim_mini_conv": "EfficientViM-mini (conv ablation)",
}
MODEL_COLORS = {
    "resnet18": "#1f77b4",
    "mobilenet_v3_small": "#ff7f0e",
    "efficientvim_mini": "#2ca02c",
    "efficientvim_mini_conv": "#9467bd",
}


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def model_color(model: str) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    fallback = plt.get_cmap("tab10")
    index = MODEL_ORDER.index(model) + 4 if model in MODEL_ORDER else 10
    return fallback(index % 10)


def ordered_models(models: Sequence[str]) -> list[str]:
    return sorted(
        set(models),
        key=lambda name: (
            MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER),
            name,
        ),
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def save_figure(fig: plt.Figure, name: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {name}")


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plain_log_ticks(ax: plt.Axes) -> None:
    """把对数轴刻度显示成 2、5、10 这样的普通数字。"""
    low, high = ax.get_xlim()
    ticks = []
    for exponent in range(
        math.floor(math.log10(low)) - 1, math.ceil(math.log10(high)) + 1
    ):
        for multiplier in (1, 2, 3, 5):
            value = multiplier * (10**exponent)
            if low <= value <= high:
                ticks.append(value)
    ticks = sorted(set(ticks))
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{value:g}" for value in ticks])
    ax.xaxis.set_minor_locator(NullLocator())


def efficiency_rows() -> dict[str, dict[str, Any]]:
    payload = read_json(EFFICIENCY_JSON)
    if not payload:
        return {}
    rows = payload.get("models", [])
    return {str(row["model"]): row for row in rows}


def main_results_rows() -> list[dict[str, str]]:
    rows = read_csv_rows(MAIN_RESULTS)
    return sorted(
        rows,
        key=lambda row: (
            MODEL_ORDER.index(row["model"])
            if row["model"] in MODEL_ORDER
            else len(MODEL_ORDER),
            row["model"],
        ),
    )


def plot_accuracy_cost(
    output_dir: Path,
    cost_key: str,
    cost_data: dict[str, dict[str, Any]],
    xlabel: str,
    filename: str,
) -> None:
    main_rows = main_results_rows()
    if not main_rows:
        print(f"[skip] {filename}: no main_results.csv")
        return
    points = []
    for row in main_rows:
        model = row["model"]
        cost = to_float(cost_data.get(model, {}).get(cost_key))
        if cost is None:
            continue
        mean = to_float(row.get("test_top1_mean_pct"))
        std = to_float(row.get("test_top1_std_pct"))
        if mean is None:
            continue
        points.append((model, cost, mean, std or 0.0))
    if not points:
        print(f"[skip] {filename}: no matching efficiency rows")
        return

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for model, cost, mean, std in points:
        ax.errorbar(
            cost,
            mean,
            yerr=std,
            fmt="o",
            markersize=6,
            capsize=3,
            color=model_color(model),
            label=model_label(model),
        )
    ax.set_xscale("log")
    plain_log_ticks(ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test Top-1 (%)")
    ax.set_title("Accuracy vs. cost (mean ± std over seeds)")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    save_figure(fig, filename, output_dir)


def plot_accuracy_vs_params(output_dir: Path) -> None:
    rows = main_results_rows()
    if not rows:
        print("[skip] accuracy_vs_params: no main_results.csv")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for row in rows:
        mean = to_float(row.get("test_top1_mean_pct"))
        std = to_float(row.get("test_top1_std_pct")) or 0.0
        params = to_float(row.get("params"))
        if mean is None or params is None:
            continue
        ax.errorbar(
            params / 1e6,
            mean,
            yerr=std,
            fmt="o",
            markersize=6,
            capsize=3,
            color=model_color(row["model"]),
            label=model_label(row["model"]),
        )
    ax.set_xscale("log")
    plain_log_ticks(ax)
    ax.set_xlabel("Parameters (M, log scale)")
    ax.set_ylabel("Test Top-1 (%)")
    ax.set_title("Accuracy vs. parameters (mean ± std over seeds)")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    save_figure(fig, "accuracy_vs_params", output_dir)


def plot_training_curves(output_dir: Path) -> None:
    rows = read_csv_rows(TRAINING_CURVES)
    if not rows:
        print("[skip] training_curves: no training_curves.csv")
        return
    grouped: dict[str, dict[int, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        epoch = int(row["epoch"])
        grouped[row["model"]][epoch].append(
            {
                "train_acc": float(row["train_acc"]),
                "val_top1": float(row["val_top1"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
            }
        )
    models = ordered_models(list(grouped))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    model_handles = []
    for model in models:
        epochs_by_model = grouped[model]
        epochs = sorted(epochs_by_model)
        train_acc = (
            np.asarray(
                [[item["train_acc"] for item in epochs_by_model[e]] for e in epochs]
            )
            * 100.0
        )
        val_top1 = (
            np.asarray(
                [[item["val_top1"] for item in epochs_by_model[e]] for e in epochs]
            )
            * 100.0
        )
        train_loss = np.asarray(
            [[item["train_loss"] for item in epochs_by_model[e]] for e in epochs]
        )
        val_loss = np.asarray(
            [[item["val_loss"] for item in epochs_by_model[e]] for e in epochs]
        )
        color = model_color(model)
        model_handles.append(
            Line2D([0], [0], color=color, lw=1.8, label=model_label(model))
        )

        def mean_std(array: np.ndarray):
            return array.mean(axis=1), (
                array.std(axis=1, ddof=1)
                if array.shape[1] > 1
                else np.zeros(len(array))
            )

        for values, axis, style, alpha in [
            (train_acc, axes[0], "--", 0.65),
            (val_top1, axes[0], "-", 1.0),
            (train_loss, axes[1], "--", 0.65),
            (val_loss, axes[1], "-", 1.0),
        ]:
            mean, std = mean_std(values)
            # 验证集用实线，训练集用虚线。
            axis.plot(epochs, mean, linestyle=style, color=color, alpha=alpha)
            axis.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.10)

    axes[0].set_title("Top-1 accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].set_title("Cross-entropy loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    style_handles = [
        Line2D(
            [0], [0], color="black", lw=1.5, linestyle="-", label="validation (solid)"
        ),
        Line2D(
            [0], [0], color="black", lw=1.5, linestyle="--", label="training (dashed)"
        ),
    ]
    axes[0].legend(handles=model_handles + style_handles, frameon=False, fontsize=7)
    for axis in axes:
        style_axes(axis)
    fig.suptitle("Training curves (mean ± std over seeds)", y=1.02)
    fig.tight_layout()
    save_figure(fig, "training_curves", output_dir)


def plot_batch_scaling(output_dir: Path) -> None:
    payload = read_json(EFFICIENCY_JSON)
    if not payload:
        print("[skip] batch_scaling: no efficiency.json")
        return
    batch_sizes = payload.get("metadata", {}).get("batch_sizes", [1, 32, 128])
    rows = payload.get("models", [])
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for row in rows:
        model = row["model"]
        throughput = [
            to_float(row.get(f"throughput_b{int(batch)}_img_s"))
            for batch in batch_sizes
        ]
        latency = [
            to_float(row.get(f"latency_b{int(batch)}_ms_median"))
            for batch in batch_sizes
        ]
        ax_throughput = axes[0]
        ax_latency = axes[1]
        color = model_color(model)
        if all(value is not None for value in throughput):
            ax_throughput.plot(
                batch_sizes,
                throughput,
                marker="o",
                color=color,
                label=model_label(model),
            )
        if all(value is not None for value in latency):
            ax_latency.plot(
                batch_sizes, latency, marker="o", color=color, label=model_label(model)
            )

    for axis in axes:
        axis.set_xscale("log")
        axis.set_xticks(batch_sizes)
        axis.set_xticklabels([str(batch) for batch in batch_sizes])
        axis.set_xlabel("Batch size (log scale)")
        axis.legend(frameon=False, fontsize=8)
        style_axes(axis)
    axes[0].set_ylabel("Throughput (images/s)")
    axes[0].set_title("Inference throughput")
    axes[1].set_ylabel("Latency (ms, CUDA-event median)")
    axes[1].set_title("Batch latency")
    fig.suptitle("Batch scaling (fp32, 32×32 input)", y=1.02)
    fig.tight_layout()
    save_figure(fig, "batch_scaling", output_dir)


def load_class_names() -> list[str]:
    rows = read_csv_rows(ANALYSIS_DIR / "class_names.csv")
    if not rows:
        return []
    return [row["class_name"] for row in rows]


def plot_confusion_matrices(output_dir: Path) -> None:
    class_names = load_class_names()
    paths = sorted(ANALYSIS_DIR.glob("confusion_normalized_*.npy"))
    if not paths:
        print("[skip] confusion matrices: no analysis outputs")
        return
    for path in paths:
        model = path.stem.replace("confusion_normalized_", "")
        cm = np.load(path)
        masked = np.ma.masked_where(cm <= 0, cm)
        fig, ax = plt.subplots(figsize=(7.2, 6.0))
        vmin = max(1e-5, float(cm[cm > 0].min())) if np.any(cm > 0) else 1e-5
        image = ax.imshow(
            masked,
            cmap="magma",
            norm=LogNorm(vmin=vmin, vmax=1.0),
            interpolation="nearest",
            aspect="auto",
        )
        if class_names and len(class_names) == cm.shape[0]:
            tick_positions = list(range(0, len(class_names), 10))
            labels = [class_names[index] for index in tick_positions]
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(labels, rotation=90, fontsize=5)
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(labels, fontsize=5)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(
            f"{model_label(model)}: normalized confusion matrix\n"
            "(row-normalized; log colour scale)"
        )
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Prediction rate")
        fig.tight_layout()
        save_figure(fig, f"confusion_matrix_{model}", output_dir)


def plot_per_class_accuracy(output_dir: Path) -> None:
    rows = read_csv_rows(ANALYSIS_DIR / "per_class_accuracy_summary.csv")
    if not rows:
        print("[skip] per_class_accuracy: no analysis summary")
        return
    analysis = read_json(ANALYSIS_DIR / "summary.json") or {}
    reference = analysis.get("reference_model", "efficientvim_mini")
    grouped: dict[str, dict[int, tuple]] = defaultdict(dict)
    class_names: dict[int, str] = {}
    for row in rows:
        class_id = int(row["class_id"])
        class_names[class_id] = row["class_name"]
        grouped[row["model"]][class_id] = (
            float(row["mean_accuracy"]) * 100.0,
            float(row["std_accuracy"]) * 100.0,
        )
    models = ordered_models(list(grouped))
    if reference not in grouped:
        reference = models[0]
    order = sorted(
        grouped[reference],
        key=lambda class_id: grouped[reference][class_id][0],
        reverse=True,
    )
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for model in models:
        x = np.arange(len(order))
        y = np.asarray([grouped[model][class_id][0] for class_id in order])
        ax.plot(
            x,
            y,
            marker="o",
            markersize=2,
            linewidth=1.0,
            color=model_color(model),
            label=model_label(model),
        )
    ax.set_xlabel(f"Class (sorted by {model_label(reference)} mean accuracy)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Per-class accuracy (mean over seeds)")
    ax.set_xlim(-1, len(order))
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    tick_positions = list(range(0, len(order), 10))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(
        [class_names[order[index]] for index in tick_positions], rotation=90, fontsize=6
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, "per_class_accuracy", output_dir)


def plot_class_deltas(output_dir: Path) -> None:
    analysis = read_json(ANALYSIS_DIR / "summary.json")
    if not analysis:
        print("[skip] class_deltas: no analysis summary")
        return
    delta_info = analysis.get("delta_vs_strongest_baseline") or {}
    if not delta_info:
        print("[skip] class_deltas: no reference comparison")
        return
    reference = analysis.get("reference_model", "")
    other = delta_info.get("other_model", "")
    selected = list(delta_info.get("largest_losses", [])) + list(
        delta_info.get("largest_gains", [])
    )
    selected.sort(key=lambda item: float(item["delta"]))
    if not selected:
        return
    labels = [item["class_name"] for item in selected]
    values = [float(item["delta"]) * 100.0 for item in selected]
    colors = ["#d62728" if value < 0 else "#2ca02c" for value in values]
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    y = np.arange(len(selected))
    ax.barh(y, values, color=colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(
        "Accuracy difference (percentage points): "
        f"{model_label(reference)} − {model_label(other)}"
    )
    ax.set_title(
        f"Largest per-class changes: {model_label(reference)} vs. {model_label(other)}"
    )
    style_axes(ax)
    fig.tight_layout()
    save_figure(fig, "class_deltas", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="results/figures",
        help="figure output directory (relative to project root)",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 120,
            "savefig.bbox": "tight",
        }
    )

    efficiency = efficiency_rows()
    plot_accuracy_vs_params(output_dir)
    plot_accuracy_cost(
        output_dir,
        "flops_m",
        efficiency,
        "FLOPs (M, log scale, official fvcore convention)",
        "accuracy_vs_flops",
    )
    plot_accuracy_cost(
        output_dir,
        "latency_b1_ms_median",
        efficiency,
        "Batch-1 latency (ms, log scale)",
        "accuracy_vs_latency",
    )
    plot_training_curves(output_dir)
    plot_batch_scaling(output_dir)
    plot_confusion_matrices(output_dir)
    plot_per_class_accuracy(output_dir)
    plot_class_deltas(output_dir)
    print(f"Figures saved under {output_dir}")


if __name__ == "__main__":
    main()
