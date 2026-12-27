#!/usr/bin/env python
"""汇总主实验结果，输出 CSV、Markdown 和训练曲线。"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
MAIN_DIR = RESULTS_DIR / "cifar100"
MODEL_ORDER = [
    "resnet18",
    "mobilenet_v3_small",
    "efficientvim_mini",
    "efficientvim_mini_conv",
]


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def load_efficiency() -> dict[str, dict[str, Any]]:
    path = RESULTS_DIR / "efficiency" / "efficiency.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else payload.get("models", [])
    return {row["model"]: row for row in rows}


def md_number(value: Any, spec: str = ".2f") -> str:
    if value is None or value == "":
        return "—"
    return format(float(value), spec)


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总主实验结果并生成 CSV/Markdown")
    parser.parse_args()

    summaries = sorted(MAIN_DIR.glob("*/seed*/summary.json"))
    if not summaries:
        raise SystemExit(f"No summaries found under {MAIN_DIR}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    curve_rows: list[dict[str, Any]] = []

    for summary_path in summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model = summary["model"]
        seed = int(summary["seed"])
        metrics_path = summary_path.parent / "metrics.jsonl"
        metrics = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        epoch_rows = metrics[1:] if len(metrics) > 1 else metrics
        epoch_times = [float(row["train"]["seconds"]) for row in epoch_rows]
        last = metrics[-1]
        grouped[model].append(
            {
                "seed": seed,
                "params": summary["parameters"],
                "test_top1": float(summary["test"]["top1"]),
                "test_top5": float(summary["test"]["top5"]),
                "best_val_top1": float(summary["best_val_top1"]),
                "epoch_time": statistics.mean(epoch_times) if epoch_times else 0.0,
                "final_train_acc": float(last["train"]["acc"]),
                "final_val_top1": float(last["val"]["top1"]),
                "best_epoch": max(metrics, key=lambda row: row["val"]["top1"])["epoch"]
                + 1,
                "num_epochs": len(metrics),
            }
        )
        for row in metrics:
            curve_rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "epoch": int(row["epoch"]) + 1,
                    "lr": float(row["lr"]),
                    "train_loss": float(row["train"]["loss"]),
                    "train_acc": float(row["train"]["acc"]),
                    "val_loss": float(row["val"]["loss"]),
                    "val_top1": float(row["val"]["top1"]),
                    "val_top5": float(row["val"]["top5"]),
                }
            )

    efficiency = load_efficiency()
    models = [m for m in MODEL_ORDER if m in grouped] + sorted(
        set(grouped) - set(MODEL_ORDER)
    )

    table_rows = []
    for model in models:
        runs = grouped[model]
        top1_mean, top1_std = mean_std([r["test_top1"] for r in runs])
        top5_mean, top5_std = mean_std([r["test_top5"] for r in runs])
        val_mean, val_std = mean_std([r["best_val_top1"] for r in runs])
        time_mean, time_std = mean_std([r["epoch_time"] for r in runs])
        final_train_mean, _ = mean_std([r["final_train_acc"] for r in runs])
        final_val_mean, _ = mean_std([r["final_val_top1"] for r in runs])
        eff = efficiency.get(model, {})
        table_rows.append(
            {
                "model": model,
                "n_seeds": len(runs),
                "params": runs[0]["params"],
                "flops_m": eff.get("flops_m", ""),
                "test_top1_mean_pct": round(top1_mean * 100, 2),
                "test_top1_std_pct": round(top1_std * 100, 2),
                "test_top5_mean_pct": round(top5_mean * 100, 2),
                "test_top5_std_pct": round(top5_std * 100, 2),
                "best_val_top1_mean_pct": round(val_mean * 100, 2),
                "best_val_top1_std_pct": round(val_std * 100, 2),
                "epoch_time_mean_s": round(time_mean, 2),
                "epoch_time_std_s": round(time_std, 2),
                "final_train_acc_mean_pct": round(final_train_mean * 100, 2),
                "final_val_top1_mean_pct": round(final_val_mean * 100, 2),
                "latency_b1_ms_median": eff.get("latency_b1_ms_median", ""),
                "throughput_b128_img_s": eff.get("throughput_b128_img_s", ""),
                "peak_training_mem_b128_mb": eff.get("peak_training_mem_b128_mb", ""),
            }
        )

    fieldnames = list(table_rows[0].keys())
    with open(
        RESULTS_DIR / "main_results.csv", "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    md_lines = [
        "| model | seeds | params | FLOPs (M) | Test Top-1 (%) | Test Top-5 (%) | "
        "Best Val Top-1 (%) | Epoch time (s) | Batch-1 latency (ms) | "
        "Throughput b128 (img/s) | Peak train mem (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table_rows:
        md_lines.append(
            f"| {row['model']} | {row['n_seeds']} | {row['params']:,} | "
            f"{md_number(row['flops_m'])} | "
            f"{row['test_top1_mean_pct']:.2f} ± {row['test_top1_std_pct']:.2f} | "
            f"{row['test_top5_mean_pct']:.2f} ± {row['test_top5_std_pct']:.2f} | "
            f"{row['best_val_top1_mean_pct']:.2f} ± "
            f"{row['best_val_top1_std_pct']:.2f} | "
            f"{row['epoch_time_mean_s']:.2f} ± {row['epoch_time_std_s']:.2f} | "
            f"{md_number(row['latency_b1_ms_median'])} | "
            f"{md_number(row['throughput_b128_img_s'], '.0f')} | "
            f"{md_number(row['peak_training_mem_b128_mb'])} |"
        )
    (RESULTS_DIR / "main_results.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    with open(
        RESULTS_DIR / "training_curves.csv", "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)

    print("\n".join(md_lines))
    print(f"\nSaved: {RESULTS_DIR / 'main_results.csv'}")
    print(f"Saved: {RESULTS_DIR / 'main_results.md'}")
    print(f"Saved: {RESULTS_DIR / 'training_curves.csv'}")


if __name__ == "__main__":
    main()
