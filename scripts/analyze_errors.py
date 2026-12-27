#!/usr/bin/env python
"""导出测试集预测，分析逐类/粗类准确率和混淆矩阵（只用于最终报告）。"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import statistics
from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from efficientvim_course.data import build_transform
from efficientvim_course.models import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = [
    "resnet18",
    "mobilenet_v3_small",
    "efficientvim_mini",
    "efficientvim_mini_conv",
]
ABLATION_MODEL = "efficientvim_mini_conv"


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def model_sort_key(name: str) -> tuple[int, str]:
    return (MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER), name)


def write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]
) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(fieldnames), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def load_summaries(
    results_dir: Path,
    only_models: Sequence[str] | None,
    only_seeds: Sequence[int] | None,
) -> OrderedDict[str, dict[int, dict[str, Any]]]:
    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    for summary_path in sorted(results_dir.glob("*/seed*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model = str(summary["model"])
        seed = int(summary["seed"])
        if only_models and model not in only_models:
            continue
        if only_seeds and seed not in only_seeds:
            continue
        summary["_summary_path"] = str(summary_path)
        grouped.setdefault(model, {})[seed] = summary

    if not grouped:
        raise SystemExit(f"No summaries found under {results_dir}")

    ordered: OrderedDict[str, dict[int, dict[str, Any]]] = OrderedDict()
    for model in sorted(grouped, key=model_sort_key):
        ordered[model] = OrderedDict(sorted(grouped[model].items()))
    return ordered


def load_class_info(
    data_root: Path, fine_names_from_dataset: Sequence[str]
) -> tuple[list[str], list[str], np.ndarray | None]:
    """读取类别名和细类到粗类的映射。"""
    fine_names = list(fine_names_from_dataset)
    coarse_names: list[str] = []
    mapping: np.ndarray | None = None
    base = data_root / "cifar-100-python"
    meta_path = base / "meta"
    test_path = base / "test"
    try:
        with open(meta_path, "rb") as handle:
            meta = pickle.load(handle, encoding="latin1")
        fine_names = [str(name) for name in meta["fine_label_names"]]
        coarse_names = [str(name) for name in meta["coarse_label_names"]]
        with open(test_path, "rb") as handle:
            test_batch = pickle.load(handle, encoding="latin1")
        mapping_arr = np.full(len(fine_names), -1, dtype=np.int64)
        for fine, coarse in zip(
            test_batch["fine_labels"], test_batch["coarse_labels"], strict=True
        ):
            mapping_arr[int(fine)] = int(coarse)
        if np.all(mapping_arr >= 0):
            mapping = mapping_arr
        else:
            print(
                "[warn] some fine classes have no coarse mapping; "
                "superclass analysis will be skipped"
            )
    except Exception as exc:  # noqa: BLE001
        print(
            f"[warn] could not read CIFAR-100 metadata ({exc}); skipping superclasses"
        )
    if len(fine_names) != len(fine_names_from_dataset):
        # 解析失败时使用 torchvision 的类别名。
        fine_names = list(fine_names_from_dataset)
    return fine_names, coarse_names, mapping


def load_model_checkpoint(
    model: torch.nn.Module, summary: dict[str, Any], device: torch.device
) -> None:
    summary_path = Path(summary["_summary_path"])
    checkpoint_path = summary.get("checkpoint")
    candidates = []
    if checkpoint_path:
        candidates.append(resolve_path(checkpoint_path))
    candidates.append(summary_path.parent / "best.pth")
    candidates.append(summary_path.parent / "last.pth")
    chosen = next((path for path in candidates if Path(path).exists()), None)
    if chosen is None:
        raise FileNotFoundError(f"no checkpoint found for {summary_path}")
    try:
        checkpoint = torch.load(chosen, map_location=device, weights_only=False)
    except TypeError:  # 兼容旧版 PyTorch。
        checkpoint = torch.load(chosen, map_location=device)
    state = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state)


@torch.no_grad()
def infer_test(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_parts: list[np.ndarray] = []
    labels_parts: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        logits_parts.append(logits.detach().float().cpu().numpy())
        labels_parts.append(labels.numpy())
    logits = np.concatenate(logits_parts, axis=0)
    labels = np.concatenate(labels_parts, axis=0).astype(np.int64)
    return logits, labels


def per_class_stats(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    correct = np.zeros(num_classes, dtype=np.int64)
    total = np.zeros(num_classes, dtype=np.int64)
    for cls in range(num_classes):
        mask = y_true == cls
        total[cls] = int(mask.sum())
        correct[cls] = int((y_pred[mask] == cls).sum())
    return correct, total


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    flat = y_true.astype(np.int64) * num_classes + y_pred.astype(np.int64)
    counts = np.bincount(flat, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes).astype(np.int64)


def build_predictions_dir(output_dir: Path) -> Path:
    path = output_dir / "predictions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default="results/cifar100",
        help="root containing <model>/seed<k>/summary.json",
    )
    parser.add_argument(
        "--output-dir", default="results/analysis", help="analysis output directory"
    )
    parser.add_argument(
        "--models", nargs="+", default=None, help="restrict to these model names"
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None, help="restrict to these seeds"
    )
    parser.add_argument(
        "--reference",
        default="efficientvim_mini",
        help="main model used for per-class delta comparisons",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    results_dir = resolve_path(args.results_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = build_predictions_dir(output_dir)

    device = torch.device(args.device)
    summaries = load_summaries(results_dir, args.models, args.seeds)

    first_model = next(iter(summaries))
    first_summary = next(iter(summaries[first_model].values()))
    config = first_summary.get("config", {})
    data_config = config.get("data", {})
    num_classes = int(data_config.get("num_classes", 100))
    data_root = resolve_path(data_config.get("root", "data"))

    # 只使用官方测试集，做最终报告分析。
    test_dataset = datasets.CIFAR100(
        root=str(data_root),
        train=False,
        download=False,
        transform=build_transform(False),
    )
    if len(test_dataset.classes) != num_classes:
        raise RuntimeError(
            f"num_classes={num_classes} does not match {len(test_dataset.classes)} "
            "classes in the test dataset"
        )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    fine_names, coarse_names, fine_to_coarse = load_class_info(
        data_root, test_dataset.classes
    )
    num_coarse = len(coarse_names) if fine_to_coarse is not None else 0

    class_name_rows = []
    for class_id, class_name in enumerate(fine_names):
        superclass_id = (
            int(fine_to_coarse[class_id]) if fine_to_coarse is not None else ""
        )
        superclass_name = (
            coarse_names[superclass_id]
            if superclass_id != "" and int(superclass_id) < len(coarse_names)
            else ""
        )
        class_name_rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "superclass_id": superclass_id,
                "superclass_name": superclass_name,
            }
        )
    write_csv(
        output_dir / "class_names.csv",
        ["class_id", "class_name", "superclass_id", "superclass_name"],
        class_name_rows,
    )

    per_class_long_rows: list[dict[str, Any]] = []
    per_superclass_long_rows: list[dict[str, Any]] = []
    per_class_means: dict[str, np.ndarray] = {}
    per_class_stds: dict[str, np.ndarray] = {}
    per_superclass_means: dict[str, np.ndarray] = {}
    top_confusion_rows: list[dict[str, Any]] = []
    model_overall: dict[str, dict[str, Any]] = {}

    for model_name, seed_summaries in summaries.items():
        print(f"[analyze] {model_name} seeds={list(seed_summaries)}", flush=True)
        model = build_model(model_name, num_classes=num_classes).to(device)
        class_acc_rows: list[np.ndarray] = []
        super_acc_rows: list[np.ndarray] = []
        confusion_list: list[np.ndarray] = []
        seed_top1: list[float] = []

        for seed, summary in seed_summaries.items():
            load_model_checkpoint(model, summary, device)
            logits, y_true = infer_test(model, test_loader, device)
            y_pred = logits.argmax(axis=1).astype(np.int64)
            top1 = float((y_pred == y_true).mean())
            reference_top1 = float(summary["test"]["top1"])
            if abs(top1 - reference_top1) > 1e-6:
                raise RuntimeError(
                    f"{model_name} seed{seed}: recomputed test top1 {top1:.6f} "
                    f"does not match summary.json {reference_top1:.6f}. Check that "
                    "the same checkpoint and test transform are used."
                )
            seed_top1.append(top1)

            np.savez_compressed(
                predictions_dir / f"{model_name}_seed{seed}.npz",
                logits=logits.astype(np.float32),
                y_true=y_true.astype(np.int16),
                y_pred=y_pred.astype(np.int16),
            )

            correct, total = per_class_stats(y_true, y_pred, num_classes)
            class_acc = correct / np.maximum(total, 1)
            class_acc_rows.append(class_acc)
            for cls in range(num_classes):
                per_class_long_rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "class_id": cls,
                        "class_name": fine_names[cls],
                        "correct": int(correct[cls]),
                        "total": int(total[cls]),
                        "accuracy": round(float(class_acc[cls]), 6),
                    }
                )

            confusion = confusion_counts(y_true, y_pred, num_classes)
            confusion_list.append(confusion)

            if fine_to_coarse is not None:
                coarse_true = fine_to_coarse[y_true]
                coarse_correct = np.zeros(num_coarse, dtype=np.int64)
                coarse_total = np.zeros(num_coarse, dtype=np.int64)
                for coarse_id in range(num_coarse):
                    mask = coarse_true == coarse_id
                    coarse_total[coarse_id] = int(mask.sum())
                    coarse_correct[coarse_id] = int(
                        (y_pred[mask] == y_true[mask]).sum()
                    )
                coarse_acc = coarse_correct / np.maximum(coarse_total, 1)
                super_acc_rows.append(coarse_acc)
                for coarse_id in range(num_coarse):
                    per_superclass_long_rows.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "superclass_id": coarse_id,
                            "superclass_name": (
                                coarse_names[coarse_id]
                                if coarse_id < len(coarse_names)
                                else str(coarse_id)
                            ),
                            "correct": int(coarse_correct[coarse_id]),
                            "total": int(coarse_total[coarse_id]),
                            "accuracy": round(float(coarse_acc[coarse_id]), 6),
                        }
                    )

            print(
                f"  seed{seed}: test top1={top1:.4f} matches summary; "
                f"predictions saved",
                flush=True,
            )

        class_acc_array = np.stack(class_acc_rows, axis=0)
        class_mean = class_acc_array.mean(axis=0)
        class_std = (
            class_acc_array.std(axis=0, ddof=1)
            if len(class_acc_array) > 1
            else np.zeros(num_classes)
        )
        per_class_means[model_name] = class_mean
        per_class_stds[model_name] = class_std

        confusion_sum = np.sum(confusion_list, axis=0)
        row_sums = confusion_sum.sum(axis=1, keepdims=True)
        confusion_norm = confusion_sum / np.maximum(row_sums, 1)
        np.save(output_dir / f"confusion_counts_{model_name}.npy", confusion_sum)
        np.save(output_dir / f"confusion_normalized_{model_name}.npy", confusion_norm)
        with open(
            output_dir / f"confusion_normalized_{model_name}.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["true\\pred"] + fine_names)
            for true_id in range(num_classes):
                writer.writerow(
                    [fine_names[true_id]]
                    + [
                        f"{confusion_norm[true_id, pred_id]:.6f}"
                        for pred_id in range(num_classes)
                    ]
                )

        if super_acc_rows:
            super_array = np.stack(super_acc_rows, axis=0)
            per_superclass_means[model_name] = super_array.mean(axis=0)

        # 统计除对角线外最常见的混淆类对。
        off_diagonal = []
        for true_id in range(num_classes):
            total_true = int(confusion_sum[true_id].sum())
            for pred_id in range(num_classes):
                if true_id == pred_id:
                    continue
                count = int(confusion_sum[true_id, pred_id])
                if count == 0:
                    continue
                off_diagonal.append((count, true_id, pred_id, total_true))
        off_diagonal.sort(reverse=True)
        model_confusions = []
        for rank, (count, true_id, pred_id, total_true) in enumerate(
            off_diagonal[:20], start=1
        ):
            row = {
                "model": model_name,
                "rank": rank,
                "true_id": true_id,
                "true_name": fine_names[true_id],
                "pred_id": pred_id,
                "pred_name": fine_names[pred_id],
                "count_all_seeds": count,
                "mean_count": round(count / len(class_acc_rows), 4),
                "rate_of_true_class": round(count / max(total_true, 1), 6),
            }
            top_confusion_rows.append(row)
            model_confusions.append(row)

        worst = sorted(
            [
                {
                    "class_id": int(class_id),
                    "class_name": fine_names[class_id],
                    "mean_accuracy": round(float(class_mean[class_id]), 6),
                }
                for class_id in range(num_classes)
            ],
            key=lambda item: item["mean_accuracy"],
        )[:10]
        model_overall[model_name] = {
            "seeds": list(seed_summaries),
            "n_seeds": len(seed_summaries),
            "test_top1_mean": round(float(statistics.mean(seed_top1)), 6),
            "test_top1_std": round(float(statistics.stdev(seed_top1)), 6)
            if len(seed_top1) > 1
            else 0.0,
            "best_val_top1_mean": round(
                float(
                    statistics.mean(
                        float(s["best_val_top1"]) for s in seed_summaries.values()
                    )
                ),
                6,
            ),
            "worst_classes": worst,
            "top_confusions": model_confusions[:10],
        }

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 汇总多个种子的逐类准确率。
    class_summary_rows: list[dict[str, Any]] = []
    for model_name in summaries:
        mean = per_class_means[model_name]
        std = per_class_stds[model_name]
        for cls in range(num_classes):
            class_summary_rows.append(
                {
                    "model": model_name,
                    "class_id": cls,
                    "class_name": fine_names[cls],
                    "mean_accuracy": round(float(mean[cls]), 6),
                    "std_accuracy": round(float(std[cls]), 6),
                    "n_seeds": int(len(summaries[model_name])),
                }
            )
    write_csv(
        output_dir / "per_class_accuracy_summary.csv",
        ["model", "class_id", "class_name", "mean_accuracy", "std_accuracy", "n_seeds"],
        class_summary_rows,
    )
    write_csv(
        output_dir / "per_class_accuracy.csv",
        ["model", "seed", "class_id", "class_name", "correct", "total", "accuracy"],
        per_class_long_rows,
    )

    if per_superclass_long_rows:
        write_csv(
            output_dir / "per_superclass_accuracy.csv",
            [
                "model",
                "seed",
                "superclass_id",
                "superclass_name",
                "correct",
                "total",
                "accuracy",
            ],
            per_superclass_long_rows,
        )
        superclass_summary_rows = []
        for model_name in summaries:
            mean = per_superclass_means[model_name]
            for coarse_id in range(num_coarse):
                superclass_summary_rows.append(
                    {
                        "model": model_name,
                        "superclass_id": coarse_id,
                        "superclass_name": (
                            coarse_names[coarse_id]
                            if coarse_id < len(coarse_names)
                            else str(coarse_id)
                        ),
                        "mean_accuracy": round(float(mean[coarse_id]), 6),
                        "n_seeds": int(len(summaries[model_name])),
                    }
                )
        write_csv(
            output_dir / "per_superclass_accuracy_summary.csv",
            ["model", "superclass_id", "superclass_name", "mean_accuracy", "n_seeds"],
            superclass_summary_rows,
        )

    write_csv(
        output_dir / "top_confusions.csv",
        [
            "model",
            "rank",
            "true_id",
            "true_name",
            "pred_id",
            "pred_name",
            "count_all_seeds",
            "mean_count",
            "rate_of_true_class",
        ],
        top_confusion_rows,
    )

    # 与参考模型做逐类对比。
    reference = args.reference
    if reference not in per_class_means:
        reference = next(iter(per_class_means))
        print(f"[warn] requested reference not found; using {reference}")
    other_models = [name for name in per_class_means if name != reference]
    comparison_rows = []
    for cls in range(num_classes):
        row: dict[str, Any] = {
            "class_id": cls,
            "class_name": fine_names[cls],
        }
        for model_name in per_class_means:
            row[f"{model_name}_mean"] = round(
                float(per_class_means[model_name][cls]), 6
            )
            row[f"{model_name}_std"] = round(float(per_class_stds[model_name][cls]), 6)
        for other in other_models:
            row[f"delta_{reference}_vs_{other}"] = round(
                float(per_class_means[reference][cls] - per_class_means[other][cls]), 6
            )
        comparison_rows.append(row)
    comparison_fields = ["class_id", "class_name"]
    for model_name in per_class_means:
        comparison_fields += [f"{model_name}_mean", f"{model_name}_std"]
    for other in other_models:
        comparison_fields.append(f"delta_{reference}_vs_{other}")
    write_csv(
        output_dir / "per_class_comparison.csv", comparison_fields, comparison_rows
    )

    # 选择主基线：最强且不是参考模型或消融模型。
    baselines = [
        name for name in per_class_means if name != reference and name != ABLATION_MODEL
    ]
    strongest_baseline = None
    if baselines:
        strongest_baseline = max(
            baselines, key=lambda name: float(model_overall[name]["test_top1_mean"])
        )
    delta_info: dict[str, Any] = {}
    for other in other_models:
        delta_rows = [
            {
                "class_id": cls,
                "class_name": fine_names[cls],
                "reference_mean": round(float(per_class_means[reference][cls]), 6),
                "other_mean": round(float(per_class_means[other][cls]), 6),
                "delta": round(
                    float(
                        per_class_means[reference][cls] - per_class_means[other][cls]
                    ),
                    6,
                ),
            }
            for cls in range(num_classes)
        ]
        delta_rows.sort(key=lambda item: item["delta"], reverse=True)
        delta_file = output_dir / f"class_deltas_{reference}_vs_{other}.csv"
        write_csv(
            delta_file,
            ["class_id", "class_name", "reference_mean", "other_mean", "delta"],
            delta_rows,
        )
        if other == strongest_baseline:
            delta_info = {
                "other_model": other,
                "largest_gains": delta_rows[:10],
                "largest_losses": list(reversed(delta_rows[-10:])),
            }

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol": {
            "split": "official CIFAR-100 test split (10000 images)",
            "checkpoint": "validation-selected best.pth per run",
            "test_used_for_model_selection": False,
            "note": "Test split is used only for final reporting analysis.",
        },
        "reference_model": reference,
        "strongest_baseline": strongest_baseline,
        "models": model_overall,
        "delta_vs_strongest_baseline": delta_info,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Saved analysis outputs under {output_dir}")
    print("Test split was used only for final reporting; no model selection.")


if __name__ == "__main__":
    main()
