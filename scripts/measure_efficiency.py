#!/usr/bin/env python
"""测量参数量、FLOPs、延迟、吞吐、显存和训练时间，输出到 results/efficiency。"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model  # noqa: E402

DEFAULT_MODELS = [
    "resnet18",
    "mobilenet_v3_small",
    "efficientvim_mini",
    "efficientvim_mini_conv",
]
INPUT_SHAPE = (3, 32, 32)
NUM_CLASSES = 100
BATCH_SIZES = (1, 32, 128)
TRAIN_BATCH_SIZE = 128
WARMUP_ITERS = 50
BENCHMARK_ITERS = {1: 200, 32: 100, 128: 50}
GPU_WARMUP_ITERS = 30
BENCHMARK_REPEATS = 3

# 与官方 EfficientViM.flops 口径一致：只统计主要算子，忽略逐元素操作和池化。
IGNORED_OPS = {
    name: None
    for name in [
        "aten::silu",
        "aten::neg",
        "aten::exp",
        "aten::flip",
        "aten::softmax",
        "aten::sigmoid",
        "aten::mul",
        "aten::add",
        "aten::mean",
        "aten::var",
        "aten::sub",
        "aten::sqrt",
        "aten::div",
        "aten::rsub",
        "aten::adaptive_avg_pool1d",
        "aten::max_pool2d",
        "aten::hardswish",
        "aten::hardswish_",
        "aten::hardsigmoid",
        "aten::hardsigmoid_",
        "aten::dropout",
        "aten::dropout_",
        "aten::relu",
        "aten::relu_",
        "aten::add_",
        "aten::mul_",
        "aten::flatten",
        "aten::view",
        "aten::reshape",
        "aten::permute",
        "aten::transpose",
        "aten::contiguous",
    ]
}

SCALAR_FIELDS = [
    "model",
    "params",
    "flops_m",
    "peak_inference_mem_b1_mb",
    "peak_inference_mem_b32_mb",
    "peak_inference_mem_b128_mb",
    "peak_training_mem_b128_mb",
    "latency_b1_ms_median",
    "latency_b1_ms_p95",
    "latency_b32_ms_median",
    "latency_b32_ms_p95",
    "latency_b128_ms_median",
    "latency_b128_ms_p95",
    "throughput_b1_img_s",
    "throughput_b32_img_s",
    "throughput_b128_img_s",
    "train_epoch_seconds_mean",
    "train_epoch_seconds_std",
    "train_total_seconds_mean",
    "train_n_seeds",
]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available; efficiency measurements must run on the GPU."
        )
    return torch.device("cuda")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def warm_up_gpu(device: torch.device, iterations: int = GPU_WARMUP_ITERS) -> None:
    """用大矩阵乘法预热 GPU 时钟。"""
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)
    for _ in range(iterations):
        c = a @ b
    sync(device)
    del a, b, c
    torch.cuda.empty_cache()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model: nn.Module, device: torch.device) -> Dict[str, Any]:
    """返回 FLOPs（百万）、分项统计和未计入算子。"""
    try:
        from fvcore.nn import flop_count
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("fvcore is required: pip install fvcore") from exc

    was_training = model.training
    model.eval()
    dummy = torch.randn(1, *INPUT_SHAPE, device=device)
    with torch.no_grad():
        gflops, unsupported = flop_count(
            model=model, inputs=(dummy,), supported_ops=IGNORED_OPS
        )
    model.train(was_training)
    del dummy
    sync(device)
    # fvcore 以 giga 为单位计数（1 MAC 记 1 FLOP）。
    by_op = {name: float(value) * 1000.0 for name, value in gflops.items()}
    return {
        "flops_m": float(sum(gflops.values()) * 1000.0),
        "flops_by_op_m": by_op,
        "flops_ignored_ops": dict(unsupported) if unsupported else {},
    }


def benchmark_latency(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    warmup: int = WARMUP_ITERS,
    iters: int = 100,
    repeats: int = BENCHMARK_REPEATS,
) -> Dict[str, float]:
    """测量延迟（CUDA event）中位数、p95 和吞吐。"""
    model.eval()
    x = torch.randn(batch_size, *INPUT_SHAPE, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        sync(device)
        median_ms = []
        p95_ms = []
        throughputs = []
        for _ in range(repeats):
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                starts[i].record()
                model(x)
                ends[i].record()
            sync(device)
            latencies = [
                start.elapsed_time(end) for start, end in zip(starts, ends)
            ]
            median_ms.append(float(np.median(latencies)))
            p95_ms.append(float(np.percentile(latencies, 95)))
            sync(device)
            start = time.perf_counter()
            for _ in range(iters):
                model(x)
            sync(device)
            total = time.perf_counter() - start
            throughputs.append(float(batch_size * iters / total))
    del x
    return {
        "median_ms": float(np.median(median_ms)),
        "p95_ms": float(np.median(p95_ms)),
        "throughput_img_s": float(np.median(throughputs)),
    }


def peak_inference_memory_mb(
    model: nn.Module, device: torch.device, batch_size: int
) -> float:
    model.eval()
    x = torch.randn(batch_size, *INPUT_SHAPE, device=device)
    sync(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        model(x)
    sync(device)
    peak = torch.cuda.max_memory_allocated(device)
    del x
    return float(peak / (1024**2))


def peak_training_memory_mb(model_name: str, device: torch.device) -> float:
    """测量一个完整 AdamW 训练步的显存峰值。"""
    model = build_model(model_name, num_classes=NUM_CLASSES).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    x = torch.randn(TRAIN_BATCH_SIZE, *INPUT_SHAPE, device=device)
    y = torch.randint(0, NUM_CLASSES, (TRAIN_BATCH_SIZE,), device=device)

    # 先跑一步，分配优化器状态。
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    sync(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    # 重置峰值统计，再跑一个完整训练步。
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    sync(device)
    peak = torch.cuda.max_memory_allocated(device)
    del model, optimizer, criterion, x, y, loss
    gc.collect()
    torch.cuda.empty_cache()
    return float(peak / (1024**2))


def collect_training_time(model_name: str) -> Dict[str, Optional[float]]:
    """从 metrics.jsonl 汇总每个种子的训练时间（去掉首 epoch）。"""
    model_dir = PROJECT_ROOT / "results" / "cifar100" / model_name
    per_seed: List[float] = []
    totals: List[float] = []
    for metrics_path in sorted(model_dir.glob("seed*/metrics.jsonl")):
        rows = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            continue
        epoch_rows = rows[1:] if len(rows) > 1 else rows
        seconds = [float(row["train"]["seconds"]) for row in epoch_rows]
        if seconds:
            per_seed.append(statistics.mean(seconds))
            totals.append(float(sum(seconds)))
    if not per_seed:
        return {
            "train_epoch_seconds_mean": None,
            "train_epoch_seconds_std": None,
            "train_total_seconds_mean": None,
            "train_n_seeds": 0,
        }
    return {
        "train_epoch_seconds_mean": float(statistics.mean(per_seed)),
        "train_epoch_seconds_std": float(statistics.stdev(per_seed))
        if len(per_seed) > 1
        else 0.0,
        "train_total_seconds_mean": float(statistics.mean(totals)),
        "train_n_seeds": len(per_seed),
    }


def fmt(value: Any, spec: str = ".2f", missing: str = "—") -> str:
    if value is None:
        return missing
    return format(float(value), spec)


def build_markdown(rows: List[Dict[str, Any]], metadata: Dict[str, Any]) -> str:
    lines = [
        "# Efficiency measurements",
        "",
        f"Device: {metadata['gpu']} | PyTorch {metadata['torch']} | "
        f"CUDA {metadata['cuda']} | fp32 | input 3×32×32",
        "",
        "## Accuracy-cost resource table",
        "",
        "| model | params | FLOPs (M) | peak train mem (MB) | batch-1 latency (ms) | "
        "throughput b128 (img/s) | train epoch (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {model} | {params:,} | {flops} | {mem} | {lat} | {thr} | {epoch} |".format(
                model=row["model"],
                params=int(row["params"]),
                flops=fmt(row.get("flops_m")),
                mem=fmt(row.get("peak_training_mem_b128_mb")),
                lat=fmt(row.get("latency_b1_ms_median")),
                thr=fmt(row.get("throughput_b128_img_s"), ".0f"),
                epoch=fmt(row.get("train_epoch_seconds_mean")),
            )
        )
    lines += [
        "",
        "## Latency, throughput and memory detail",
        "",
        "| model | latency b1/b32/b128 (ms) | throughput b1/b32/b128 (img/s) | "
        "inference mem b1/b128 (MB) |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {model} | {l1} / {l32} / {l128} | {t1} / {t32} / {t128} | "
            "{m1} / {m128} |".format(
                model=row["model"],
                l1=fmt(row.get("latency_b1_ms_median")),
                l32=fmt(row.get("latency_b32_ms_median")),
                l128=fmt(row.get("latency_b128_ms_median")),
                t1=fmt(row.get("throughput_b1_img_s"), ".0f"),
                t32=fmt(row.get("throughput_b32_img_s"), ".0f"),
                t128=fmt(row.get("throughput_b128_img_s"), ".0f"),
                m1=fmt(row.get("peak_inference_mem_b1_mb")),
                m128=fmt(row.get("peak_inference_mem_b128_mb")),
            )
        )
    lines += [
        "",
        "Notes:",
        "- FLOPs use the official EfficientViM convention (`fvcore.nn.flop_count`, "
        "1 MAC counted as 1 FLOP); elementwise/activation ops and max-pooling are "
        "ignored by that counter. See `flops_by_op_m` in `efficiency.json`.",
        "- Latency is the median CUDA-event time per call after "
        f"{metadata['warmup_iters']} warm-up calls; throughput is wall-clock "
        "time with a single synchronization at the end of a back-to-back burst. "
        f"Each batch size is measured {metadata['benchmark_repeats']} times and "
        "the median is reported.",
        f"- Before timing, the GPU runs {metadata['gpu_warmup_iters_4096_matmul']} "
        "4096×4096 fp32 matmuls to raise its clock. Laptop clocks can still "
        "fluctuate between runs.",
        "- Peak memory is `torch.cuda.max_memory_allocated`; training memory is "
        "one complete AdamW step at batch 128 (model + optimizer + activations).",
        "- Training epoch time is read from completed `metrics.jsonl` runs "
        "(first epoch dropped), excluding validation time.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="model names to profile",
    )
    parser.add_argument(
        "--output-dir",
        default="results/efficiency",
        help="output directory (relative to project root)",
    )
    args = parser.parse_args()

    device = require_cuda()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "input_shape": list(INPUT_SHAPE),
        "num_classes": NUM_CLASSES,
        "precision": "float32",
        "batch_sizes": list(BATCH_SIZES),
        "warmup_iters": WARMUP_ITERS,
        "benchmark_iters": BENCHMARK_ITERS,
        "benchmark_repeats": BENCHMARK_REPEATS,
        "gpu_warmup_iters_4096_matmul": GPU_WARMUP_ITERS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "flops_backend": "fvcore.nn.flop_count",
        "flops_ignored_ops": sorted(IGNORED_OPS),
        "memory_backend": "torch.cuda.max_memory_allocated",
        "notes": [
            "FLOPs: 1 MAC counted as 1 FLOP (official repository convention).",
            "Latency: CUDA-event GPU time per call; throughput: wall clock with "
            "one synchronization after a back-to-back burst; median over repeats.",
            "A short GPU matmul workload warms the GPU clock before timing.",
            "Training time parsed from results/cifar100 metrics.jsonl; first epoch dropped.",
        ],
    }

    rows: List[Dict[str, Any]] = []
    for model_name in args.models:
        print(f"[profile] {model_name}", flush=True)
        model = build_model(model_name, num_classes=NUM_CLASSES).to(device)
        row: Dict[str, Any] = {"model": model_name}
        row["params"] = count_parameters(model)

        flops = count_flops(model, device)
        row["flops_m"] = flops["flops_m"]
        row["flops_by_op_m"] = flops["flops_by_op_m"]
        row["flops_ignored_ops"] = flops["flops_ignored_ops"]

        warm_up_gpu(device)
        for batch_size in BATCH_SIZES:
            result = benchmark_latency(
                model, device, batch_size, WARMUP_ITERS, BENCHMARK_ITERS[batch_size]
            )
            row[f"latency_b{batch_size}_ms_median"] = result["median_ms"]
            row[f"latency_b{batch_size}_ms_p95"] = result["p95_ms"]
            row[f"throughput_b{batch_size}_img_s"] = result["throughput_img_s"]

        for batch_size in (1, 32, 128):
            row[f"peak_inference_mem_b{batch_size}_mb"] = peak_inference_memory_mb(
                model, device, batch_size
            )
        del model
        gc.collect()
        torch.cuda.empty_cache()

        row["peak_training_mem_b128_mb"] = peak_training_memory_mb(model_name, device)
        row.update(collect_training_time(model_name))
        for field in SCALAR_FIELDS:
            row.setdefault(field, None)
        rows.append(row)
        print(
            "  params={params:,} flops={flops:.2f}M "
            "lat_b1={lat:.3f}ms thr_b128={thr:.0f}/s train_mem={mem:.0f}MB".format(
                params=row["params"],
                flops=row["flops_m"],
                lat=row["latency_b1_ms_median"],
                thr=row["throughput_b128_img_s"],
                mem=row["peak_training_mem_b128_mb"],
            ),
            flush=True,
        )

    payload = {"metadata": metadata, "models": rows}
    json_path = output_dir / "efficiency.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_path = output_dir / "efficiency.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCALAR_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in SCALAR_FIELDS})

    markdown_path = output_dir / "efficiency.md"
    markdown_path.write_text(build_markdown(rows, metadata), encoding="utf-8")

    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {markdown_path}")


if __name__ == "__main__":
    main()
