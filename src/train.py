"""统一单卡训练器：训练、验证、测试和断点续训。"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

# 同时支持直接运行脚本和作为包导入。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import build_dataloaders, build_datasets
    from models import build_model
else:
    from .data import build_dataloaders, build_datasets
    from .models import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULTS: Dict[str, Any] = {
    "experiment": {"name": "experiment", "output": "results"},
    "data": {
        "root": "data",
        "num_classes": 100,
        "val_ratio": 0.1,
        "split_seed": 42,
        "split_file": None,
        "batch_size": 128,
        "num_workers": 4,
    },
    "model": "resnet18",
    "train": {
        "epochs": 100,
        "seed": 0,
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 0.05,
        "momentum": 0.9,
        "nesterov": True,
        "label_smoothing": 0.0,
        "warmup_epochs": 5,
        "min_lr_ratio": 0.0,
        "grad_clip": 1.0,
        "amp": True,
    },
}


def deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def append_log(path: Path, message: str) -> None:
    print(message, flush=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    name = str(cfg["optimizer"]).lower()
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
        )
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=float(cfg["lr"]),
            momentum=float(cfg.get("momentum", 0.9)),
            weight_decay=float(cfg["weight_decay"]),
            nesterov=bool(cfg.get("nesterov", True)),
        )
    raise ValueError(f"unknown optimizer {name!r}")


def build_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int, min_lr_ratio: float
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_epochs = max(0, min(int(warmup_epochs), int(epochs)))

    def factor(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[Any],
    device: torch.device,
    amp: bool,
    max_batches: Optional[int] = None,
    grad_clip: Optional[float] = None,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    started = time.perf_counter()
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        autocast = _autocast_context(amp)
        with autocast:
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.detach()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += batch_size

    if total == 0:
        raise RuntimeError("no training batches were processed")
    return {
        "loss": total_loss / total,
        "acc": total_correct / total,
        "seconds": time.perf_counter() - started,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    total = 0
    started = time.perf_counter()
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        autocast = _autocast_context(amp)
        with autocast:
            logits = model(images)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += float(loss.detach()) * batch_size
        top1_correct += int((logits.argmax(dim=1) == labels).sum().item())
        top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
        top5_correct += int(top5.eq(labels.unsqueeze(1)).any(dim=1).sum().item())
        total += batch_size

    if total == 0:
        raise RuntimeError("no evaluation batches were processed")
    return {
        "loss": total_loss / total,
        "top1": top1_correct / total,
        "top5": top5_correct / total,
        "seconds": time.perf_counter() - started,
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _autocast_context(enabled: bool):
    """兼容不同 PyTorch 版本的 AMP 接口。"""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # 兼容旧版 PyTorch。
        return torch.load(path, map_location=device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified CIFAR-100 trainer")
    parser.add_argument("--config", required=True, help="path to YAML config")
    parser.add_argument("--model", default=None, help="override model name")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--fake-data", action="store_true", help="use random 32x32 data")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--output", default=None, help="output root")
    parser.add_argument("--name", default=None, help="experiment name override")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    cfg = deep_update(DEFAULTS, config)

    if args.model is not None:
        cfg["model"] = args.model
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if args.data_root is not None:
        cfg["data"]["root"] = args.data_root
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.output is not None:
        cfg["experiment"]["output"] = args.output
    if args.name is not None:
        cfg["experiment"]["name"] = args.name
    if args.no_amp:
        cfg["train"]["amp"] = False

    seed = int(cfg["train"]["seed"])
    model_name = str(cfg["model"])
    num_classes = int(cfg["data"]["num_classes"])
    set_seed(seed)

    output_root = resolve_path(cfg["experiment"]["output"])
    run_dir = output_root / str(cfg["experiment"]["name"]) / model_name / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_used = run_dir / "config.yaml"
    config_used.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    log_path = run_dir / "log.txt"
    append_log(
        log_path,
        f"model={model_name} seed={seed} epochs={cfg['train']['epochs']} "
        f"batch_size={cfg['data']['batch_size']} fake_data={args.fake_data}",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    append_log(log_path, f"device={device} amp={use_amp}")

    data_root = resolve_path(cfg["data"]["root"])
    split_file = cfg["data"].get("split_file")
    split_file = resolve_path(split_file) if split_file else None
    train_ds, val_ds, test_ds = build_datasets(
        root=data_root,
        val_ratio=float(cfg["data"]["val_ratio"]),
        split_seed=int(cfg["data"]["split_seed"]),
        split_file=split_file,
        fake=args.fake_data,
    )
    append_log(
        log_path,
        f"dataset sizes: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}",
    )
    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
        seed=seed,
        pin_memory=device.type == "cuda",
    )

    model = build_model(model_name, num_classes=num_classes).to(device)
    append_log(log_path, f"parameters={count_parameters(model) / 1e6:.3f}M")
    with torch.no_grad():
        dummy = torch.randn(2, 3, 32, 32, device=device)
        logits = model(dummy)
        append_log(log_path, f"output shape: {tuple(logits.shape)}")

    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(cfg["train"].get("label_smoothing", 0.0))
    )
    optimizer = build_optimizer(model, cfg["train"])
    epochs = int(cfg["train"]["epochs"])
    scheduler = build_scheduler(
        optimizer,
        epochs,
        int(cfg["train"].get("warmup_epochs", 0)),
        float(cfg["train"].get("min_lr_ratio", 0.0)),
    )
    scaler = _make_grad_scaler(use_amp) if use_amp else None

    start_epoch = 0
    best_val_acc = -1.0
    if args.resume:
        checkpoint = _torch_load(args.resume, device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_acc = float(checkpoint.get("best_val_acc", -1.0))
        append_log(log_path, f"resumed from {args.resume} at epoch {start_epoch}")

    metrics_path = run_dir / "metrics.jsonl"
    if start_epoch == 0:
        metrics_path.write_text("", encoding="utf-8")
    best_path = run_dir / "best.pth"
    last_path = run_dir / "last.pth"

    for epoch in range(start_epoch, epochs):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
            max_batches=args.max_train_batches,
            grad_clip=float(cfg["train"].get("grad_clip", 0.0)) or None,
        )
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
            max_batches=args.max_val_batches,
        )
        lr = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "lr": lr,
            "train": train_metrics,
            "val": val_metrics,
        }
        with open(metrics_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        append_log(
            log_path,
            f"epoch {epoch + 1}/{epochs} lr={lr:.6g} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1']:.4f} "
            f"val_top5={val_metrics['top5']:.4f}",
        )

        if val_metrics["top1"] > best_val_acc:
            best_val_acc = float(val_metrics["top1"])
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                    "config": cfg,
                    "seed": seed,
                    "model_name": model_name,
                },
                best_path,
            )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "epoch": epoch,
                "best_val_acc": best_val_acc,
                "config": cfg,
                "seed": seed,
                "model_name": model_name,
            },
            last_path,
        )
        scheduler.step()

    # 用验证集选出的最佳模型在测试集上评估一次。
    evaluation_checkpoint = best_path if best_path.exists() else last_path
    checkpoint = _torch_load(evaluation_checkpoint, device)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
        use_amp,
        max_batches=args.max_val_batches,
    )
    summary = {
        "run_dir": str(run_dir),
        "model": model_name,
        "seed": seed,
        "parameters": count_parameters(model),
        "best_val_top1": best_val_acc,
        "test": test_metrics,
        "checkpoint": str(evaluation_checkpoint),
        "config": cfg,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    append_log(
        log_path,
        f"test_loss={test_metrics['loss']:.4f} test_top1={test_metrics['top1']:.4f} "
        f"test_top5={test_metrics['top5']:.4f}",
    )
    append_log(log_path, f"summary saved to {summary_path}")


if __name__ == "__main__":
    main()
