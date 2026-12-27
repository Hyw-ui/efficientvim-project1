"""CIFAR-100 数据管线：固定分层验证集。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

NUM_CLASSES = 100
CIFAR100_MEAN = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
CIFAR100_STD = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)


def build_transform(is_train: bool) -> transforms.Compose:
    """返回训练或评估用的图像变换。"""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def make_stratified_split(
    targets: Sequence[int], val_ratio: float = 0.1, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """按类别分层生成训练/验证索引。"""
    targets = np.asarray(targets)
    if targets.ndim != 1:
        raise ValueError("targets must be a 1-D sequence")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")

    rng = np.random.RandomState(seed)
    train_parts = []
    val_parts = []
    for cls in np.unique(targets):
        class_indices = np.where(targets == cls)[0]
        rng.shuffle(class_indices)
        n_val = int(round(len(class_indices) * val_ratio))
        n_val = max(1, min(n_val, len(class_indices) - 1))
        val_parts.append(class_indices[:n_val])
        train_parts.append(class_indices[n_val:])

    train_idx = np.concatenate(train_parts).astype(np.int64)
    val_idx = np.concatenate(val_parts).astype(np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    if len(np.intersect1d(train_idx, val_idx)) != 0:
        raise AssertionError("train and val indices overlap")
    if len(train_idx) + len(val_idx) != len(targets):
        raise AssertionError("split does not cover the full train set")
    return train_idx, val_idx


def load_or_create_split(
    targets: Sequence[int],
    split_file: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """读取固定划分；不存在时生成并保存。"""
    split_file = Path(split_file)
    if split_file.exists():
        payload = json.loads(split_file.read_text(encoding="utf-8"))
        train_idx = np.asarray(payload["train"], dtype=np.int64)
        val_idx = np.asarray(payload["val"], dtype=np.int64)
        if len(train_idx) + len(val_idx) != len(targets):
            raise ValueError(
                f"{split_file} does not match dataset size {len(targets)}; "
                "delete it and regenerate the split"
            )
        return train_idx, val_idx

    train_idx, val_idx = make_stratified_split(targets, val_ratio, seed)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "CIFAR-100",
        "source_split": "official_train",
        "val_ratio": val_ratio,
        "seed": seed,
        "num_train": int(len(train_idx)),
        "num_val": int(len(val_idx)),
        "train": train_idx.tolist(),
        "val": val_idx.tolist(),
    }
    split_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return train_idx, val_idx


class FakeCIFAR100(Dataset):
    """冒烟测试用的随机数据。"""

    def __init__(self, n: int = 300, num_classes: int = NUM_CLASSES, seed: int = 0):
        generator = torch.Generator().manual_seed(seed)
        self.data = torch.randn(n, 3, 32, 32, generator=generator)
        self.targets = (torch.arange(n) % num_classes).tolist()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return self.data[index], self.targets[index]


def build_datasets(
    root: str | Path,
    val_ratio: float = 0.1,
    split_seed: int = 42,
    split_file: Optional[str | Path] = None,
    fake: bool = False,
):
    """构建训练、验证和测试数据集。"""
    if fake:
        train_all = FakeCIFAR100(n=300, seed=split_seed)
        train_idx, val_idx = make_stratified_split(
            train_all.targets, val_ratio, split_seed
        )
        train_ds = Subset(train_all, train_idx)
        val_ds = Subset(train_all, val_idx)
        test_ds = FakeCIFAR100(n=100, seed=split_seed + 1)
        return train_ds, val_ds, test_ds

    root = Path(root)
    train_all = datasets.CIFAR100(
        root=str(root), train=True, download=True, transform=build_transform(True)
    )
    if split_file is None:
        split_file = root / "splits" / f"cifar100_val{val_ratio}_seed{split_seed}.json"
    train_idx, val_idx = load_or_create_split(
        train_all.targets, Path(split_file), val_ratio, split_seed
    )

    val_all = datasets.CIFAR100(
        root=str(root), train=True, download=True, transform=build_transform(False)
    )
    test_ds = datasets.CIFAR100(
        root=str(root), train=False, download=True, transform=build_transform(False)
    )
    return Subset(train_all, train_idx), Subset(val_all, val_idx), test_ds


def build_dataloaders(
    train_ds,
    val_ds,
    test_ds,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 0,
    pin_memory: bool = False,
):
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    common = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=train_generator,
        **common,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False, **common
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, drop_last=False, **common
    )
    return train_loader, val_loader, test_loader
