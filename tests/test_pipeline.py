import gc
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from efficientvim_course.data import (
    build_dataloaders,
    build_datasets,
    build_transform,
    load_or_create_split,
    make_stratified_split,
)
from efficientvim_course.models import ConvLocalMixer, build_model
from efficientvim_course.train import train_one_epoch


def test_stratified_split_is_exact_and_disjoint():
    targets = np.repeat(np.arange(100), 500)
    train_idx, val_idx = make_stratified_split(targets, val_ratio=0.1, seed=42)

    assert len(train_idx) == 45000
    assert len(val_idx) == 5000
    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(np.union1d(train_idx, val_idx)) == 50000
    assert np.all(np.bincount(targets[val_idx], minlength=100) == 50)


def test_split_file_roundtrip(tmp_path):
    targets = np.repeat(np.arange(100), 50)
    split_file = tmp_path / "cifar100_split.json"
    first = load_or_create_split(targets, split_file, val_ratio=0.1, seed=42)
    second = load_or_create_split(targets, split_file, val_ratio=0.1, seed=42)
    assert split_file.exists()
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert len(first[0]) + len(first[1]) == len(targets)


def test_transform_output_shape():
    image = Image.new("RGB", (32, 32))
    for is_train in (True, False):
        tensor = build_transform(is_train)(image)
        assert tensor.shape == (3, 32, 32)


def test_fake_data_pipeline_loads_batches():
    train_ds, val_ds, test_ds = build_datasets(
        root="unused", val_ratio=0.1, split_seed=42, fake=True
    )
    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds, batch_size=16, num_workers=0, seed=0
    )
    images, labels = next(iter(train_loader))
    assert images.shape == (16, 3, 32, 32)
    assert labels.shape == (16,)
    assert labels.min() >= 0 and labels.max() < 100
    assert len(val_loader) > 0 and len(test_loader) > 0


@pytest.mark.parametrize(
    "model_name",
    [
        "resnet18",
        "mobilenet_v3_small",
        "efficientvim_mini",
        "efficientvim_mini_conv",
    ],
)
def test_model_forward_backward_and_one_step(model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=100).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images = torch.randn(2, 3, 32, 32, device=device)
    labels = torch.randint(0, 100, (2,), device=device)

    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    assert logits.shape == (2, 100), f"{model_name} output shape {logits.shape}"
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    assert torch.isfinite(loss)
    optimizer.step()
    del model, optimizer, images, labels, logits, loss
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_hsm_ablation_is_capacity_matched():
    base = build_model("efficientvim_mini", num_classes=100)
    ablation = build_model("efficientvim_mini_conv", num_classes=100)
    base_params = sum(p.numel() for p in base.parameters() if p.requires_grad)
    ablation_params = sum(p.numel() for p in ablation.parameters() if p.requires_grad)

    # 消融模型应与主模型参数量接近，且不再包含 HSMSSD。
    assert abs(ablation_params - base_params) / base_params < 0.01
    assert all(type(module).__name__ != "HSMSSD" for module in ablation.modules())
    mixers = [
        module for module in ablation.modules() if isinstance(module, ConvLocalMixer)
    ]
    assert len(mixers) == 6


def test_trainer_full_step_on_fake_data():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds, test_ds = build_datasets(
        root="unused", val_ratio=0.1, split_seed=42, fake=True
    )
    train_loader, _, _ = build_dataloaders(
        train_ds, val_ds, test_ds, batch_size=8, num_workers=0, seed=0
    )
    model = build_model("resnet18", num_classes=100).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    metrics = train_one_epoch(
        model=model,
        loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        scaler=None,
        device=device,
        amp=False,
        max_batches=1,
        grad_clip=1.0,
    )
    assert math.isfinite(metrics["loss"])
    assert 0.0 <= metrics["acc"] <= 1.0
