"""模型构建入口：torchvision 基线、课程版 EfficientViM 及其 HSM 消融。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models as tv_models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_REPO = PROJECT_ROOT / "third_party" / "EfficientViM-main"


def _official_efficientvim():
    # 用完整包路径导入官方模型，避免与本地 models.py 重名。
    if str(OFFICIAL_REPO) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_REPO))
    from classification.models.EfficientViM import EfficientViM
    from classification.models.utils import ConvLayer2D

    return EfficientViM, ConvLayer2D


def _cifar_stem(ConvLayer2D, in_dim: int, dim: int) -> nn.Module:
    """把官方 Stem 改为总 stride 4，适配 32×32 输入。"""
    return nn.Sequential(
        ConvLayer2D(in_dim, dim // 8, 3, stride=2, padding=1),
        ConvLayer2D(dim // 8, dim // 4, 3, stride=2, padding=1),
        ConvLayer2D(dim // 4, dim // 2, 3, padding=1),
        ConvLayer2D(dim // 2, dim, 3, padding=1, act_layer=None),
    )


def build_efficientvim_mini(num_classes: int = 100) -> nn.Module:
    EfficientViM, ConvLayer2D = _official_efficientvim()
    model = EfficientViM(
        in_dim=3,
        num_classes=num_classes,
        embed_dim=[64, 96, 160],
        depths=[2, 2, 2],
        mlp_ratio=4.0,
        ssd_expand=1.0,
        state_dim=[16, 9, 4],
    )
    model.patch_embed = _cifar_stem(ConvLayer2D, in_dim=3, dim=64)
    model.patch_embed.apply(model._init_weights)
    return model


def _hsmssd_parameter_count(d_model: int, state_dim: int) -> int:
    """返回一个官方 HSMSSD 混合器的参数量。"""
    return 3 * d_model * d_model + 3 * d_model * state_dim + 28 * state_dim + 1


class ConvLocalMixer(nn.Module):
    """HSM 消融用的局部卷积混合器。

    返回的隐状态 h 长度为 H×W，官方 HSM 为 state_dim；分类头通过自适应池化兼容。
    """

    def __init__(self, d_model: int, state_dim: int):
        super().__init__()
        target = _hsmssd_parameter_count(d_model, state_dim)
        # 选择瓶颈宽度，使自身参数量接近 HSMSSD。
        hidden_dim = max(1, int(round((target - 9 * d_model - 1) / (3 * d_model))))
        self.d_model = d_model
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.dw = nn.Conv2d(
            d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False
        )
        self.in_proj = nn.Conv1d(d_model, hidden_dim, kernel_size=1, bias=False)
        self.gate_proj = nn.Conv1d(d_model, hidden_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv1d(hidden_dim, d_model, kernel_size=1, bias=False)
        self.D = nn.Parameter(torch.ones(1))
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor):
        batch, channels, length = x.shape
        side = math.isqrt(length)
        if side * side != length:
            raise ValueError(f"sequence length {length} is not a square feature map")
        local = self.dw(x.reshape(batch, channels, side, side)).flatten(2)
        h = self.in_proj(local)
        z = self.gate_proj(local)
        h = self.out_proj(h * self.act(z) + h * self.D)
        y = h.view(batch, channels, side, side)
        return y, h


def build_efficientvim_mini_conv(num_classes: int = 100) -> nn.Module:
    """构建用 ConvLocalMixer 替换 HSMSSD 的消融模型。"""
    model = build_efficientvim_mini(num_classes=num_classes)
    for stage in model.stages:
        for block in stage.blocks:
            block.mixer = ConvLocalMixer(
                d_model=block.dim, state_dim=block.mixer.state_dim
            )
    return model


def build_model(name: str, num_classes: int = 100) -> nn.Module:
    if name == "resnet18":
        return tv_models.resnet18(weights=None, num_classes=num_classes)
    if name == "mobilenet_v3_small":
        return tv_models.mobilenet_v3_small(weights=None, num_classes=num_classes)
    if name in {"efficientvim_mini", "efficientvim"}:
        return build_efficientvim_mini(num_classes=num_classes)
    if name == "efficientvim_mini_conv":
        return build_efficientvim_mini_conv(num_classes=num_classes)
    raise ValueError(
        f"unknown model {name!r}; choose resnet18, mobilenet_v3_small, "
        "efficientvim_mini, or efficientvim_mini_conv"
    )
