"""Lightweight head-pose estimation CNN and snapshot loader.

MIT License

Copyright (c) 2022 Shaw

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def conv_bn(
    inp: int,
    oup: int,
    stride: int,
    conv_layer: type[nn.Module] = nn.Conv2d,
    norm_layer: type[nn.Module] = nn.BatchNorm2d,
    nlin_layer: type[nn.Module] = nn.ReLU,
) -> nn.Sequential:
    return nn.Sequential(
        conv_layer(inp, oup, 3, stride, 1, bias=False),
        norm_layer(oup),
        nlin_layer(inplace=True),
    )


def adjust_feature_order(a: int, groups: int = 2) -> list[int]:
    idx: list[int] = []
    for i in range(groups):
        for k in range(a):
            if k % groups == i:
                idx.append(k)
    return idx


class h_sigmoid(nn.Module):
    def __init__(self, inplace: bool = True) -> None:
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace: bool = True) -> None:
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigmoid(x)


class Bottleneck(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int,
        exp_rate: float = 2,
        activation: type[nn.Module] = nn.ReLU,
        residual: bool = False,
        groups: int = 1,
        sort: bool = False,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"Unsupported stride: {stride}")
        if kernel not in (3, 5):
            raise ValueError(f"Unsupported kernel size: {kernel}")

        exp_channels = int(in_channels * exp_rate)
        self.residual = residual
        self.sort = sort
        self.new_order = adjust_feature_order(exp_channels)
        padding = (kernel - 1) // 2

        # Attribute names are preserved to match pretrained model-b66.pkl state_dict keys.
        self.exp_conv = nn.Sequential(
            nn.Conv2d(in_channels, exp_channels, 1, 1, 0, bias=False, groups=groups),
            nn.BatchNorm2d(exp_channels),
            activation(inplace=True),
        )
        self.dw_conv = nn.Sequential(
            nn.Conv2d(
                exp_channels,
                exp_channels,
                kernel,
                stride,
                padding,
                groups=exp_channels,
                bias=False,
            ),
            nn.BatchNorm2d(exp_channels),
            activation(inplace=True),
        )
        self.pw_conv = nn.Sequential(
            nn.Conv2d(exp_channels, out_channels, 1, 1, 0, bias=False, groups=1),
            nn.BatchNorm2d(out_channels),
            activation(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.exp_conv(x)
        y = self.dw_conv(y)
        if self.sort:
            y = y[:, self.new_order]
        y = self.pw_conv(y)
        if self.residual:
            y = x + y
        return y


class Network(nn.Module):
    def __init__(
        self,
        num_bins: int = 66,
        M: int = 99,
        cuda: bool = False,
        bin_train: bool = False,
        base: int = 16,
        width_mult: float = 1,
    ) -> None:
        super().__init__()
        self.bin_train = bin_train
        self.M = M
        self.num_bins = num_bins
        input_shape = (1, 3, 224, 224)
        multiplier = [1, 2, 4, 6, 6, 8, 8, 8]
        kernel = [3, 3, 3, 5, 5, 5, 3, 0]
        stride = [2, 2, 1, 2, 1, 2, 1, 0]

        bandwidth = [base * m for m in multiplier]
        for i in range(3, len(bandwidth)):
            bandwidth[i] = int(bandwidth[i] * width_mult)

        layers: list[nn.Module] = [conv_bn(3, bandwidth[0], 2)]
        for i in range(len(bandwidth) - 1):
            activation = nn.ReLU if i < 3 else h_swish
            layers.append(
                Bottleneck(
                    bandwidth[i],
                    bandwidth[i + 1],
                    kernel=kernel[i],
                    exp_rate=2,
                    stride=stride[i],
                    groups=4,
                    sort=False,
                    activation=activation,
                )
            )
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        layers.append(nn.ReLU())
        self.features = nn.Sequential(*layers)

        self.feature_size = self.forward_feature(torch.zeros(*input_shape)).view(-1).size(0)
        self.fc_yaw = nn.Linear(self.feature_size, num_bins)
        self.fc_pitch = nn.Linear(self.feature_size, num_bins)
        self.fc_roll = nn.Linear(self.feature_size, num_bins)
        self.softmax = nn.Softmax(dim=1)

        # Non-persistent buffers follow .to(device) while keeping model-b66.pkl state_dict keys.
        idx_tensor = torch.arange(num_bins, dtype=torch.float32)
        self.register_buffer("idx_tensor", idx_tensor, persistent=False)
        bins = self.gen_bins()
        self.register_buffer("bins", bins, persistent=False)
        if cuda:
            self.cuda()

        self._initialize_weights()

    def gen_bins(self) -> torch.Tensor:
        return self.idx_tensor * 2 * self.M / self.num_bins + self.M / self.num_bins - self.M

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

    def forward_feature(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return x.view(x.size(0), -1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.forward_feature(x)
        pre_roll = self.fc_roll(x)
        pre_yaw = self.fc_yaw(x)
        pre_pitch = self.fc_pitch(x)
        if self.bin_train:
            return pre_roll, pre_yaw, pre_pitch

        roll = torch.sum(self.softmax(pre_roll) * self.bins, 1)
        yaw = torch.sum(self.softmax(pre_yaw) * self.bins, 1)
        pitch = torch.sum(self.softmax(pre_pitch) * self.bins, 1)
        return roll, yaw, pitch


def load_snapshot(model: nn.Module, snapshot_path: str | Path) -> None:
    """Load pretrained weights onto CPU using safe weights_only deserialization."""
    saved_state_dict: Any = torch.load(
        str(snapshot_path),
        map_location=torch.device("cpu"),
        weights_only=True,
    )
    model.load_state_dict(saved_state_dict)
