"""PreferenceNet: ResBlock trunk + UtilityHead + optional ValueHead.

Evaluates chess positions encoded as (18, 8, 8) multichannel grids.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Pre-activation residual block: BN -> ReLU -> Conv -> BN -> ReLU -> Conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(torch.relu(self.bn1(x)))
        out = self.conv2(torch.relu(self.bn2(out)))
        return out + residual


class UtilityHead(nn.Module):
    """Global average pool -> MLP -> scalar utility."""

    def __init__(self, in_channels: int, hidden: int = 128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x).flatten(1)  # (B, C)
        x = torch.relu(self.fc1(x))
        return self.fc2(x).squeeze(-1)  # (B,)


class ValueHead(nn.Module):
    """Global average pool -> MLP -> tanh scalar."""

    def __init__(self, in_channels: int, hidden: int = 128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x).flatten(1)
        x = torch.relu(self.fc1(x))
        return torch.tanh(self.fc2(x)).squeeze(-1)


class PreferenceNet(nn.Module):
    """Full preference model for chess position evaluation.

    Architecture:
        Conv2d(in_channels -> trunk_channels) -> N x ResBlock -> UtilityHead
        Optional: ValueHead branch from trunk output.
    """

    def __init__(
        self,
        in_channels: int = 18,
        trunk_channels: int = 64,
        trunk_blocks: int = 4,
        utility_hidden: int = 128,
        value_head: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.trunk_channels = trunk_channels
        self.trunk_blocks_count = trunk_blocks

        self.initial_conv = nn.Conv2d(
            in_channels, trunk_channels, 3, padding=1, bias=False
        )
        self.initial_bn = nn.BatchNorm2d(trunk_channels)

        self.trunk = nn.Sequential(
            *[ResBlock(trunk_channels) for _ in range(trunk_blocks)]
        )

        self.utility_head = UtilityHead(trunk_channels, utility_hidden)

        self.has_value_head = value_head
        if value_head:
            self.value_head = ValueHead(trunk_channels, utility_hidden)

    def forward_trunk(self, x: torch.Tensor) -> torch.Tensor:
        """Run input through conv + trunk, return feature maps."""
        x = torch.relu(self.initial_bn(self.initial_conv(x)))
        return self.trunk(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Full forward pass. Returns dict with 'utility' and optionally 'value'."""
        features = self.forward_trunk(x)
        result = {"utility": self.utility_head(features)}
        if self.has_value_head:
            result["value"] = self.value_head(features)
        return result

    def score_neighbors(self, boards: torch.Tensor) -> torch.Tensor:
        """Score a batch of (N, 18, 8, 8) board tensors. Returns (N,) utilities."""
        features = self.forward_trunk(boards)
        return self.utility_head(features)
