"""Tests for PreferenceNet model."""

import torch
import pytest

from src.models.preference import PreferenceNet, ResBlock, UtilityHead, ValueHead
from src.models.builder import build_from_spec, transplant_weights, build_with_transplant
from src.core.models import ArchSpec


class TestResBlock:
    def test_shape_preserved(self):
        block = ResBlock(64)
        x = torch.randn(2, 64, 8, 8)
        out = block(x)
        assert out.shape == (2, 64, 8, 8)

    def test_residual_connection(self):
        """Output should differ from input (residual adds learned component)."""
        block = ResBlock(32)
        x = torch.randn(1, 32, 8, 8)
        out = block(x)
        assert not torch.allclose(out, x)


class TestUtilityHead:
    def test_output_shape(self):
        head = UtilityHead(64, 128)
        x = torch.randn(4, 64, 8, 8)
        out = head(x)
        assert out.shape == (4,)


class TestValueHead:
    def test_output_range(self):
        head = ValueHead(64, 128)
        x = torch.randn(4, 64, 8, 8)
        out = head(x)
        assert out.shape == (4,)
        assert (out >= -1.0).all()
        assert (out <= 1.0).all()


class TestPreferenceNet:
    def test_forward_shape(self):
        net = PreferenceNet(in_channels=18, trunk_channels=32, trunk_blocks=2)
        x = torch.randn(3, 18, 8, 8)
        result = net(x)
        assert "utility" in result
        assert result["utility"].shape == (3,)
        assert "value" not in result

    def test_with_value_head(self):
        net = PreferenceNet(in_channels=18, trunk_channels=32, trunk_blocks=2, value_head=True)
        x = torch.randn(2, 18, 8, 8)
        result = net(x)
        assert "utility" in result
        assert "value" in result
        assert result["value"].shape == (2,)

    def test_score_neighbors(self):
        net = PreferenceNet(in_channels=18, trunk_channels=32, trunk_blocks=2)
        boards = torch.randn(10, 18, 8, 8)
        scores = net.score_neighbors(boards)
        assert scores.shape == (10,)

    def test_gradients_flow(self):
        net = PreferenceNet(in_channels=18, trunk_channels=32, trunk_blocks=2)
        x = torch.randn(2, 18, 8, 8)
        result = net(x)
        loss = result["utility"].sum()
        loss.backward()
        # Check gradients exist on initial conv
        assert net.initial_conv.weight.grad is not None
        assert net.initial_conv.weight.grad.abs().sum() > 0


class TestBuilder:
    def test_build_from_spec(self):
        spec = ArchSpec(trunk_channels=48, trunk_blocks=3)
        model = build_from_spec(spec)
        assert model.trunk_channels == 48
        assert model.trunk_blocks_count == 3

    def test_transplant_same_arch(self):
        spec = ArchSpec(trunk_channels=32, trunk_blocks=2)
        source = build_from_spec(spec)
        target = build_from_spec(spec)
        count = transplant_weights(source, target)
        assert count > 0
        # Weights should match after transplant
        for (k1, v1), (k2, v2) in zip(
            source.state_dict().items(), target.state_dict().items()
        ):
            assert torch.equal(v1, v2), f"Mismatch at {k1}"

    def test_transplant_different_arch(self):
        source = build_from_spec(ArchSpec(trunk_channels=32, trunk_blocks=2))
        target = build_from_spec(ArchSpec(trunk_channels=64, trunk_blocks=3))
        # Should not crash, but may not transplant all params
        count = transplant_weights(source, target)
        # Some params may transfer (e.g., none if all shapes differ)
        assert isinstance(count, int)

    def test_build_with_transplant(self):
        spec1 = ArchSpec(trunk_channels=32, trunk_blocks=2)
        spec2 = ArchSpec(trunk_channels=32, trunk_blocks=3)
        source = build_from_spec(spec1)
        child = build_with_transplant(spec2, source)
        assert child.trunk_blocks_count == 3
