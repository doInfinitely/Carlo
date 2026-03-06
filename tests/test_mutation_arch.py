"""Tests for architecture mutation."""

import tempfile
import uuid

import pytest
import torch

from src.core.models import ArchSpec, ModelVariant
from src.models.builder import build_from_spec
from src.mutation.arch_mutation import ArchLatentMutation, _adapt_decoded_specs, _nearest_power_of_2


def _make_parent() -> ModelVariant:
    spec = ArchSpec(trunk_channels=32, trunk_blocks=2)
    model = build_from_spec(spec)
    vid = str(uuid.uuid4())
    path = tempfile.mktemp(suffix=".pt")
    torch.save(model.state_dict(), path)
    return ModelVariant(variant_id=vid, arch_spec=spec, weights_path=path)


class TestNearestPowerOf2:
    def test_exact(self):
        assert _nearest_power_of_2(64) == 64

    def test_round_up(self):
        assert _nearest_power_of_2(50) == 64

    def test_round_down(self):
        assert _nearest_power_of_2(33) == 32

    def test_zero(self):
        assert _nearest_power_of_2(0) == 1


class TestAdaptDecodedSpecs:
    def test_empty_specs(self):
        spec = _adapt_decoded_specs([], in_channels=18)
        assert spec.in_channels == 18
        assert spec.trunk_channels >= 16
        assert spec.trunk_blocks >= 1

    def test_with_conv_specs(self):
        specs = [
            {"chan": 0, "out_dim": 64},
            {"chan": 0, "out_dim": 64},
            {"chan": 0, "out_dim": 128},
            {"chan": 0, "out_dim": 128},
        ]
        result = _adapt_decoded_specs(specs)
        assert result.in_channels == 18
        assert result.trunk_blocks >= 1


class TestArchLatentMutation:
    def test_random_fallback(self):
        """Without a surgeon, should produce valid child via random perturbation."""
        parent = _make_parent()
        op = ArchLatentMutation(surgeon=None)
        child = op.mutate(parent)

        assert child.variant_id != parent.variant_id
        assert child.parent_id == parent.variant_id
        assert child.mutation_type == "arch_latent"
        assert child.arch_spec.in_channels == 18
        assert child.weights_path is not None

    def test_child_model_is_functional(self):
        """Child model should run a forward pass."""
        parent = _make_parent()
        op = ArchLatentMutation(surgeon=None)
        child = op.mutate(parent)

        model = build_from_spec(child.arch_spec)
        state = torch.load(child.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()

        x = torch.randn(1, 18, 8, 8)
        with torch.no_grad():
            scores = model.score_neighbors(x)
        assert scores.shape == (1,)

    def test_name(self):
        assert ArchLatentMutation().name == "arch_latent"
