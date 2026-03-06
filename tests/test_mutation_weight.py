"""Tests for weight mutation operators."""

import tempfile
import uuid

import pytest
import torch

from src.core.models import ArchSpec, ModelVariant
from src.models.builder import build_from_spec
from src.mutation.weight_mutation import GaussianWeightMutation, LowRankWeightMutation


def _make_parent() -> ModelVariant:
    spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
    model = build_from_spec(spec)
    vid = str(uuid.uuid4())
    path = tempfile.mktemp(suffix=".pt")
    torch.save(model.state_dict(), path)
    return ModelVariant(variant_id=vid, arch_spec=spec, weights_path=path)


class TestGaussianWeightMutation:
    def test_produces_child(self):
        parent = _make_parent()
        op = GaussianWeightMutation(std=0.01)
        child = op.mutate(parent)

        assert child.variant_id != parent.variant_id
        assert child.parent_id == parent.variant_id
        assert child.mutation_type == "gaussian_weight"
        assert child.weights_path is not None

    def test_weights_differ(self):
        parent = _make_parent()
        op = GaussianWeightMutation(std=0.1)
        child = op.mutate(parent)

        parent_state = torch.load(parent.weights_path, map_location="cpu", weights_only=True)
        child_state = torch.load(child.weights_path, map_location="cpu", weights_only=True)

        any_different = False
        for key in parent_state:
            if not torch.equal(parent_state[key], child_state[key]):
                any_different = True
                break
        assert any_different

    def test_architecture_preserved(self):
        parent = _make_parent()
        op = GaussianWeightMutation(std=0.01)
        child = op.mutate(parent)
        assert child.arch_spec == parent.arch_spec

    def test_name(self):
        assert GaussianWeightMutation().name == "gaussian_weight"


class TestLowRankWeightMutation:
    def test_produces_child(self):
        parent = _make_parent()
        op = LowRankWeightMutation(rank=4, scale=0.01)
        child = op.mutate(parent)

        assert child.variant_id != parent.variant_id
        assert child.parent_id == parent.variant_id
        assert child.mutation_type == "lowrank_weight"

    def test_weights_differ(self):
        parent = _make_parent()
        op = LowRankWeightMutation(rank=4, scale=0.1)
        child = op.mutate(parent)

        parent_state = torch.load(parent.weights_path, map_location="cpu", weights_only=True)
        child_state = torch.load(child.weights_path, map_location="cpu", weights_only=True)

        any_different = False
        for key in parent_state:
            if not torch.equal(parent_state[key], child_state[key]):
                any_different = True
                break
        assert any_different

    def test_name(self):
        assert LowRankWeightMutation().name == "lowrank_weight"
