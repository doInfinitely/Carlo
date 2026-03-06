"""Weight mutation operators: Gaussian noise and low-rank delta."""

from __future__ import annotations

import tempfile
import uuid

import torch

from ..core.config import settings
from ..core.models import ArchSpec, ModelVariant
from ..models.builder import build_from_spec


class GaussianWeightMutation:
    """Add Gaussian noise to all parameters."""

    def __init__(self, std: float | None = None):
        self.std = std or settings.weight_noise_std

    @property
    def name(self) -> str:
        return "gaussian_weight"

    def mutate(self, parent: ModelVariant) -> ModelVariant:
        model = build_from_spec(parent.arch_spec)
        if parent.weights_path is not None:
            state = torch.load(parent.weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)

        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn_like(param) * self.std)

        child_id = str(uuid.uuid4())
        weights_path = tempfile.mktemp(suffix=".pt", prefix=f"carlo_{child_id[:8]}_")
        torch.save(model.state_dict(), weights_path)

        return ModelVariant(
            variant_id=child_id,
            arch_spec=parent.arch_spec.model_copy(),
            weights_path=weights_path,
            parent_id=parent.variant_id,
            mutation_type=self.name,
        )


class LowRankWeightMutation:
    """Add low-rank perturbation to weight matrices (>= 2D params only)."""

    def __init__(self, rank: int | None = None, scale: float | None = None):
        self.rank = rank or settings.weight_delta_rank
        self.scale = scale or settings.weight_noise_std

    @property
    def name(self) -> str:
        return "lowrank_weight"

    def mutate(self, parent: ModelVariant) -> ModelVariant:
        model = build_from_spec(parent.arch_spec)
        if parent.weights_path is not None:
            state = torch.load(parent.weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)

        with torch.no_grad():
            for param in model.parameters():
                if param.dim() >= 2:
                    shape = param.shape
                    flat = param.view(shape[0], -1)
                    m, n = flat.shape
                    r = min(self.rank, m, n)
                    a = torch.randn(m, r) * self.scale
                    b = torch.randn(r, n) * self.scale
                    delta = (a @ b).view(shape)
                    param.add_(delta)

        child_id = str(uuid.uuid4())
        weights_path = tempfile.mktemp(suffix=".pt", prefix=f"carlo_{child_id[:8]}_")
        torch.save(model.state_dict(), weights_path)

        return ModelVariant(
            variant_id=child_id,
            arch_spec=parent.arch_spec.model_copy(),
            weights_path=weights_path,
            parent_id=parent.variant_id,
            mutation_type=self.name,
        )
