"""Architecture mutation via nissl's ArchitecturalSurgeon.

Encodes a PreferenceNet as a diagram -> VAE latent z -> perturb -> decode
-> build new model with adapted specs (input=18 channels, valid for 8x8).
Weight transplanting gives warm start for compatible submodules.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import uuid

import numpy as np
import torch

from ..core.models import ArchSpec, ModelVariant
from ..models.builder import build_from_spec, build_with_transplant
from ..models.preference import PreferenceNet

logger = logging.getLogger(__name__)

# Add nissl to path
_NISSL_PATH = "/home/ubuntu/Code/nissl"
if _NISSL_PATH not in sys.path:
    sys.path.insert(0, _NISSL_PATH)

from architectural_surgeon import (
    ArchitecturalSurgeon,
    decode_architecture,
    encode_architecture,
    specs_to_model,
)


def _adapt_decoded_specs(
    specs: list[dict],
    in_channels: int = 18,
) -> ArchSpec:
    """Adapt decoded architecture specs to ensure valid PreferenceNet config.

    Analyses the decoded layer specs and maps them to an ArchSpec that:
    - Uses in_channels=18 (chess encoding)
    - Has a valid trunk_channels and trunk_blocks for 8x8 spatial input
    - Includes utility head
    """
    # Count conv layers as trunk blocks
    conv_specs = [s for s in specs if s.get("chan") == 0]  # _CHAN_CONV = 0
    trunk_blocks = max(1, len(conv_specs) // 2)  # pairs of convs -> ResBlocks
    trunk_blocks = min(trunk_blocks, 12)  # cap

    # Estimate trunk channels from decoded dims
    conv_dims = [s.get("out_dim", 64) for s in conv_specs]
    if conv_dims:
        # Use median output dim, clamped to powers of 2
        median_dim = sorted(conv_dims)[len(conv_dims) // 2]
        trunk_channels = max(16, min(256, _nearest_power_of_2(median_dim)))
    else:
        trunk_channels = 64

    return ArchSpec(
        in_channels=in_channels,
        trunk_channels=trunk_channels,
        trunk_blocks=trunk_blocks,
        utility_hidden=max(64, trunk_channels),
        value_head=False,
    )


def _nearest_power_of_2(n: int) -> int:
    """Round to nearest power of 2."""
    if n <= 0:
        return 1
    import math
    low = 2 ** int(math.log2(n))
    high = low * 2
    return low if (n - low) <= (high - n) else high


class ArchLatentMutation:
    """Mutate architecture by perturbing the VAE latent representation.

    Requires a pre-trained ArchitecturalSurgeon. If no surgeon is provided,
    falls back to random ArchSpec perturbation.
    """

    def __init__(
        self,
        surgeon: ArchitecturalSurgeon | None = None,
        perturbation_scale: float = 0.5,
    ):
        self._surgeon = surgeon
        self._perturbation_scale = perturbation_scale

    @property
    def name(self) -> str:
        return "arch_latent"

    def _get_surgeon(self) -> ArchitecturalSurgeon | None:
        return self._surgeon

    def mutate(self, parent: ModelVariant) -> ModelVariant:
        """Produce a child with a different architecture from the parent."""
        parent_model = build_from_spec(parent.arch_spec)
        if parent.weights_path is not None:
            state = torch.load(parent.weights_path, map_location="cpu", weights_only=True)
            parent_model.load_state_dict(state)

        surgeon = self._get_surgeon()

        if surgeon is not None:
            child_spec = self._mutate_via_surgeon(parent_model, surgeon)
        else:
            child_spec = self._mutate_random(parent.arch_spec)

        # Build child model with weight transplant
        child_model = build_with_transplant(child_spec, parent_model)

        child_id = str(uuid.uuid4())
        weights_path = tempfile.mktemp(suffix=".pt", prefix=f"carlo_{child_id[:8]}_")
        torch.save(child_model.state_dict(), weights_path)

        return ModelVariant(
            variant_id=child_id,
            arch_spec=child_spec,
            weights_path=weights_path,
            parent_id=parent.variant_id,
            mutation_type=self.name,
        )

    def _mutate_via_surgeon(
        self,
        model: PreferenceNet,
        surgeon: ArchitecturalSurgeon,
    ) -> ArchSpec:
        """Use VAE latent perturbation to generate a new architecture."""
        # Encode model to diagram
        diagram, specs = encode_architecture(model)
        diagram_tensor = torch.from_numpy(diagram).unsqueeze(0).float()

        with torch.no_grad():
            # Get latent
            z = surgeon.encode(diagram_tensor)
            # Perturb
            noise = torch.randn_like(z) * self._perturbation_scale
            z_new = z + noise
            # Decode back to diagram
            new_diagram = surgeon.decode(z_new)

        # Convert diagram to specs
        new_diagram_np = new_diagram.squeeze(0).cpu().numpy()
        decoded_specs = decode_architecture(new_diagram_np)

        # Adapt to valid PreferenceNet config
        return _adapt_decoded_specs(decoded_specs, in_channels=18)

    def _mutate_random(self, parent_spec: ArchSpec) -> ArchSpec:
        """Fallback: randomly perturb the ArchSpec directly."""
        import random

        # Randomly adjust trunk channels and blocks
        channel_options = [16, 32, 48, 64, 96, 128]
        block_options = list(range(1, 9))

        new_channels = random.choice(channel_options)
        new_blocks = random.choice(block_options)

        # Bias toward parent values (50% chance of keeping each)
        if random.random() < 0.5:
            new_channels = parent_spec.trunk_channels
        if random.random() < 0.5:
            new_blocks = parent_spec.trunk_blocks

        return ArchSpec(
            in_channels=18,
            trunk_channels=new_channels,
            trunk_blocks=new_blocks,
            utility_hidden=max(64, new_channels),
            value_head=parent_spec.value_head,
        )
