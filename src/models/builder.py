"""Build PreferenceNet from ArchSpec, with optional weight transplanting."""

from __future__ import annotations

import logging
from collections import OrderedDict

import torch

from ..core.models import ArchSpec
from .preference import PreferenceNet

logger = logging.getLogger(__name__)


def build_from_spec(spec: ArchSpec) -> PreferenceNet:
    """Construct a PreferenceNet from an ArchSpec."""
    return PreferenceNet(
        in_channels=spec.in_channels,
        trunk_channels=spec.trunk_channels,
        trunk_blocks=spec.trunk_blocks,
        utility_hidden=spec.utility_hidden,
        value_head=spec.value_head,
    )


def transplant_weights(
    source: PreferenceNet,
    target: PreferenceNet,
) -> int:
    """Copy compatible weights from source to target.

    Returns the number of parameters transplanted.
    """
    source_sd = source.state_dict()
    target_sd = target.state_dict()
    transplanted = 0

    new_sd: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, target_param in target_sd.items():
        if key in source_sd and source_sd[key].shape == target_param.shape:
            new_sd[key] = source_sd[key].clone()
            transplanted += target_param.numel()
        else:
            new_sd[key] = target_param

    target.load_state_dict(new_sd)
    return transplanted


def build_with_transplant(
    spec: ArchSpec,
    source: PreferenceNet,
) -> PreferenceNet:
    """Build a new model from spec and transplant compatible weights from source."""
    target = build_from_spec(spec)
    count = transplant_weights(source, target)
    logger.debug("Transplanted %d parameters from source", count)
    return target
