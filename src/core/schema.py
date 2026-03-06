"""Validation helpers for Carlo data structures."""

from __future__ import annotations

from .models import ArchSpec


def validate_arch_spec(spec: ArchSpec) -> list[str]:
    """Return list of validation errors (empty if valid)."""
    errors: list[str] = []
    if spec.in_channels < 1:
        errors.append("in_channels must be >= 1")
    if spec.trunk_channels < 1:
        errors.append("trunk_channels must be >= 1")
    if spec.trunk_blocks < 0:
        errors.append("trunk_blocks must be >= 0")
    if spec.utility_hidden < 1:
        errors.append("utility_hidden must be >= 1")
    return errors


def ensure_valid_arch_spec(spec: ArchSpec) -> ArchSpec:
    """Clamp an ArchSpec to valid ranges."""
    return ArchSpec(
        in_channels=max(1, spec.in_channels),
        trunk_channels=max(1, spec.trunk_channels),
        trunk_blocks=max(0, spec.trunk_blocks),
        utility_hidden=max(1, spec.utility_hidden),
        value_head=spec.value_head,
    )
