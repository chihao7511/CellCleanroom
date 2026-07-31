"""Compatibility settings for running the official UCE command line."""

from __future__ import annotations


def configure_anndata_write_compat(anndata_module) -> None:
    """Use the stable pre-0.11 string representation for UCE intermediates."""
    if hasattr(anndata_module.settings, "allow_write_nullable_strings"):
        anndata_module.settings.allow_write_nullable_strings = False

