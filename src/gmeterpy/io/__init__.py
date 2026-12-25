"""Readers and writers for prepared gravity models."""

from .ocean_loading import read_ocean_loading, write_ocean_loading

__all__ = ["read_ocean_loading", "write_ocean_loading"]
