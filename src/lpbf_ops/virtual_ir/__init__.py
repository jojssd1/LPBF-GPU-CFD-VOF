"""Offline Virtual Infrared (IR) Camera forward model for GPU-VOF LPBF fields.

Strictly read-only diagnostic post-processor: never modifies the CFD solver,
physics, time stepping, default configs, or existing output formats.
"""
from __future__ import annotations

from .config import (
    CameraConfig,
    EmissivityConfig,
    InversionConfig,
    RayTraceConfig,
    SpectralConfig,
    VirtualIRConfig,
    load_config,
)
from .io_vtk import PVDFrame, VTKSnapshot, read_pvd_collection, read_vtk_structured_points
from .radiometry import (
    band_integrated_radiance,
    emissivity_value,
    invert_radiance_to_temperature,
    planck_spectral_radiance,
)

__all__ = [
    "CameraConfig",
    "EmissivityConfig",
    "InversionConfig",
    "RayTraceConfig",
    "SpectralConfig",
    "VirtualIRConfig",
    "PVDFrame",
    "VTKSnapshot",
    "load_config",
    "read_pvd_collection",
    "read_vtk_structured_points",
    "planck_spectral_radiance",
    "band_integrated_radiance",
    "emissivity_value",
    "invert_radiance_to_temperature",
]
