"""Typed JSON configuration schema and strict validation for Virtual IR."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SpectralConfig:
    """SI spectral band definition."""
    mode: str = "monochromatic"            # "monochromatic" | "band"
    wavelength_nm: float = 850.0           # central/monochromatic wavelength [nm]
    band_min_nm: float = 800.0
    band_max_nm: float = 900.0
    n_quad: int = 9                        # quadrature points for band mode
    response_type: str = "boxcar"          # "boxcar" | "gaussian" | "tabulated"
    response_csv: str | None = None
    output_unit: str = "W/(m^2*sr)"        # "W/(m^2*sr*m)" for mono, "W/(m^2*sr)" for band

    def validate(self) -> None:
        if self.mode not in ("monochromatic", "band"):
            raise ValueError(f"Unsupported spectral.mode: {self.mode}")
        if self.wavelength_nm <= 0.0:
            raise ValueError("spectral.wavelength_nm must be positive")
        if self.mode == "band":
            if self.band_max_nm <= self.band_min_nm or self.band_min_nm <= 0.0:
                raise ValueError("Invalid spectral band limits")
            if self.n_quad < 2:
                raise ValueError("spectral.n_quad must be >= 2")
        if self.response_type not in ("boxcar", "gaussian", "tabulated"):
            raise ValueError(f"Unsupported spectral.response_type: {self.response_type}")


@dataclass(frozen=True)
class EmissivityConfig:
    """Surface emissivity & directional reflection law (values strictly in [0, 1])."""
    mode: str = "phase"                    # "fixed" | "phase"
    eps_fixed: float = 0.35
    eps_solid: float = 0.35
    eps_liquid: float = 0.25
    eps_resolidified: float | None = None  # applied only when history mask is available
    angular_law: str = "isotropic"         # "isotropic" | "schlick" | "conductor_fresnel"
    angular_n: float = 3.2                 # used only for conductor_fresnel
    angular_k: float = 4.0                 # used only for conductor_fresnel
    is_demo_parameter: bool = True
    note: str = "Demo uncalibrated emissivity; sensitivity sweep required."

    def validate(self) -> None:
        if self.mode not in ("fixed", "phase"):
            raise ValueError(f"Unsupported emissivity.mode: {self.mode}")
        for name, v in (
            ("eps_fixed", self.eps_fixed),
            ("eps_solid", self.eps_solid),
            ("eps_liquid", self.eps_liquid),
        ):
            if not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"emissivity.{name} must be in [0, 1], got {v}")
        if self.eps_resolidified is not None and not (0.0 <= float(self.eps_resolidified) <= 1.0):
            raise ValueError("emissivity.eps_resolidified must be in [0, 1]")
        if self.angular_law not in ("isotropic", "schlick", "conductor_fresnel"):
            raise ValueError(f"Unsupported emissivity.angular_law: {self.angular_law}")


@dataclass(frozen=True)
class RayTraceConfig:
    """Backward thermal-radiation path tracing configuration."""
    geometry: str = "plic"                 # "plic" | "iso_phi"
    iso_phi: float = 0.5
    phi_hit_min: float = 1.0e-9            # minimum VOF fill fraction treated as opaque PLIC surface (explicit, never silent)
    reflection_model: str = "specular"     # "specular" | "diffuse"
    max_bounces: int = 16
    min_weight: float = 1.0e-4
    diffuse_samples: int = 16
    seed: int = 20261222
    env_temperature_K: float = 300.0
    self_hit_eps_cells: float = 1.0e-3
    view_azim_deg: float = 0.0             # camera tilt azimuth [deg]
    view_tilt_deg: float = 0.0             # 0 = nadir (looking along -Z)
    rays_per_voxel_xy: int = 1             # supersampling factor over CFD grid
    roi_margin_um: float = 0.0
    temp_reconstruction: str = "metal_side"  # "metal_side" | "nearest_metal"
    flatten_surface: bool = False          # flat-plane control experiment
    max_vram_gb: float = 7.2

    def validate(self) -> None:
        if self.geometry not in ("plic", "iso_phi"):
            raise ValueError(f"Unsupported raytrace.geometry: {self.geometry}")
        if self.reflection_model not in ("specular", "diffuse"):
            raise ValueError(f"Unsupported raytrace.reflection_model: {self.reflection_model}")
        if self.max_bounces < 0:
            raise ValueError("raytrace.max_bounces must be >= 0")
        if not (0.0 <= self.min_weight < 1.0):
            raise ValueError("raytrace.min_weight must be in [0, 1)")
        if self.diffuse_samples < 1:
            raise ValueError("raytrace.diffuse_samples must be >= 1")
        if self.env_temperature_K < 0.0:
            raise ValueError("raytrace.env_temperature_K must be >= 0")
        if self.temp_reconstruction not in ("metal_side", "nearest_metal"):
            raise ValueError(f"Unsupported temp_reconstruction: {self.temp_reconstruction}")
        if self.rays_per_voxel_xy < 1:
            raise ValueError("rays_per_voxel_xy must be >= 1")
        if not (0.0 < self.phi_hit_min < 1.0):
            raise ValueError(f"raytrace.phi_hit_min must be in (0, 1), got {self.phi_hit_min}")


@dataclass(frozen=True)
class CameraConfig:
    """R5 linear optical imaging, exposure, noise and quantization config."""
    profile_name: str = "nist_style_demo"
    synthetic_calibration: bool = True
    pixel_pitch_um: float = 21.32          # sensor pitch projected at object plane
    psf_sigma_um: float = 12.0             # Gaussian optical PSF sigma [um] (0 disables)
    enable_psf: bool = True
    frame_rate_hz: float = 30000.0         # 30 kHz nominal
    exposure_us: float = 20.0              # 20 us integration window
    enable_exposure: bool = True
    gain_dl_per_radiance_s: float = 1.0e-3 # synthetic gain (auto-note if uncalibrated)
    gain_mode: str = "fixed"               # "fixed" | "anchor_ref_temp" (never per-frame!)
    anchor_temp_K: float = 2500.0
    anchor_dl: float = 1800.0
    black_level_dl: float = 0.0
    bit_depth: int = 12
    floor_zero_dl: float = 100.0           # < floor_zero_dl -> 0
    saturation_dl: float = 4095.0          # >= saturation_dl -> 4095 & mask=True
    enable_saturation: bool = True
    noise_sigma_dl: float = 0.0
    enable_shot_noise: bool = False
    seed: int = 20261222

    def validate(self) -> None:
        if self.pixel_pitch_um <= 0.0:
            raise ValueError("camera.pixel_pitch_um must be positive")
        if self.psf_sigma_um < 0.0:
            raise ValueError("camera.psf_sigma_um must be >= 0")
        if self.exposure_us < 0.0:
            raise ValueError("camera.exposure_us must be >= 0")
        if self.bit_depth < 4 or self.bit_depth > 32:
            raise ValueError("camera.bit_depth must be in [4, 32]")
        if self.saturation_dl <= self.floor_zero_dl:
            raise ValueError("camera.saturation_dl must exceed camera.floor_zero_dl")
        if self.gain_mode not in ("fixed", "anchor_ref_temp"):
            raise ValueError(f"Unsupported camera.gain_mode: {self.gain_mode}")


@dataclass(frozen=True)
class InversionConfig:
    """R6 material threshold & inversion settings."""
    material_name: str = "Ti-6Al-4V (TC4)"
    is_placeholder: bool = False
    T_solidus_K: float = 1878.15
    T_liquidus_K: float = 1928.15
    T_threshold_K: float = 1928.15         # TC4 liquidus (never use IN718's 1571.15 K!)
    scan_speed_m_s: float | None = 1.23
    scan_path_json: str | None = None
    substrate_top_um: float = 180.0
    reference_undisturbed_margin_um: float = 40.0


@dataclass(frozen=True)
class VirtualIRConfig:
    """Top-level Virtual IR configuration."""
    schema: str = "lpbf.virtual_ir.v1"
    name: str = "tc4_nist_style_demo"
    description: str = ""
    spectral: SpectralConfig = field(default_factory=SpectralConfig)
    emissivity: EmissivityConfig = field(default_factory=EmissivityConfig)
    raytrace: RayTraceConfig = field(default_factory=RayTraceConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    inversion: InversionConfig = field(default_factory=InversionConfig)

    def validate(self) -> None:
        self.spectral.validate()
        self.emissivity.validate()
        self.raytrace.validate()
        self.camera.validate()
        if self.inversion.T_threshold_K <= 0.0:
            raise ValueError("inversion.T_threshold_K must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def load_config(path: str | Path) -> VirtualIRConfig:
    """Load and strictly validate a VirtualIRConfig JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    cfg = VirtualIRConfig(
        schema=data.get("schema", "lpbf.virtual_ir.v1"),
        name=data.get("name", Path(path).stem),
        description=data.get("description", ""),
        spectral=SpectralConfig(**(data.get("spectral", {}) or {})),
        emissivity=EmissivityConfig(**(data.get("emissivity", {}) or {})),
        raytrace=RayTraceConfig(**(data.get("raytrace", {}) or {})),
        camera=CameraConfig(**(data.get("camera", {}) or {})),
        inversion=InversionConfig(**(data.get("inversion", {}) or {})),
    )
    cfg.validate()
    return cfg
