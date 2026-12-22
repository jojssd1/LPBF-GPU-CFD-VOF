"""Read-only PVD / legacy ASCII VTK STRUCTURED_POINTS loader.

Detects exact C-order vs Fortran-order (`order=F` comment line) from the file
header so old Golden snapshots (z-fastest) and new snapshots (x-fastest) are
both read with zero axis scrambling. Refuses VTI index-unit mixing.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


@dataclass(frozen=True)
class PVDFrame:
    index: int
    timestep_s: float
    step: int
    path: Path


@dataclass
class VTKSnapshot:
    path: Path
    order: str                          # "C" or "F"
    shape: tuple[int, int, int]         # (nx, ny, nz)
    origin_m: tuple[float, float, float]
    spacing_m: tuple[float, float, float]
    fields: dict[str, np.ndarray]
    velocity_m_s: np.ndarray | None
    warnings: list[str]

    @property
    def dx(self) -> float:
        return self.spacing_m[0]

    @property
    def dy(self) -> float:
        return self.spacing_m[1]

    @property
    def dz(self) -> float:
        return self.spacing_m[2]


def _extract_step_from_name(name: str, fallback: int) -> int:
    stem = Path(name).stem
    for tok in reversed(stem.split("_")):
        if tok.isdigit():
            return int(tok)
    return fallback


def read_pvd_collection(pvd_path: str | Path) -> list[PVDFrame]:
    """Parse a ParaView XML .pvd collection with real non-uniform timestamps [s]."""
    p = Path(pvd_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"PVD file not found: {p}")
    if p.suffix.lower() != ".pvd":
        raise ValueError(f"Expected .pvd collection (do not mix VTI index files): {p}")
    tree = ET.parse(p)
    root = tree.getroot()
    frames: list[PVDFrame] = []
    seen_files: set[Path] = set()
    prev_t = -1.0
    for idx, ds in enumerate(root.findall(".//DataSet")):
        t_raw = ds.attrib.get("timestep")
        f_rel = ds.attrib.get("file")
        if t_raw is None or f_rel is None:
            raise ValueError(f"Malformed DataSet entry at index {idx} in {p}")
        t_s = float(t_raw)
        if not np.isfinite(t_s):
            raise ValueError(f"Non-finite timestep at index {idx} in {p}")
        if t_s < prev_t:
            raise ValueError(f"Non-monotonic timesteps in {p}: {prev_t} -> {t_s}")
        fp = (p.parent / f_rel).resolve()
        if fp.suffix.lower() == ".vti":
            raise ValueError("Refusing to mix VTI index frames with legacy VTK collection")
        if fp in seen_files:
            raise ValueError(f"Duplicate VTK frame entry in PVD: {fp}")
        if not fp.exists():
            raise FileNotFoundError(f"Missing VTK frame referenced by PVD: {fp}")
        seen_files.add(fp)
        prev_t = t_s
        frames.append(PVDFrame(index=idx, timestep_s=t_s, step=_extract_step_from_name(f_rel, idx), path=fp))
    if not frames:
        raise ValueError(f"No frames found in PVD: {p}")
    return frames


def file_signature(p: Path) -> str:
    st = p.stat()
    raw = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def read_vtk_structured_points(
    vtk_path: str | Path,
    *,
    require_fields: tuple[str, ...] = ("phi", "temperature_K"),
    skip_vectors: bool = False,
    only_fields: tuple[str, ...] | None = None,
) -> VTKSnapshot:
    """Fast, exact byte-slice reader for legacy ASCII STRUCTURED_POINTS VTK snapshots."""
    p = Path(vtk_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"VTK file not found: {p}")
    raw = p.read_bytes()
    n_bytes = len(raw)
    if n_bytes < 64:
        raise ValueError(f"Truncated VTK file: {p}")

    # Parse compact header lines before POINT_DATA / first field block
    def _next_line(pos: int) -> tuple[bytes, int]:
        nl = raw.find(b"\n", pos)
        if nl < 0:
            return raw[pos:].rstrip(b"\r"), n_bytes
        return raw[pos:nl].rstrip(b"\r"), nl + 1

    _, pos = _next_line(0)            # line 0: version
    hdr_b, pos = _next_line(pos)      # line 1: comment
    order = "F" if b"order=F" in hdr_b else "C"

    nx = ny = nz = 0
    origin = (0.0, 0.0, 0.0)
    spacing = (0.0, 0.0, 0.0)
    fields: dict[str, np.ndarray] = {}
    velocity: np.ndarray | None = None
    warnings: list[str] = []
    wanted = set(only_fields) if only_fields is not None else None

    def _find_next_section(start: int) -> int:
        best = n_bytes
        for marker in (b"\nSCALARS ", b"\nVECTORS ", b"\nCELL_DATA ", b"\nFIELD "):
            idx = raw.find(marker, start)
            if 0 <= idx < best:
                best = idx
        return best

    while pos < n_bytes:
        line_b, next_pos = _next_line(pos)
        s = line_b.strip()
        if not s:
            pos = next_pos
            continue
        if s.startswith(b"DIMENSIONS"):
            toks = s.split()
            nx, ny, nz = int(toks[1]), int(toks[2]), int(toks[3])
            pos = next_pos
        elif s.startswith(b"ORIGIN"):
            toks = s.split()
            origin = (float(toks[1]), float(toks[2]), float(toks[3]))
            pos = next_pos
        elif s.startswith(b"SPACING"):
            toks = s.split()
            spacing = (float(toks[1]), float(toks[2]), float(toks[3]))
            pos = next_pos
        elif s.startswith(b"SCALARS"):
            name = s.split()[1].decode("ascii", errors="replace")
            # Skip LOOKUP_TABLE line
            _, data_start = _next_line(next_pos)
            sec_end = _find_next_section(data_start)
            pos = sec_end + 1 if sec_end < n_bytes else n_bytes
            if wanted is not None and name not in wanted:
                continue
            need = nx * ny * nz
            vals = np.fromstring(raw[data_start:sec_end], sep=" ", count=need, dtype=np.float64)
            if vals.size < need:
                raise ValueError(f"Field '{name}' truncated in {p}: got {vals.size}/{need}")
            arr = vals.reshape((nx, ny, nz), order=order)
            fields[name] = np.ascontiguousarray(arr)
        elif s.startswith(b"VECTORS"):
            data_start = next_pos
            sec_end = _find_next_section(data_start)
            pos = sec_end + 1 if sec_end < n_bytes else n_bytes
            if skip_vectors or wanted is not None:
                continue
            need = nx * ny * nz
            arr = np.fromstring(raw[data_start:sec_end], sep=" ", count=need * 3, dtype=np.float64)
            if arr.size < need * 3:
                warnings.append(f"vector field truncated ({arr.size}/{need * 3})")
            else:
                velocity = np.ascontiguousarray(arr.reshape((nx, ny, nz, 3), order=order))
        else:
            pos = next_pos

    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"Invalid DIMENSIONS in {p}: {(nx, ny, nz)}")
    if min(spacing) <= 0.0:
        raise ValueError(f"Invalid SPACING in {p}: {spacing}")
    for req in require_fields:
        if req not in fields:
            raise ValueError(f"Missing required field '{req}' in {p}")
    for name, arr in fields.items():
        if not np.isfinite(arr).all():
            n_bad = int(np.size(arr) - np.isfinite(arr).sum())
            warnings.append(f"field '{name}' contains {n_bad} non-finite values")
    if "phi" in fields:
        phi = fields["phi"]
        if phi.min() < -1e-4 or phi.max() > 1.0 + 1e-4:
            warnings.append(f"phi out of [0,1]: [{phi.min():.4g}, {phi.max():.4g}]")
    if "temperature_K" in fields:
        t = fields["temperature_K"]
        if t.min() < 0.0:
            warnings.append(f"negative temperature_K detected: min={t.min():.2f}")

    return VTKSnapshot(
        path=p,
        order=order,
        shape=(nx, ny, nz),
        origin_m=origin,
        spacing_m=spacing,
        fields=fields,
        velocity_m_s=velocity,
        warnings=warnings,
    )
