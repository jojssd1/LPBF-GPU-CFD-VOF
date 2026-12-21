"""Convert run_coupled_case.py C/F-order ASCII VTK snapshots into standard Fortran-order
binary Legacy VTK STRUCTURED_POINTS files + case.pvd for instant ParaView 3D animation.

Fixes the C-order vs VTK Fortran-order axis mismatch and aligns coordinates to FLOW-3D
physical microns (substrate top at Z = 0 um, tracks at Y = -100, 0, +100 um).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


X_OFFSET_UM = 28.0
Y_OFFSET_UM = 240.0
Z_OFFSET_UM = 180.0


def parse_solver_vtk(path: Path) -> tuple[tuple[int, int, int], float, dict[str, np.ndarray], np.ndarray | None]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    order = "F" if "order=F" in lines[1] else "C"  # old solver snapshots had z fastest
    nx = ny = nz = 0
    dx = 6e-6
    scalars: dict[str, np.ndarray] = {}
    vectors: np.ndarray | None = None
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line.startswith("DIMENSIONS"):
            p = line.split()
            nx, ny, nz = int(p[1]), int(p[2]), int(p[3])
        elif line.startswith("SPACING"):
            dx = float(line.split()[1])
        elif line.startswith("SCALARS"):
            name = line.split()[1]
            i += 2  # skip LOOKUP_TABLE default
            need = nx * ny * nz
            vals = np.fromstring(" ".join(lines[i : i + need]), sep=" ", count=need, dtype=np.float32)
            # Fallback if multiple values per line or blank lines
            if vals.size < need:
                buf = []
                while i < n and len(buf) < need:
                    s = lines[i].strip()
                    if s:
                        buf.extend(float(t) for t in s.split())
                    i += 1
                vals = np.array(buf[:need], dtype=np.float32)
            else:
                i += need
            scalars[name] = vals.reshape((nx, ny, nz), order=order)
            continue
        elif line.startswith("VECTORS"):
            i += 1
            need = nx * ny * nz
            vec_lines = lines[i : i + need]
            arr = np.fromstring(" ".join(vec_lines), sep=" ", count=need * 3, dtype=np.float32)
            if arr.size == need * 3:
                vectors = arr.reshape(-1, 3).reshape((nx, ny, nz, 3), order=order)
            i += need
            continue
        i += 1
    return (nx, ny, nz), dx, scalars, vectors


def write_paraview_vti(
    out_path: Path,
    dims: tuple[int, int, int],
    dx_um: float,
    scalars: dict[str, np.ndarray],
    vectors: np.ndarray | None,
) -> None:
    """Write standard VTK XML ImageData (.vti) with raw little-endian appended binary data,
    natively supported by ParaView's .pvd (vtkXMLCollectionReader)."""
    import struct

    nx, ny, nz = dims
    ox = 0.5 * dx_um - X_OFFSET_UM
    oy = 0.5 * dx_um - Y_OFFSET_UM
    oz = 0.5 * dx_um - Z_OFFSET_UM

    keep_scalars = ("phi", "temperature_K", "liquid_fraction", "speed_m_s", "pressure_Pa")
    arrays: list[tuple[str, int, bytes]] = []
    for name in keep_scalars:
        if name not in scalars:
            continue
        # VTK ImageData point order is Fortran (i fastest, then j, then k), little-endian Float32
        raw = np.asfortranarray(scalars[name], dtype="<f4").ravel(order="F").tobytes()
        arrays.append((name, 1, raw))
    if vectors is not None:
        # (nx, ny, nz, 3) -> point index Fortran order (i fastest, j, k), component (0,1,2) innermost
        vec_f = np.ascontiguousarray(np.transpose(vectors, (2, 1, 0, 3)), dtype="<f4")
        arrays.append(("velocity_m_s", 3, vec_f.tobytes()))

    da_xml = []
    offset = 0
    for name, ncomp, raw in arrays:
        da_xml.append(
            f'        <DataArray type="Float32" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{offset}"/>'
        )
        offset += 4 + len(raw)

    vec_attr = ' Vectors="velocity_m_s"' if vectors is not None else ""
    xml_head = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian" header_type="UInt32">\n'
        f'  <ImageData WholeExtent="0 {nx-1} 0 {ny-1} 0 {nz-1}" '
        f'Origin="{ox:.6g} {oy:.6g} {oz:.6g}" Spacing="{dx_um:.6g} {dx_um:.6g} {dx_um:.6g}">\n'
        f'    <Piece Extent="0 {nx-1} 0 {ny-1} 0 {nz-1}">\n'
        f'      <PointData Scalars="phi"{vec_attr}>\n'
        + "\n".join(da_xml)
        + "\n      </PointData>\n"
        "    </Piece>\n"
        "  </ImageData>\n"
        '  <AppendedData encoding="raw">\n_'
    ).encode("ascii")

    with out_path.open("wb") as fh:
        fh.write(xml_head)
        for _name, _ncomp, raw in arrays:
            fh.write(struct.pack("<I", len(raw)))
            fh.write(raw)
        fh.write(b"\n  </AppendedData>\n</VTKFile>\n")


def load_step_times(diag_csv: Path | None) -> dict[int, float]:
    if diag_csv is None or not diag_csv.exists():
        return {}
    steps, times = [], []
    with diag_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            steps.append(int(float(row["step"])))
            times.append(float(row["t_us"]))
    return dict(zip(steps, times))


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert solver VTKs to binary ParaView-ready VTK + case.pvd.")
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--diag-csv", default=None)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_times = load_step_times(Path(args.diag_csv) if args.diag_csv else None)
    sorted_steps = sorted(step_times.keys())

    vtks = sorted(in_dir.glob("frame_*.vtk"))
    pvd_entries: list[tuple[float, str]] = []
    for vp in vtks:
        step = int(vp.stem.split("_")[-1])
        if step == 0:
            t_us = 0.0
        elif step in step_times:
            t_us = step_times[step]
        elif sorted_steps:
            nearest = min(sorted_steps, key=lambda s: abs(s - step))
            t_us = step_times[nearest]
        else:
            t_us = float(step)
        dims, dx_m, scalars, vectors = parse_solver_vtk(vp)
        out_name = vp.stem + ".vti"
        write_paraview_vti(out_dir / out_name, dims, dx_m * 1e6, scalars, vectors)
        pvd_entries.append((t_us, out_name))
        print(f"  Converted {vp.name} (t = {t_us:.2f} us) -> {out_dir / out_name}", flush=True)

    pvd_path = out_dir / "case.pvd"
    with pvd_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write('<?xml version="1.0"?>\n')
        fh.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        fh.write('  <Collection>\n')
        for t_us, fname in pvd_entries:
            fh.write(f'    <DataSet timestep="{t_us:.4f}" group="" part="0" file="{fname}"/>\n')
        fh.write('  </Collection>\n')
        fh.write('</VTKFile>\n')
    print(f"DONE: {len(pvd_entries)} binary ParaView frames + {pvd_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
