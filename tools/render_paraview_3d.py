"""Offscreen ParaView 6.x (pvpython) 3D morphology renderer for LPBF VOF .vti / case.pvd datasets.

Generates publication-grade 3D Contour (phi=0.5) screenshots colored by temperature_K:
- 3D isometric overview (powder bed + solidified tracks + active keyhole)
- 3D clipped longitudinal view (Y-plane clip through active track)
- Optional full animation export (--pvd + --out-video)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from paraview.simple import (
    Clip,
    ColorBy,
    Contour,
    GetActiveViewOrCreate,
    GetColorTransferFunction,
    GetScalarBar,
    OpenDataFile,
    Render,
    SaveAnimation,
    SaveScreenshot,
    Show,
    Hide,
    paraview,
)


paraview.simple._DisableFirstRenderCameraReset()


def setup_scene(src, view):
    view.ViewSize = [1600, 960]
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = "Gradient"
    view.Background = [0.10, 0.12, 0.16]
    view.Background2 = [0.03, 0.04, 0.06]
    view.OrientationAxesVisibility = 1

    contour = Contour(Input=src)
    contour.ContourBy = ["POINTS", "phi"]
    contour.Isosurfaces = [0.5]
    contour.ComputeNormals = 1
    contour.ComputeScalars = 1

    disp = Show(contour, view)
    disp.Representation = "Surface"
    disp.Interpolation = "PBR" if hasattr(disp, "Metallic") else "Gouraud"
    if hasattr(disp, "Specular"):
        disp.Specular = 0.25
        disp.SpecularPower = 24.0
    if hasattr(disp, "Metallic"):
        disp.Metallic = 0.25
        disp.Roughness = 0.45

    ColorBy(disp, ("POINTS", "temperature_K"))
    lut = GetColorTransferFunction("temperature_K")
    for _preset in ("Turbo", "Rainbow Uniform", "Rainbow Desaturated", "Jet"):
        try:
            if lut.ApplyPreset(_preset, True):
                break
        except Exception:
            pass
    lut.RescaleTransferFunction(300.0, 3800.0)

    sb = GetScalarBar(lut, view)
    sb.Title = "Temperature [K]"
    sb.ComponentTitle = ""
    sb.TitleColor = [0.92, 0.94, 0.98]
    sb.LabelColor = [0.85, 0.88, 0.92]
    sb.TitleFontSize = 16
    sb.LabelFontSize = 13
    sb.ScalarBarLength = 0.45
    sb.WindowLocation = "Lower Right Corner"
    disp.SetScalarBarVisibility(view, True)
    return contour, disp, lut


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help=".vti file or case.pvd")
    ap.add_argument("--out-iso", default=None, help="Output 3D isometric PNG")
    ap.add_argument("--out-clip", default=None, help="Output 3D clipped PNG")
    ap.add_argument("--clip-y", type=float, default=0.0, help="Y plane [um] for longitudinal clip")
    ap.add_argument("--out-anim", default=None, help="Output animation (.avi or .png sequence)")
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    src = OpenDataFile(str(Path(args.input).resolve()))
    view = GetActiveViewOrCreate("RenderView")
    contour, disp, lut = setup_scene(src, view)

    # 1) Isometric 3D view
    view.CameraPosition = [500.0, -780.0, 560.0]
    view.CameraFocalPoint = [500.0, -10.0, -10.0]
    view.CameraViewUp = [0.0, 0.55, 0.84]
    view.CameraParallelProjection = 0
    Render(view)

    if args.out_iso:
        Path(args.out_iso).parent.mkdir(parents=True, exist_ok=True)
        SaveScreenshot(str(Path(args.out_iso).resolve()), view, ImageResolution=[1600, 960])
        print(f"Saved 3D ISO screenshot -> {args.out_iso}")

    if args.out_anim:
        Path(args.out_anim).parent.mkdir(parents=True, exist_ok=True)
        SaveAnimation(
            str(Path(args.out_anim).resolve()),
            view,
            ImageResolution=[1600, 960],
            FrameRate=int(args.fps),
        )
        print(f"Saved 3D animation -> {args.out_anim}")

    # 2) Longitudinal Y-clipped 3D view
    if args.out_clip:
        Hide(contour, view)
        clip = Clip(Input=src)
        clip.ClipType = "Plane"
        clip.ClipType.Origin = [500.0, float(args.clip_y), 0.0]
        clip.ClipType.Normal = [0.0, -1.0, 0.0]

        clip_c = Contour(Input=clip)
        clip_c.ContourBy = ["POINTS", "phi"]
        clip_c.Isosurfaces = [0.5]
        clip_c.ComputeNormals = 1
        d2 = Show(clip_c, view)
        d2.Representation = "Surface"
        ColorBy(d2, ("POINTS", "temperature_K"))
        d2.SetScalarBarVisibility(view, True)

        # Also show solid cut face of metal (phi >= 0.5) on the clip plane
        view.CameraPosition = [480.0, -680.0, 210.0]
        view.CameraFocalPoint = [480.0, float(args.clip_y), -15.0]
        view.CameraViewUp = [0.0, 0.25, 0.97]
        Render(view)
        Path(args.out_clip).parent.mkdir(parents=True, exist_ok=True)
        SaveScreenshot(str(Path(args.out_clip).resolve()), view, ImageResolution=[1600, 960])
        print(f"Saved 3D CLIP screenshot -> {args.out_clip}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
