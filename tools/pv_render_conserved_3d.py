"""Render 3 ParaView 3D views of Old GOLDEN (35262) vs New Conserved (37237) + 3D X-Ray Trapped Bubbles."""
from __future__ import annotations

from pathlib import Path
from paraview.simple import (
    Clip,
    ColorBy,
    Contour,
    GetActiveViewOrCreate,
    GetColorTransferFunction,
    GetScalarBar,
    Hide,
    OpenDataFile,
    Render,
    SaveScreenshot,
    Show,
    paraview,
)

paraview.simple._DisableFirstRenderCameraReset()

ROOT = Path(r"c:\Users\user\WorkBuddy\2026-11-28-03-00-24\vof3d_solver_gpu_resident_20261201")
PV_DIR = ROOT / "runs/flow3d_tc4_s3_conserved_6um/paraview"
OUT_DIR = ROOT / "reports/pv_conserved_3d"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_view(w: int = 1280, h: int = 800):
    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [w, h]
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = "Single Color"
    view.Background = [0.24, 0.25, 0.27]
    view.OrientationAxesVisibility = 1
    view.CameraPosition = [620.0, 920.0, 820.0]
    view.CameraFocalPoint = [490.0, 0.0, -35.0]
    view.CameraViewUp = [-0.14, -0.64, 0.75]
    view.CameraParallelProjection = 0
    return view


def render_solid(vti_path: Path, out_png: Path, view):
    src = OpenDataFile(str(vti_path))
    clip = Clip(Input=src)
    clip.ClipType = "Scalar"
    clip.Scalars = ["POINTS", "phi"]
    clip.Value = 0.5
    clip.Invert = 0

    disp = Show(clip, view)
    disp.Representation = "Surface"
    disp.Specular = 0.20
    disp.SpecularPower = 22.0
    ColorBy(disp, ("POINTS", "temperature_K"))
    lut = GetColorTransferFunction("temperature_K")
    for preset in ("Turbo", "Rainbow Uniform", "Cool to Warm (Extended)"):
        try:
            if lut.ApplyPreset(preset, True):
                break
        except Exception:
            pass
    lut.RescaleTransferFunction(300.0, 1500.0)
    sb = GetScalarBar(lut, view)
    sb.Title = "T [K]"
    sb.ComponentTitle = ""
    sb.TitleColor = [0.95, 0.95, 0.95]
    sb.LabelColor = [0.92, 0.92, 0.92]
    sb.TitleFontSize = 18
    sb.LabelFontSize = 15
    sb.ScalarBarLength = 0.40
    sb.WindowLocation = "Lower Right Corner"
    disp.SetScalarBarVisibility(view, True)

    Render(view)
    SaveScreenshot(str(out_png), view, ImageResolution=[1280, 800])
    Hide(clip, view)
    return src, clip, disp


def main() -> int:
    view = setup_view(1280, 800)

    # 1. Old GOLDEN (freeze=ON)
    render_solid(PV_DIR / "old_35262.vti", OUT_DIR / "panel1_old_golden_3d.png", view)

    # 2. New Conserved (freeze=OFF)
    src_n, clip_n, disp_n = render_solid(PV_DIR / "conserved_37237.vti", OUT_DIR / "panel2_conserved_3d.png", view)

    # 3. X-Ray Translucent Metal + Bright Red 3D Closed Bubbles
    disp_n = Show(clip_n, view)
    disp_n.Representation = "Surface"
    ColorBy(disp_n, None)
    disp_n.DiffuseColor = [0.72, 0.78, 0.85]
    disp_n.Opacity = 0.24
    disp_n.SetScalarBarVisibility(view, False)

    pores = Contour(Input=src_n)
    pores.ContourBy = ["POINTS", "closed_pore"]
    pores.Isosurfaces = [0.5]
    p_disp = Show(pores, view)
    p_disp.Representation = "Surface"
    ColorBy(p_disp, None)
    p_disp.DiffuseColor = [1.0, 0.15, 0.12]
    p_disp.Specular = 0.35
    p_disp.Opacity = 1.0

    # Slightly closer top-oblique angle for X-ray bubbles
    view.CameraPosition = [540.0, 720.0, 760.0]
    view.CameraFocalPoint = [490.0, 0.0, -25.0]
    Render(view)
    SaveScreenshot(str(OUT_DIR / "panel3_conserved_xray_bubbles.png"), view, ImageResolution=[1280, 800])
    print("PARAVIEW_3D_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
