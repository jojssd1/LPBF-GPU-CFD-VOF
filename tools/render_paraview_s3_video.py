"""Headless ParaView 6.2.0 (pvpython) 1080p animation renderer matching the user's
Clip-Scalar (phi >= 0.5) 3D style, with clean timestamp overlay and no UI chrome.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from paraview.simple import (
    AnnotateTimeFilter,
    Clip,
    ColorBy,
    GetActiveViewOrCreate,
    GetAnimationScene,
    GetColorTransferFunction,
    GetScalarBar,
    OpenDataFile,
    Render,
    SaveScreenshot,
    Show,
    paraview,
)


paraview.simple._DisableFirstRenderCameraReset()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pvd", required=True)
    ap.add_argument("--out-frames-dir", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    out_dir = Path(args.out_frames_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src = OpenDataFile(str(Path(args.pvd).resolve()))
    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [args.width, args.height]
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = "Single Color"
    view.Background = [0.36, 0.35, 0.34]  # clean studio warm-gray matching reference
    view.OrientationAxesVisibility = 1

    # Clip by Scalar phi >= 0.5 (Invert = 0): smooth interpolated surface + solid substrate sides
    clip = Clip(Input=src)
    clip.ClipType = "Scalar"
    clip.Scalars = ["POINTS", "phi"]
    clip.Value = 0.5
    clip.Invert = 0

    disp = Show(clip, view)
    disp.Representation = "Surface"
    disp.Specular = 0.18
    disp.SpecularPower = 20.0

    ColorBy(disp, ("POINTS", "temperature_K"))
    lut = GetColorTransferFunction("temperature_K")
    for preset in ("Cool to Warm (Extended)", "Cool to Warm", "Turbo", "Rainbow Uniform"):
        try:
            if lut.ApplyPreset(preset, True):
                break
        except Exception:
            pass
    lut.RescaleTransferFunction(300.0, 3300.0)

    sb = GetScalarBar(lut, view)
    sb.Title = "temperature_K"
    sb.ComponentTitle = ""
    sb.TitleColor = [0.95, 0.95, 0.95]
    sb.LabelColor = [0.92, 0.92, 0.92]
    sb.TitleFontSize = 18
    sb.LabelFontSize = 15
    sb.ScalarBarLength = 0.38
    sb.WindowLocation = "Lower Right Corner"
    disp.SetScalarBarVisibility(view, True)

    # Clean timestamp overlay in top-left
    ann = AnnotateTimeFilter(Input=src)
    ann.Format = "Time: {time:7.1f} us"
    ann_disp = Show(ann, view)
    ann_disp.FontSize = 22
    ann_disp.Color = [0.96, 0.96, 0.96]
    ann_disp.WindowLocation = "Upper Left Corner"

    # Match reference oblique 3D camera (X pointing left, Y forward-down, Z up)
    view.CameraPosition = [620.0, 920.0, 820.0]
    view.CameraFocalPoint = [490.0, 0.0, -35.0]
    view.CameraViewUp = [-0.14, -0.64, 0.75]
    view.CameraParallelProjection = 0

    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    tk = scene.TimeKeeper
    times = list(tk.TimestepValues)
    print(f"Rendering {len(times)} frames at {args.width}x{args.height}...", flush=True)

    for idx, t_val in enumerate(times):
        tk.Time = t_val
        scene.AnimationTime = t_val
        Render(view)
        png_p = out_dir / f"frame_{idx:04d}.png"
        SaveScreenshot(str(png_p), view, ImageResolution=[args.width, args.height])
        if idx % 10 == 0 or idx == len(times) - 1:
            print(f"  [{idx+1:2d}/{len(times)}] t = {t_val:7.2f} us -> {png_p.name}", flush=True)

    print("ALL_FRAMES_RENDERED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
