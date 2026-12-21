"""Run the boundary probe with Warp array assertions in an isolated process."""
from pathlib import Path
import subprocess
import sys


def test_void_donor_boundary_reads():
    import pytest
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    # A device assertion invalidates the context for all subsequent tests.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)


if __name__ == "__main__":
    import numpy as np
    import warp as wp

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    wp.config.mode = "debug"
    wp.config.verify_cuda = True
    wp.init()
    from lpbf_ops.vof_warp import _void_subcell_geometry

    shape = (5, 6, 7)
    for cell in [(0, 0, 0), (4, 5, 6), (0, 3, 3), (4, 3, 3),
                 (2, 0, 3), (2, 5, 3), (2, 2, 0), (2, 2, 6)]:
        p = np.zeros(shape, dtype=np.float64)
        p[cell] = .01
        phi = wp.from_numpy(p.ravel(), device="cuda")
        normal = wp.zeros(3*p.size, dtype=wp.float64, device="cuda")
        alpha = wp.zeros_like(phi)
        wp.launch(_void_subcell_geometry, dim=p.size,
                  inputs=[phi, normal, alpha, *shape, wp.float64(.05)], device="cuda")
        wp.synchronize()
        np.testing.assert_allclose(alpha.numpy().reshape(shape)[cell], np.cbrt(.01),
                                   rtol=0, atol=1.e-12)
