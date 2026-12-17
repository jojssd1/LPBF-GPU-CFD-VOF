"""Acceptance tests for the face-based operator layer.

Run:  python tests/test_operators.py      (from the project root)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops import (FaceMesh, advect_upwind, build_uniform, cell_gradient,  # noqa: E402
                      divergence, from_leaf, gradient, laplacian, project)


class FakeLeaf:
    """Minimal stand-in for clean_solver.StaticTwoLevelAMRGrid (unit finest spacing)."""

    def __init__(self, nx, ny, nz, mask, h=1.0):
        lower, stride = [], []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if mask[i, j, k]:
                        for o in np.ndindex(2, 2, 2):
                            lower.append((2 * i + o[0], 2 * j + o[1], 2 * k + o[2]))
                            stride.append(1)
                    else:
                        lower.append((2 * i, 2 * j, 2 * k))
                        stride.append(2)
        self.lower_index = np.asarray(lower, dtype=np.int64)
        self.stride = np.asarray(stride, dtype=np.int64)
        self.n_cells = len(lower)
        self.widths = self.stride[:, None] * np.ones(3) * h
        self.lower = self.lower_index * h
        self.upper = self.lower + self.widths
        self.centers = (self.lower + self.upper) / 2.0
        self.volumes = np.prod(self.widths, axis=1)
        # faces by unit-subface keys (same rule as clean_solver._build_faces)
        pending, internal, boundary = {}, {}, {}
        for cell, (lo, st) in enumerate(zip(self.lower_index, self.stride)):
            for axis in range(3):
                t = [d for d in range(3) if d != axis]
                for side in (-1, 1):
                    plane = int(lo[axis] + (st if side > 0 else 0))
                    for a in range(int(lo[t[0]]), int(lo[t[0]] + st)):
                        for b in range(int(lo[t[1]]), int(lo[t[1]] + st)):
                            key = (axis, plane, a, b)
                            if key not in pending:
                                pending[key] = (cell, side)
                            else:
                                other, os_ = pending.pop(key)
                                assert side != os_
                                l, r = (cell, other) if side > 0 else (other, cell)
                                internal.setdefault((l, r, axis), []).append(key)
        limits = 2 * np.array((nx, ny, nz))
        for key, (cell, side) in pending.items():
            axis = key[0]
            assert key[1] == (0 if side < 0 else limits[axis])
            boundary.setdefault((cell, axis, side), []).append(key)
        def geo(axis, keys):
            t = [d for d in range(3) if d != axis]
            c = np.zeros((len(keys), 3))
            c[:, axis] = [k[1] for k in keys]
            c[:, t[0]] = [k[2] + .5 for k in keys]
            c[:, t[1]] = [k[3] + .5 for k in keys]
            return len(keys) * h * h, c.mean(axis=0) * h

        items = list(internal.items())
        self.face_left = np.array([k[0] for k, _ in items], dtype=np.int64)
        self.face_right = np.array([k[1] for k, _ in items], dtype=np.int64)
        self.face_axis = np.array([k[2] for k, _ in items], dtype=np.int64)
        self.face_area = np.array([geo(k[2], v)[0] for k, v in items])
        self.face_centers = np.array([geo(k[2], v)[1] for k, v in items])
        bitems = list(boundary.items())
        self.boundary_cells = np.array([k[0] for k, _ in bitems], dtype=np.int64)
        self.boundary_axis = np.array([k[1] for k, _ in bitems], dtype=np.int64)
        self.boundary_side = np.array([k[2] for k, _ in bitems], dtype=np.int64)
        self.boundary_area = np.array([geo(k[1], v)[0] for k, v in bitems])
        self.boundary_centers = np.array([geo(k[1], v)[1] for k, v in bitems])


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    rng = np.random.default_rng(20261021)
    all_ok = True

    # ---- 1. conservation of the divergence operator -------------------------
    for tag, mesh in (("uniform", build_uniform(12, 10, 8, .1, .1, .1)),
                      ("composite", from_leaf(FakeLeaf(6, 5, 4, _block(6, 5, 4))))):
        u = rng.standard_normal(mesh.n_faces)
        d = divergence(mesh, u)
        resid = abs(float((d * mesh.volume).sum()))
        scale = abs(float(np.abs(u * mesh.area).sum()))
        all_ok &= report(f"divergence conservation [{tag}]", resid / scale < 1e-14,
                         f"sum(div*V)/sum(|F|) = {resid/scale:.2e}")

    # ---- 2. Laplacian symmetry and constant nullspace -----------------------
    for tag, mesh in (("uniform", build_uniform(10, 9, 8)),
                      ("composite", from_leaf(FakeLeaf(5, 5, 4, _block(5, 5, 4))))):
        A = laplacian(mesh)
        asym = abs(float(np.abs(A - A.T).max()))
        const = float(np.abs(A @ np.ones(mesh.n_cells)).max())
        all_ok &= report(f"laplacian symmetric [{tag}]", asym == 0.0, f"max|A-A^T| = {asym:.1e}")
        all_ok &= report(f"laplacian nullspace [{tag}]", const < 1e-12, f"max|A*1| = {const:.2e}")

    # ---- 3. composite with no refinement must reproduce uniform ------------
    n = (5, 4, 3)
    uni = build_uniform(*n, 2.0, 2.0, 2.0)
    comp = from_leaf(FakeLeaf(*n, np.zeros(n, dtype=bool)))
    p = rng.standard_normal(uni.n_cells)
    fc_u = 0.5 * (uni.center[uni.left] + uni.center[uni.right])
    fc_c = 0.5 * (comp.center[comp.left] + comp.center[comp.right])
    # same smooth field on both meshes: face ordering no longer matters
    u_uni = np.sin(fc_u[:, 0]) * np.cos(fc_u[:, 1]) + fc_u[:, 2]
    u_cmp = np.sin(fc_c[:, 0]) * np.cos(fc_c[:, 1]) + fc_c[:, 2]
    d_uni = float(np.abs(laplacian(uni) @ p - laplacian(comp) @ p).max())
    g_uni = float(np.abs(divergence(uni, u_uni) - divergence(comp, u_cmp)).max())
    all_ok &= report("no-refinement == uniform (Laplacian)", d_uni < 1e-12, f"max|dA p| = {d_uni:.1e}")
    all_ok &= report("no-refinement == uniform (divergence)", g_uni < 1e-12, f"max|d div| = {g_uni:.1e}")

    # ---- 4. MMS: second order on a uniform grid ---------------------------
    errs = []
    for nx in (16, 32, 64):
        m = build_uniform(nx, nx, nx, 1.0 / nx, 1.0 / nx, 1.0 / nx)
        x, y, z = (m.center[:, i].reshape(nx, nx, nx) for i in range(3))
        p = np.sin(np.pi * x) * np.cos(np.pi * y) * np.sin(np.pi * z)
        # A p = -V * laplacian(p) and laplacian(sin*cos*sin) = -3 pi^2 p
        exact = (3 * np.pi ** 2) * p * m.volume.reshape(nx, nx, nx)
        approx = (laplacian(m) @ p.ravel()).reshape(nx, nx, nx)
        sl = (slice(1, -1),) * 3
        num = float(np.linalg.norm((approx - exact)[sl]))
        den = float(np.linalg.norm(exact[sl]))
        errs.append(num / den)
    ratio1, ratio2 = errs[0] / errs[1], errs[1] / errs[2]
    all_ok &= report("MMS second order", 3.2 < ratio1 < 5.0 and 3.2 < ratio2 < 5.0,
                     f"errors {errs[0]:.2e},{errs[1]:.2e},{errs[2]:.2e} ratios {ratio1:.2f},{ratio2:.2f}")

    # ---- 5. projection drives divergence to roundoff ----------------------
    m = build_uniform(16, 16, 16)
    u = rng.standard_normal(m.n_faces) * 0.3
    u_new, p, info = project(m, u, dt=1e-7, rtol=1e-12)
    scale = float(np.abs(u).max()) / min(m.dist)
    all_ok &= report("projection divergence-free", info["div_linf"] / scale < 1e-10,
                     f"div_linf/grad_scale = {info['div_linf']/scale:.2e} (pcg {info['pcg_iterations']})")

    # ---- 6. upwind transport conserves the scalar -------------------------
    m = build_uniform(16, 16, 16, .1, .1, .1)
    a0 = np.exp(-((m.center - .8) ** 2).sum(axis=1) / 2e-2)
    u = np.full(m.n_faces, 1.0)        # uniform +x, 0.1 m/s -> CFL 0.1
    a, info = advect_upwind(m, a0, u, dt=1e-4)
    drift = abs(info["sum_alpha_after"] - info["sum_alpha_before"]) / info["sum_alpha_before"]
    all_ok &= report("upwind conservation", drift < 1e-14, f"relative drift = {drift:.2e}")
    all_ok &= report("upwind boundedness", info["alpha_min"] > -1e-12 and info["alpha_max"] < 1 + 1e-12,
                     f"range [{info['alpha_min']:.3e}, {info['alpha_max']:.3e}]")

    # ---- 7. Green-Gauss cell gradient is exact for a linear field ---------
    m = build_uniform(9, 8, 7, .3, .4, .5)
    a = np.array([1.7, -2.3, 0.9])
    phi = m.center @ a
    g = cell_gradient(m, phi)
    lo = np.array([.3, .4, .5])
    hi = np.array([9 * .3, 8 * .4, 7 * .5]) - lo
    inner = np.all((m.center > lo) & (m.center < hi), axis=1)
    err = float(np.abs(g[inner] - a[None, :]).max())
    all_ok &= report("cell gradient exact (linear, interior)", err < 1e-12,
                     f"max|grad - a| = {err:.2e}")

    print("\nALL PASS" if all_ok else "\nSOME CHECKS FAILED")
    return 0 if all_ok else 1


def _block(nx, ny, nz):
    mask = np.zeros((nx, ny, nz), dtype=bool)
    mask[nx // 3: 2 * nx // 3, ny // 3: 2 * ny // 3, nz // 3: 2 * nz // 3] = True
    return mask


if __name__ == "__main__":
    raise SystemExit(main())
