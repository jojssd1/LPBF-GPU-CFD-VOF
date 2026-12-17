"""GPU pressure solver: variable-coefficient operator + geometric multigrid.

Only the linear solve moves to the device; divergence and gradient stay on the
host because they are O(n) gathers that cost a millisecond.  Kernels are written
one per RawModule (concatenating several kernels in one module failed to compile
on this driver).
"""
from __future__ import annotations

import numpy as np

_APPLY = r"""
extern "C" __global__
void apply7(const double* p, const double* cx, const double* cy, const double* cz,
            const double* diag, double* out, int nx, int ny, int nz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nx * ny * nz;
    if (idx >= n) return;
    int i = idx / (ny * nz);
    int rem = idx - i * ny * nz;
    int j = rem / nz;
    int k = rem - j * nz;
    int x0 = (i * ny + j) * nz + k;
    int x1 = ((i + 1) * ny + j) * nz + k;
    int y0 = (i * (ny + 1) + j) * nz + k;
    int y1 = (i * (ny + 1) + j + 1) * nz + k;
    int z0 = (i * ny + j) * (nz + 1) + k;
    int z1 = z0 + 1;
    double v = diag[idx] * p[idx];
    if (i > 0)     v -= cx[x0] * p[idx - ny * nz];
    if (i < nx - 1) v -= cx[x1] * p[idx + ny * nz];
    if (j > 0)     v -= cy[y0] * p[idx - nz];
    if (j < ny - 1) v -= cy[y1] * p[idx + nz];
    if (k > 0)     v -= cz[z0] * p[idx - 1];
    if (k < nz - 1) v -= cz[z1] * p[idx + 1];
    out[idx] = v;
}
"""

_JACOBI = r"""
extern "C" __global__
void smooth7(double* x, const double* b, const double* cx, const double* cy, const double* cz,
             const double* diag, double omega, int nx, int ny, int nz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nx * ny * nz;
    if (idx >= n) return;
    int i = idx / (ny * nz);
    int rem = idx - i * ny * nz;
    int j = rem / nz;
    int k = rem - j * nz;
    int x0 = (i * ny + j) * nz + k;
    int x1 = ((i + 1) * ny + j) * nz + k;
    int y0 = (i * (ny + 1) + j) * nz + k;
    int y1 = (i * (ny + 1) + j + 1) * nz + k;
    int z0 = (i * ny + j) * (nz + 1) + k;
    int z1 = z0 + 1;
    double v = diag[idx] * x[idx];
    if (i > 0)     v -= cx[x0] * x[idx - ny * nz];
    if (i < nx - 1) v -= cx[x1] * x[idx + ny * nz];
    if (j > 0)     v -= cy[y0] * x[idx - nz];
    if (j < ny - 1) v -= cy[y1] * x[idx + nz];
    if (k > 0)     v -= cz[z0] * x[idx - 1];
    if (k < nz - 1) v -= cz[z1] * x[idx + 1];
    x[idx] += omega * (b[idx] - v) / diag[idx];
}
"""

_RESTRICT = r"""
extern "C" __global__
void restrict8(const double* fine, double* coarse, int fx, int fy, int fz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cx = fx / 2, cy = fy / 2, cz = fz / 2;
    int n = cx * cy * cz;
    if (idx >= n) return;
    int i = idx / (cy * cz);
    int rem = idx - i * cy * cz;
    int j = rem / cz;
    int k = rem - j * cz;
    double s = 0.0;
    for (int di = 0; di < 2; ++di)
        for (int dj = 0; dj < 2; ++dj)
            for (int dk = 0; dk < 2; ++dk) {
                int fi = 2 * i + di, fj = 2 * j + dj, fk = 2 * k + dk;
                s += fine[(fi * fy + fj) * fz + fk];
            }
    coarse[idx] = s * 0.125;
}
"""

_PROLONG = r"""
extern "C" __global__
void prolong8(const double* coarse, double* fine, int fx, int fy, int fz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cx = fx / 2, cy = fy / 2, cz = fz / 2;
    int n = cx * cy * cz;
    if (idx >= n) return;
    int i = idx / (cy * cz);
    int rem = idx - i * cy * cz;
    int j = rem / cz;
    int k = rem - j * cz;
    double v = coarse[idx];
    for (int di = 0; di < 2; ++di)
        for (int dj = 0; dj < 2; ++dj)
            for (int dk = 0; dk < 2; ++dk) {
                int fi = 2 * i + di, fj = 2 * j + dj, fk = 2 * k + dk;
                int p = (fi * fy + fj) * fz + fk;
                fine[p] += v;
            }
}
"""

_KERNELS = {}


def _modules(cp):
    if _KERNELS:
        return _KERNELS
    _KERNELS["apply"] = cp.RawModule(code=_APPLY).get_function("apply7")
    _KERNELS["jacobi"] = cp.RawModule(code=_JACOBI).get_function("smooth7")
    _KERNELS["restrict"] = cp.RawModule(code=_RESTRICT).get_function("restrict8")
    _KERNELS["prolong"] = cp.RawModule(code=_PROLONG).get_function("prolong8")
    return _KERNELS


def _launch(kernel, n, *args, block=256):
    kernel(((n + block - 1) // block,), (block,), args)


class GpuMG:
    """V-cycle preconditioner with all levels resident on the device."""

    def __init__(self, cond, dims, sweeps=(2, 2), omega=0.7, min_size=6, diag0=None):
        import cupy as cp
        self.cp = cp
        self.kernels = _modules(cp)
        self.levels = []
        current = tuple(cp.asarray(c, dtype=cp.float64) for c in cond)
        shape = tuple(int(d) for d in dims)
        while True:
            if not self.levels and diag0 is not None:
                diag = cp.asarray(diag0, dtype=cp.float64).reshape(shape)
            else:
                diag = self._diagonal(current, shape)
            self.levels.append({"cond": current, "dims": shape, "diag": diag})
            if min(shape) <= min_size or any(d % 2 for d in shape):
                break
            current = self._coarsen(current, shape)
            shape = tuple(d // 2 for d in shape)
        coarse = self.levels[-1]
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        matrix = self._assemble(coarse, sp)
        # the pressure operator is singular (constants are a null space); a tiny
        # shift keeps the coarse factorisation usable without changing the answer
        matrix = matrix + sp.identity(matrix.shape[0], format="csc") * (
            1e-10 * float(np.abs(matrix.diagonal()).mean()))
        self._coarse_factor = spla.factorized(matrix)
        self.pre, self.post = sweeps
        self.omega = float(omega)
        self.cycles = 0

    # -- helpers ---------------------------------------------------------
    def _diagonal(self, cond, shape):
        cx, cy, cz = cond
        return (cx[:-1] + cx[1:]) + (cy[:, :-1] + cy[:, 1:]) + (cz[:, :, :-1] + cz[:, :, 1:])

    def _coarsen(self, cond, shape):
        cx, cy, cz = cond
        nx2, ny2, nz2 = shape[0] // 2, shape[1] // 2, shape[2] // 2
        cx2 = cx[0::2].reshape(nx2 + 1, ny2, 2, nz2, 2).mean(axis=(2, 4))
        cy2 = cy[:, 0::2].reshape(nx2, 2, ny2 + 1, nz2, 2).mean(axis=(1, 4))
        cz2 = cz[:, :, 0::2].reshape(nx2, 2, ny2, 2, nz2 + 1).mean(axis=(1, 3))
        return (cx2, cy2, cz2)

    def _assemble(self, level, sp):
        cond, dims = level["cond"], level["dims"]
        nx, ny, nz = dims
        n = nx * ny * nz
        ids = np.arange(n).reshape(dims)
        diag = self.cp.asnumpy(self._diagonal(cond, dims)).ravel()
        rows, cols, data = [np.arange(n)], [np.arange(n)], [diag]
        for axis in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            a = ids[tuple(lo)].ravel()
            b = ids[tuple(hi)].ravel()
            w = self.cp.asnumpy(cond[axis][tuple(
                [slice(1, -1) if k == axis else slice(None) for k in range(3)])]).ravel()
            rows += [a, b]
            cols += [b, a]
            data += [-w, -w]
        return sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n, n)).tocsc()

    def _apply(self, level, p):
        out = self.cp.zeros_like(p)
        nx, ny, nz = level["dims"]
        cx, cy, cz = level["cond"]
        _launch(self.kernels["apply"], nx * ny * nz, p, cx, cy, cz, level["diag"], out, nx, ny, nz)
        return out

    def _smooth(self, level, x, b, sweeps):
        nx, ny, nz = level["dims"]
        cx, cy, cz = level["cond"]
        for _ in range(sweeps):
            _launch(self.kernels["jacobi"], nx * ny * nz, x, b, cx, cy, cz, level["diag"],
                    self.omega, nx, ny, nz)
        return x

    # -- cycle -----------------------------------------------------------
    def _vcycle(self, index, b):
        level = self.levels[index]
        if index == len(self.levels) - 1:
            host = self._coarse_factor(self.cp.asnumpy(b).ravel()).reshape(level["dims"])
            return self.cp.asarray(host)
        x = self.cp.zeros_like(b)
        x = self._smooth(level, x, b, self.pre)
        r = b - self._apply(level, x)
        nx, ny, nz = level["dims"]
        coarse = self.cp.zeros((nx // 2, ny // 2, nz // 2), dtype=self.cp.float64)
        _launch(self.kernels["restrict"], coarse.size, r, coarse, nx, ny, nz)
        e = self._vcycle(index + 1, coarse)
        _launch(self.kernels["prolong"], coarse.size, e, x, nx, ny, nz)
        x = self._smooth(level, x, b, self.post)
        return x

    def __call__(self, r):
        self.cycles += 1
        b = self.cp.asarray(r, dtype=self.cp.float64).reshape(self.levels[0]["dims"])
        return self._vcycle(0, b).ravel()


class GpuPressureSolver:
    """Cached GPU pressure solve: the hierarchy is rebuilt only when needed.

    A stale hierarchy is still a valid preconditioner (CG enforces the true
    residual), so rebuilding every step is wasted work.
    """

    def __init__(self, mesh, geom, rebuild_tol: float = 0.10, rebuild_every: int = 25):
        self.mesh, self.geom = mesh, geom
        self.dims = (geom["nx"], geom["ny"], geom["nz"])
        self.rebuild_tol = float(rebuild_tol)
        self.rebuild_every = int(rebuild_every)
        self._mg = None
        self._weight = None
        self._steps = 0
        self.rebuilds = 0

    def _should_rebuild(self, weight):
        if self._mg is None:
            return True
        if self._steps >= self.rebuild_every:
            return True
        old = self._weight
        scale = float(np.abs(old).max()) + 1e-300
        return float(np.abs(weight - old).max()) > self.rebuild_tol * scale

    def solve(self, rhs, weight, rtol: float = 1e-11, maxiter: int = 2000, x0=None):
        from .mg import face_conductance
        weight = np.asarray(weight, dtype=float)
        self._steps += 1
        if self._should_rebuild(weight):
            self._mg = GpuMG(face_conductance(self.mesh, weight, self.geom), self.dims)
            self._weight = weight.copy()
            self._steps = 0
            self.rebuilds += 1
        cond = face_conductance(self.mesh, weight, self.geom)
        p, iterations, residual = pcg_gpu(cond, self.dims, rhs, rtol=rtol,
                                          maxiter=maxiter, precond=self._mg, x0=x0,
                                          project_mean=True)
        if not residual <= rtol:
            # the cached hierarchy no longer matches the operator: rebuild once
            self._mg = GpuMG(cond, self.dims)
            self._weight = weight.copy()
            self._steps = 0
            self.rebuilds += 1
            p2, it2, res2 = pcg_gpu(cond, self.dims, rhs, rtol=rtol,
                                    maxiter=2 * maxiter, precond=self._mg, x0=p,
                                    project_mean=True)
            if res2 < residual:
                p, iterations, residual = p2, iterations + it2, res2
        return p, iterations, residual


def pcg_gpu(cond, dims, b, rtol=1e-12, maxiter=4000, precond=None, x0=None, diag0=None,
            project_mean=False):
    """CG on the device.

    project_mean must stay False for non-singular systems (the viscous operator
    carries a mass term); forcing the residual to zero mean there biases the
    solution.  The pressure operator IS singular, so its path sets it True.
    """
    """CG on the device with the MG V-cycle as preconditioner."""
    import cupy as cp

    b = cp.asarray(b, dtype=cp.float64)
    shape = tuple(int(d) for d in dims)
    level = {"cond": tuple(cp.asarray(c, dtype=cp.float64) for c in cond), "dims": shape}
    kernels = _modules(cp)
    level["diag"] = ((level["cond"][0][:-1] + level["cond"][0][1:])
                     + (level["cond"][1][:, :-1] + level["cond"][1][:, 1:])
                     + (level["cond"][2][:, :, :-1] + level["cond"][2][:, :, 1:])) \
        if diag0 is None else cp.asarray(diag0, dtype=cp.float64).reshape(shape)

    def apply(p):
        out = cp.zeros_like(p)
        nx, ny, nz = shape
        _launch(kernels["apply"], nx * ny * nz, p, *level["cond"], level["diag"], out, nx, ny, nz)
        return out

    x = (cp.zeros_like(b) if x0 is None
         else cp.asarray(x0, dtype=cp.float64).ravel())
    r = b - apply(x)
    if project_mean:
        r -= r.mean()
    z = precond(r) if precond is not None else r / level["diag"].ravel()
    if project_mean:
        z -= z.mean()
    p = z.copy()
    rz = float((r * z).sum())
    b0 = float(cp.linalg.norm(b))
    if b0 == 0.0:
        return cp.asnumpy(x), 0, 0.0
    residual = 1.0
    for it in range(maxiter):
        q = apply(p)
        pq = float((p * q).sum())
        if pq <= 0.0:
            break
        alpha = rz / pq
        x += alpha * p
        r -= alpha * q
        if project_mean:
            r -= r.mean()
        residual = float(cp.linalg.norm(r)) / b0
        if residual <= rtol:
            return cp.asnumpy(x), it + 1, residual
        z = precond(r) if precond is not None else r / level["diag"].ravel()
        if project_mean:
            z -= z.mean()
        rz2 = float((r * z).sum())
        if rz2 <= 0.0:
            break
        p = z + (rz2 / rz) * p
        rz = rz2
    residual = float(cp.linalg.norm(r)) / b0
    return cp.asnumpy(x), maxiter, residual
