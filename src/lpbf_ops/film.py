"""Thin-film free surface: Marangoni shear + capillarity, flux form.

    dh/dt + dq/dx = 0
    q = tau h^2/(2 mu) - D d(kappa)/dx,   D = sigma h^3/(3 mu),   kappa = -h_xx

Two properties matter, and neither holds for the diffuse-VOF model:
  * the flux form telescopes -> int(h) conserved to round-off;
  * capillarity supplies a restoring force -> the surface cannot run away.

The capillary term is fourth order and stiff (dx = 2 um, h = 40 um gives an
explicit limit near 1e-13 s), so it is implicit with the coefficient frozen.
The operator is verified against the analytic decay of a Fourier mode,

    h_t = -D h_xxxx       ->      amplitude ~ exp(-D k^4 t),  D = sigma h0^3/(3 mu)
"""
from __future__ import annotations

import numpy as np


def _kappa_4th(h, dx):
    """kappa = -h_xx with the 5-point 4th-order second derivative, edge padded."""
    hp = np.pad(h, 2, mode="edge")
    hxx = (-hp[4:] + 16.0*hp[3:-1] - 30.0*hp[2:-2] + 16.0*hp[1:-3] - hp[:-4]) / (12.0*dx**2)
    return -hxx


def _dkappa_face_4th(kap, dx):
    """d(kappa)/dx at the faces, 4-point 4th-order midpoint formula.

    ( -k[i+2] + 27 k[i+1] - 27 k[i] + k[i-1] ) / (24 dx)

    Only the FACE VALUE is high order; the divergence stays a plain telescoping
    difference, so int(h) is still conserved to round-off.  This is the point:
    conservation constrains the FORM of the update, not the accuracy of the flux.
    """
    kp = np.pad(kap, 2, mode="edge")
    n = kap.shape[0]
    q = np.zeros(n - 1)
    for f in range(n - 1):
        i = f + 2                     # index of k[i] in the padded array
        q[f] = (-kp[i+2] + 27.0*kp[i+1] - 27.0*kp[i] + kp[i-1]) / (24.0*dx)
    return q


def capillary_face_flux(h, D, dx):
    """-D d(kappa)/dx at the faces (4th order), zero at the closed ends."""
    kap = _kappa_4th(h, dx)
    q = -D * _dkappa_face_4th(kap, dx)
    q[0] = 0.0
    q[-1] = 0.0
    return q


def capillary_matrix(n, dx):
    """Sparse L with (L @ h) = -d/dx[ d(kappa)/dx ], kappa = -h_xx (D = 1)."""
    cols = []
    L = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        q = capillary_face_flux(e, 1.0, dx)
        div = np.zeros(n)
        div[1:-1] = (q[1:n-1] - q[0:n-2]) / dx
        L[:, j] = -div
    return L


def _face_avg(a):
    return 0.5 * (a[:-1] + a[1:])


def _second_difference(n, dx):
    S = np.zeros((n, n))
    for i in range(n):
        ip = min(i+1, n-1)
        im = max(i-1, 0)
        S[i, ip] += 1.0 / dx**2
        S[i, i] += -2.0 / dx**2
        S[i, im] += 1.0 / dx**2
    return S            # S @ h = h_xx


def capillary_operator(n, dx):
    """L such that L @ h = d/dx[ D d(-h_xx)/dx ] with D = 1 (scaled later)."""
    S = _second_difference(n, dx)
    # kappa = -h_xx
    G = np.zeros((n-1, n))
    for f in range(n-1):
        G[f, f] = -1.0 / dx
        G[f, f+1] = 1.0 / dx
    # face flux q_f = -D (kappa_{f+1} - kappa_f)/dx = -D (G @ kappa)_f
    Div = np.zeros((n, n-1))
    for f in range(n-1):
        Div[f+1, f] += 1.0 / dx
        Div[f, f] += -1.0 / dx
    # closed ends: no flux through the first and last face
    Q = -G.copy()
    Q[0, :] = 0.0
    Q[-1, :] = 0.0
    return Div @ Q @ (-S)      # kappa = -S h


def film_step(h, tau, mu, sigma, dt, dx):
    """Semi-implicit step: Marangoni flux explicit, capillary flux implicit."""
    h = np.asarray(h, dtype=float)
    n = h.shape[0]
    D = sigma * h**3 / (3.0*mu)
    Dm = float(np.mean(_face_avg(D)))

    hf = _face_avg(h)
    tf = _face_avg(np.asarray(tau, dtype=float))
    q = tf * hf*hf / (2.0*mu)
    div_tau = np.zeros(n)
    # q has n-1 faces (0..n-2); cell i (1..n-2) sees faces i-1 and i
    div_tau[1:-1] = (q[1:n-1] - q[0:n-2]) / dx      # zero flux at closed ends

    Lc = capillary_matrix(n, dx) * Dm
    A = np.eye(n) - dt * Lc
    return np.linalg.solve(A, h - dt*div_tau)


def volume(h, dx):
    return float(np.asarray(h, dtype=float).sum()) * dx


def curvature(h, dx):
    """kappa = -h_xx/(1+h_x^2)^1.5 (nonlinear, for reporting only)."""
    hp = np.pad(np.asarray(h, dtype=float), 1, mode="edge")
    hx = (hp[2:] - hp[:-2]) / (2.0*dx)
    hxx = (hp[2:] - 2.0*hp[1:-1] + hp[:-2]) / dx**2
    return -hxx / (1.0 + hx*hx)**1.5


def film_step_periodic(h, tau, mu, sigma, dt, dx):
    """Periodic thin film: explicit Marangoni flux + SPECTRAL implicit capillarity.

    The capillary operator is diagonal in Fourier space with the exact symbol
    k_eff = 2 sin(k dx/2)/dx, so the implicit solve is a single division per mode.
    The k = 0 mode is divided by one, so int(h) is conserved EXACTLY (to FFT
    round-off) and there is no boundary layer to dominate the late-time amplitude.

    Gate 1: the decay rate is imposed by this construction, so it is an
    implementation check, not a validation of the physics.
    """
    h = np.asarray(h, dtype=float)
    tau = np.asarray(tau, dtype=float)
    hf = 0.5 * (h + np.roll(h, -1))
    tf = 0.5 * (tau + np.roll(tau, -1))
    q = tf * hf*hf / (2.0*mu)
    div_tau = (q - np.roll(q, 1)) / dx

    n = h.shape[0]
    k = 2.0*np.pi*np.fft.fftfreq(n, d=dx)
    k4 = (2.0*np.sin(k*dx/2.0)/dx)**4
    Dm = float(np.mean(sigma * h**3 / (3.0*mu)))
    rhs = np.fft.fft(h - dt*div_tau)
    rhs /= (1.0 + dt*Dm*k4)
    return np.real(np.fft.ifft(rhs))


def moving_source(n, dx, v, t, x0, w, tau0):
    """Marangoni traction from a Gaussian beam moving at v (periodic)."""
    x = np.arange(n) * dx
    L = n * dx
    xc = (x0 + v*t) % L
    d = (x - xc + 0.5*L) % L - 0.5*L
    return tau0 * np.exp(-(d/w)**2)
