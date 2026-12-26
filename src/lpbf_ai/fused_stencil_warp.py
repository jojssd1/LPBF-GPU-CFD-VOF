# -*- coding: utf-8 -*-
"""Fused Batched FP32 Warp Stencil & Variational Galerkin Kernels for PyTorch CUDA Graphs.

Replaces ~15-60 unfused PyTorch slice/pad/add/mul kernel launches per stencil application
with ONE single zero-copy Warp CUDA kernel launched directly on PyTorch's active CUDA stream
(100% compatible with `torch.cuda.CUDAGraph` capture & replay!).

Used strictly in `torch.no_grad()` inference paths so autograd training stays untouched.
"""
from __future__ import annotations

import torch

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None


if wp is not None:
    @wp.kernel
    def _apply7_batched_f32_kernel(
        p: wp.array(dtype=wp.float32),
        cx: wp.array(dtype=wp.float32),
        cy: wp.array(dtype=wp.float32),
        cz: wp.array(dtype=wp.float32),
        diag: wp.array(dtype=wp.float32),
        act: wp.array(dtype=wp.float32),
        out: wp.array(dtype=wp.float32),
        B: int, Nx: int, Ny: int, Nz: int,
    ):
        tid = wp.tid()
        n_vol = Nx * Ny * Nz
        if tid >= B * n_vol:
            return
        if act[tid] <= wp.float32(0.5):
            out[tid] = wp.float32(0.0)
            return
        b = tid / n_vol
        q = tid - b * n_vol
        sx = Ny * Nz
        i = q / sx
        rem = q - i * sx
        j = rem / Nz
        k = rem - j * Nz
        val = diag[tid] * p[tid]
        if i > 0:
            val -= cx[b * (Nx - 1) * sx + (i - 1) * sx + j * Nz + k] * p[tid - sx]
        if i < Nx - 1:
            val -= cx[b * (Nx - 1) * sx + i * sx + j * Nz + k] * p[tid + sx]
        if j > 0:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + (j - 1) * Nz + k] * p[tid - Nz]
        if j < Ny - 1:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + j * Nz + k] * p[tid + Nz]
        if k > 0:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + (k - 1)] * p[tid - 1]
        if k < Nz - 1:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + k] * p[tid + 1]
        out[tid] = val

    @wp.kernel
    def _residual_batched_f32_kernel(
        r_rhs: wp.array(dtype=wp.float32),
        p: wp.array(dtype=wp.float32),
        cx: wp.array(dtype=wp.float32),
        cy: wp.array(dtype=wp.float32),
        cz: wp.array(dtype=wp.float32),
        diag: wp.array(dtype=wp.float32),
        act: wp.array(dtype=wp.float32),
        out: wp.array(dtype=wp.float32),
        B: int, Nx: int, Ny: int, Nz: int,
    ):
        tid = wp.tid()
        n_vol = Nx * Ny * Nz
        if tid >= B * n_vol:
            return
        if act[tid] <= wp.float32(0.5):
            out[tid] = wp.float32(0.0)
            return
        b = tid / n_vol
        q = tid - b * n_vol
        sx = Ny * Nz
        i = q / sx
        rem = q - i * sx
        j = rem / Nz
        k = rem - j * Nz
        val = diag[tid] * p[tid]
        if i > 0:
            val -= cx[b * (Nx - 1) * sx + (i - 1) * sx + j * Nz + k] * p[tid - sx]
        if i < Nx - 1:
            val -= cx[b * (Nx - 1) * sx + i * sx + j * Nz + k] * p[tid + sx]
        if j > 0:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + (j - 1) * Nz + k] * p[tid - Nz]
        if j < Ny - 1:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + j * Nz + k] * p[tid + Nz]
        if k > 0:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + (k - 1)] * p[tid - 1]
        if k < Nz - 1:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + k] * p[tid + 1]
        out[tid] = r_rhs[tid] - val

    @wp.kernel
    def _jacobi_step_batched_f32_kernel(
        p_in: wp.array(dtype=wp.float32),
        r_rhs: wp.array(dtype=wp.float32),
        cx: wp.array(dtype=wp.float32),
        cy: wp.array(dtype=wp.float32),
        cz: wp.array(dtype=wp.float32),
        diag: wp.array(dtype=wp.float32),
        act: wp.array(dtype=wp.float32),
        p_out: wp.array(dtype=wp.float32),
        omega: wp.float32,
        B: int, Nx: int, Ny: int, Nz: int,
    ):
        """Fused 1-kernel damped Jacobi step: p_out = (p_in + omega * (r_rhs - A p_in) / diag) * act."""
        tid = wp.tid()
        n_vol = Nx * Ny * Nz
        if tid >= B * n_vol:
            return
        if act[tid] <= wp.float32(0.5):
            p_out[tid] = wp.float32(0.0)
            return
        b = tid / n_vol
        q = tid - b * n_vol
        sx = Ny * Nz
        i = q / sx
        rem = q - i * sx
        j = rem / Nz
        k = rem - j * Nz
        d_c = wp.max(diag[tid], wp.float32(1.0e-12))
        val = d_c * p_in[tid]
        if i > 0:
            val -= cx[b * (Nx - 1) * sx + (i - 1) * sx + j * Nz + k] * p_in[tid - sx]
        if i < Nx - 1:
            val -= cx[b * (Nx - 1) * sx + i * sx + j * Nz + k] * p_in[tid + sx]
        if j > 0:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + (j - 1) * Nz + k] * p_in[tid - Nz]
        if j < Ny - 1:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + j * Nz + k] * p_in[tid + Nz]
        if k > 0:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + (k - 1)] * p_in[tid - 1]
        if k < Nz - 1:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + k] * p_in[tid + 1]
        p_out[tid] = p_in[tid] + omega * (r_rhs[tid] - val) / d_c

    @wp.kernel
    def _jacobi_step_wbuf_f32_kernel(
        p_in: wp.array(dtype=wp.float32),
        r_rhs: wp.array(dtype=wp.float32),
        cx: wp.array(dtype=wp.float32),
        cy: wp.array(dtype=wp.float32),
        cz: wp.array(dtype=wp.float32),
        diag: wp.array(dtype=wp.float32),
        act: wp.array(dtype=wp.float32),
        p_out: wp.array(dtype=wp.float32),
        omega_buf: wp.array(dtype=wp.float32),
        B: int, Nx: int, Ny: int, Nz: int,
    ):
        """CUDA-Graph-safe damped Jacobi step reading scalar omega from a 1-element GPU buffer."""
        tid = wp.tid()
        n_vol = Nx * Ny * Nz
        if tid >= B * n_vol:
            return
        if act[tid] <= wp.float32(0.5):
            p_out[tid] = wp.float32(0.0)
            return
        b = tid / n_vol
        q = tid - b * n_vol
        sx = Ny * Nz
        i = q / sx
        rem = q - i * sx
        j = rem / Nz
        k = rem - j * Nz
        d_c = wp.max(diag[tid], wp.float32(1.0e-12))
        val = d_c * p_in[tid]
        if i > 0:
            val -= cx[b * (Nx - 1) * sx + (i - 1) * sx + j * Nz + k] * p_in[tid - sx]
        if i < Nx - 1:
            val -= cx[b * (Nx - 1) * sx + i * sx + j * Nz + k] * p_in[tid + sx]
        if j > 0:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + (j - 1) * Nz + k] * p_in[tid - Nz]
        if j < Ny - 1:
            val -= cy[b * Nx * (Ny - 1) * Nz + i * (Ny - 1) * Nz + j * Nz + k] * p_in[tid + Nz]
        if k > 0:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + (k - 1)] * p_in[tid - 1]
        if k < Nz - 1:
            val -= cz[b * Nx * Ny * (Nz - 1) + i * Ny * (Nz - 1) + j * (Nz - 1) + k] * p_in[tid + 1]
        p_out[tid] = p_in[tid] + omega_buf[0] * (r_rhs[tid] - val) / d_c


def can_use_fused_warp_stencil(t: torch.Tensor) -> bool:
    return (
        wp is not None
        and t.is_cuda
        and t.dtype == torch.float32
        and (not torch.is_grad_enabled())
    )


def apply7_fused_warp(
    p: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    diag: torch.Tensor,
    act: torch.Tensor,
) -> torch.Tensor:
    B, _, Nx, Ny, Nz = p.shape
    p_c = p.contiguous()
    out = torch.empty_like(p_c)
    ws = wp.stream_from_torch(torch.cuda.current_stream(p.device))
    wp.launch(
        _apply7_batched_f32_kernel,
        dim=B * Nx * Ny * Nz,
        inputs=[
            wp.from_torch(p_c.view(-1)),
            wp.from_torch(cx.contiguous().view(-1)),
            wp.from_torch(cy.contiguous().view(-1)),
            wp.from_torch(cz.contiguous().view(-1)),
            wp.from_torch(diag.contiguous().view(-1)),
            wp.from_torch(act.contiguous().view(-1)),
            wp.from_torch(out.view(-1)),
            int(B), int(Nx), int(Ny), int(Nz),
        ],
        stream=ws,
    )
    return out


def residual_fused_warp(
    r_rhs: torch.Tensor,
    p: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    diag: torch.Tensor,
    act: torch.Tensor,
) -> torch.Tensor:
    B, _, Nx, Ny, Nz = p.shape
    p_c = p.contiguous()
    out = torch.empty_like(p_c)
    ws = wp.stream_from_torch(torch.cuda.current_stream(p.device))
    wp.launch(
        _residual_batched_f32_kernel,
        dim=B * Nx * Ny * Nz,
        inputs=[
            wp.from_torch(r_rhs.contiguous().view(-1)),
            wp.from_torch(p_c.view(-1)),
            wp.from_torch(cx.contiguous().view(-1)),
            wp.from_torch(cy.contiguous().view(-1)),
            wp.from_torch(cz.contiguous().view(-1)),
            wp.from_torch(diag.contiguous().view(-1)),
            wp.from_torch(act.contiguous().view(-1)),
            wp.from_torch(out.view(-1)),
            int(B), int(Nx), int(Ny), int(Nz),
        ],
        stream=ws,
    )
    return out


def jacobi_step_fused_warp(
    p: torch.Tensor,
    r_rhs: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    diag: torch.Tensor,
    act: torch.Tensor,
    omega: float | torch.Tensor,
) -> torch.Tensor:
    B, _, Nx, Ny, Nz = p.shape
    p_c = p.contiguous()
    out = torch.empty_like(p_c)
    ws = wp.stream_from_torch(torch.cuda.current_stream(p.device))
    if isinstance(omega, torch.Tensor):
        w_buf = omega.reshape(1).contiguous()
        wp.launch(
            _jacobi_step_wbuf_f32_kernel,
            dim=B * Nx * Ny * Nz,
            inputs=[
                wp.from_torch(p_c.view(-1)),
                wp.from_torch(r_rhs.contiguous().view(-1)),
                wp.from_torch(cx.contiguous().view(-1)),
                wp.from_torch(cy.contiguous().view(-1)),
                wp.from_torch(cz.contiguous().view(-1)),
                wp.from_torch(diag.contiguous().view(-1)),
                wp.from_torch(act.contiguous().view(-1)),
                wp.from_torch(out.view(-1)),
                wp.from_torch(w_buf),
                int(B), int(Nx), int(Ny), int(Nz),
            ],
            stream=ws,
        )
    else:
        wp.launch(
            _jacobi_step_batched_f32_kernel,
            dim=B * Nx * Ny * Nz,
            inputs=[
                wp.from_torch(p_c.view(-1)),
                wp.from_torch(r_rhs.contiguous().view(-1)),
                wp.from_torch(cx.contiguous().view(-1)),
                wp.from_torch(cy.contiguous().view(-1)),
                wp.from_torch(cz.contiguous().view(-1)),
                wp.from_torch(diag.contiguous().view(-1)),
                wp.from_torch(act.contiguous().view(-1)),
                wp.from_torch(out.view(-1)),
                wp.float32(float(omega)),
                int(B), int(Nx), int(Ny), int(Nz),
            ],
            stream=ws,
        )
    return out
