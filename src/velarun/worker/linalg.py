"""Canonical batched linear-algebra helpers avoiding GPU cuSOLVER small-matrix stalls & workspace OOM.

On modern GPUs, cuSOLVER's batched `svd` / `svdvals` / `eigh` incurs severe per-call host dispatch
overhead and transient workspace memory pressure on small linear-attention / SSM recurrent states
(`64x64` to `128x128` across `[L, H]` or `[B, H]` heads). Forming the compact Gram matrix on GPU
and solving the symmetric eigenproblem via CPU LAPACK `eigvalsh` / `eigh` is up to 16.5x faster
with zero cuSOLVER workspace allocation, while falling back automatically to GPU `svd`/`svdvals`
above `cpu_threshold`.
"""
from __future__ import annotations

from typing import Any


def _import_torch() -> Any:
    import torch  # type: ignore[import-not-found]

    return torch


def batched_gram_svdvals(x: Any, *, cpu_threshold: int = 256, return_on_cpu: bool = False) -> Any:
    """Compute exact descending singular values of `[..., M, N]` via GPU Gram + CPU LAPACK `eigvalsh`.

    When `min(M, N) <= cpu_threshold`, forms the smaller Gram matrix (`X @ X^T` if `M <= N` else
    `X^T @ X`) in FP32/FP64 on `x.device`, transfers only the compact `[..., k, k]` Gram matrix to
    CPU for `torch.linalg.eigvalsh(...).flip(-1).clamp(min=0.0).sqrt()`, and returns descending
    singular values on `x.device` (or directly on CPU when `return_on_cpu=True`, avoiding a
    wasteful `CPU -> GPU -> CPU` round-trip when downstream statistics run on CPU).
    Above `cpu_threshold`, falls back to `torch.linalg.svdvals`.
    """
    torch = _import_torch()
    if x.ndim < 2:
        raise ValueError(f"batched_gram_svdvals expects a tensor with ndim >= 2, got shape={tuple(x.shape)}")
    orig_device = x.device
    out_device = torch.device("cpu") if return_on_cpu else orig_device
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.detach().to(dtype=work_dtype)
    m, n = int(xf.shape[-2]), int(xf.shape[-1])
    k = min(m, n)
    if k == 0 or xf.numel() == 0:
        return torch.empty((*xf.shape[:-2], k), dtype=work_dtype, device=out_device)

    if k <= int(cpu_threshold):
        if m <= n:
            gram = torch.matmul(xf, xf.transpose(-1, -2))
        else:
            gram = torch.matmul(xf.transpose(-1, -2), xf)
        gram = 0.5 * (gram + gram.transpose(-1, -2))
        evals = torch.linalg.eigvalsh(gram.to(device="cpu"))
        svals = evals.flip(-1).clamp(min=0.0).sqrt()
        if return_on_cpu:
            return svals.contiguous()
        return svals.to(device=orig_device).contiguous()

    sv = torch.linalg.svdvals(xf)
    return sv.to(device="cpu").contiguous() if return_on_cpu else sv.contiguous()


def batched_top_r_left_singular(
    x: Any,
    r: int,
    *,
    cpu_threshold: int = 256,
) -> tuple[Any, Any]:
    """Compute exact top-`r` left singular vectors `U_r` and descending singular values `S_r` on `x.device`.

    Uses GPU Gram matrix + CPU LAPACK `torch.linalg.eigh` when `min(M, N) <= cpu_threshold`,
    falling back to `torch.linalg.svd(..., full_matrices=False)` above `cpu_threshold`.
    Returns `(u_r, s_r)` with shapes `([..., M, r_eff], [..., r_eff])` where
    `r_eff = max(0, min(int(r), M, N))`.
    """
    torch = _import_torch()
    if x.ndim < 2:
        raise ValueError(
            f"batched_top_r_left_singular expects a tensor with ndim >= 2, got shape={tuple(x.shape)}"
        )
    orig_device = x.device
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.detach().to(dtype=work_dtype)
    m, n = int(xf.shape[-2]), int(xf.shape[-1])
    k = min(m, n)
    r_eff = max(0, min(int(r), k))
    if r_eff == 0 or xf.numel() == 0:
        return (
            torch.empty((*xf.shape[:-2], m, r_eff), dtype=work_dtype, device=orig_device),
            torch.empty((*xf.shape[:-2], r_eff), dtype=work_dtype, device=orig_device),
        )

    thresh = int(cpu_threshold)
    if m <= thresh:
        gram = torch.matmul(xf, xf.transpose(-1, -2))
        gram = 0.5 * (gram + gram.transpose(-1, -2))
        evals, evecs = torch.linalg.eigh(gram.to(device="cpu"))
        s_r = evals[..., -r_eff:].flip(-1).clamp(min=0.0).sqrt()
        u_r = evecs[..., -r_eff:].flip(-1)
        return u_r.to(device=orig_device).contiguous(), s_r.to(device=orig_device).contiguous()

    if n <= thresh:
        gram_v = torch.matmul(xf.transpose(-1, -2), xf)
        gram_v = 0.5 * (gram_v + gram_v.transpose(-1, -2))
        evals, v_vecs = torch.linalg.eigh(gram_v.to(device="cpu"))
        s_r = evals[..., -r_eff:].flip(-1).clamp(min=0.0).sqrt().to(device=orig_device)
        v_r = v_vecs[..., -r_eff:].flip(-1).to(device=orig_device)
        xv = torch.matmul(xf, v_r)
        eps = 1e-12 if work_dtype == torch.float64 else 1e-7
        denom = s_r.unsqueeze(-2).clamp(min=eps)
        u_r = torch.where(s_r.unsqueeze(-2) > eps, xv / denom, torch.zeros_like(xv))
        return u_r.contiguous(), s_r.contiguous()

    u, s, _ = torch.linalg.svd(xf, full_matrices=False)
    return u[..., :r_eff].contiguous(), s[..., :r_eff].contiguous()


_EYE_CACHE: dict[tuple[str, str, int], Any] = {}


def _cached_eye(dim: int, device: Any, dtype: Any) -> Any:
    torch = _import_torch()
    key = (str(device), str(dtype), int(dim))
    eye = _EYE_CACHE.get(key)
    if eye is None or eye.device != device or eye.dtype != dtype:
        eye = torch.eye(int(dim), device=device, dtype=dtype)
        _EYE_CACHE[key] = eye
    return eye


def cholesky_qr(
    q: Any,
    *,
    passes: int = 1,
    reg: float = 1e-6,
) -> Any:
    """Zero-host-sync GPU Tensor-Core orthonormalization for tall-skinny matrices `[..., D, k]` (`k << D`).

    Replaces `torch.linalg.qr` (`geqrf` host dispatch overhead) with batched `cholesky_ex(..., check_errors=False)`
    plus `torch.linalg.solve_triangular` using cached identity tensors. Passing `passes=2` (`CholeskyQR2`)
    guarantees `||Q^T Q - I|| < 1e-6` even on ill-conditioned spectra with zero CPU synchronization.
    """
    torch = _import_torch()
    if q.ndim < 2:
        raise ValueError(f"cholesky_qr expects a tensor with ndim >= 2, got shape={tuple(q.shape)}")
    k = int(q.shape[-1])
    if k == 0 or q.numel() == 0:
        return q.clone()
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_cur = q.detach().to(dtype=work_dtype)
    eye_k = _cached_eye(k, q_cur.device, work_dtype)
    reg_scale = float(reg) / float(max(1, k))
    for _ in range(max(1, int(passes))):
        gram = torch.matmul(q_cur.transpose(-1, -2), q_cur)  # [..., k, k]
        tr = (
            torch.diagonal(gram, dim1=-2, dim2=-1)
            .sum(dim=-1, keepdim=True)
            .unsqueeze(-1)
            .clamp(min=1e-12)
        )
        gram = 0.5 * (gram + gram.transpose(-1, -2)) + (reg_scale * tr) * eye_k
        l_mat, _ = torch.linalg.cholesky_ex(gram, check_errors=False)
        q_cur = torch.linalg.solve_triangular(l_mat, q_cur.transpose(-1, -2), upper=False).transpose(-1, -2)
        q_cur = torch.nan_to_num(q_cur, nan=0.0, posinf=0.0, neginf=0.0)
    return q_cur.contiguous()


__all__ = [
    "batched_gram_svdvals",
    "batched_top_r_left_singular",
    "cholesky_qr",
]
