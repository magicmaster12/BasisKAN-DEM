"""Differentiable one-dimensional bases used by the unified KAN layers.

Every function returns exactly ``count`` basis values.  This makes comparisons
between bases meaningful: a KAN edge always owns the same number K of learned
coefficients, irrespective of the selected family.
"""

from __future__ import annotations

import math
from typing import Any

import torch


BASIS_NAMES = (
    "chebyshev", "gaussian_rbf", "bspline",
    "jacobi11", "jacobi22", "jacobi33",
    "legendre", "hermite", "laguerre", "bessel", "taylor",
    "fourier", "wavelet",
)


def _stack(values: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(values, dim=-1)


def chebyshev(z: torch.Tensor, count: int) -> torch.Tensor:
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(z)
    for _ in range(2, count):
        values.append(2.0 * z * values[-1] - values[-2])
    return _stack(values[:count])


def legendre(z: torch.Tensor, count: int) -> torch.Tensor:
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(z)
    for n in range(1, count - 1):
        values.append(((2 * n + 1) * z * values[-1] - n * values[-2]) / (n + 1))
    return _stack(values[:count])


def jacobi(z: torch.Tensor, count: int, alpha: float, beta: float) -> torch.Tensor:
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(0.5 * ((alpha - beta) + (alpha + beta + 2.0) * z))
    for n in range(1, count - 1):
        n_float = float(n)
        two = 2.0 * n_float + alpha + beta
        lhs = 2.0 * (n_float + 1.0) * (n_float + alpha + beta + 1.0) * two
        a = (two + 1.0) * (
            two * (two + 2.0) * z + alpha * alpha - beta * beta
        )
        b = 2.0 * (n_float + alpha) * (n_float + beta) * (two + 2.0)
        values.append((a * values[-1] - b * values[-2]) / lhs)
    return _stack(values[:count])


def hermite(z: torch.Tensor, count: int) -> torch.Tensor:
    """Probabilists' Hermite polynomials, stable on the normalized interval."""
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(z)
    for n in range(1, count - 1):
        values.append(z * values[-1] - n * values[-2])
    return _stack(values[:count])


def laguerre(z: torch.Tensor, count: int, alpha: float = 0.0) -> torch.Tensor:
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(1.0 + alpha - z)
    for n in range(1, count - 1):
        values.append(
            ((2.0 * n + 1.0 + alpha - z) * values[-1]
             - (n + alpha) * values[-2]) / (n + 1.0)
        )
    return _stack(values[:count])


def bessel(z: torch.Tensor, count: int) -> torch.Tensor:
    """Bessel polynomials y_n with y_n=(2n-1) z y_(n-1)+y_(n-2)."""
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(z + 1.0)
    for n in range(2, count):
        values.append((2.0 * n - 1.0) * z * values[-1] + values[-2])
    return _stack(values[:count])


def taylor(z: torch.Tensor, count: int) -> torch.Tensor:
    values = [torch.ones_like(z)]
    for _ in range(1, count):
        values.append(z * values[-1])
    return _stack(values)


def gaussian_rbf(z: torch.Tensor, count: int, width_factor: float) -> torch.Tensor:
    centres = torch.linspace(-1.0, 1.0, count, dtype=z.dtype, device=z.device)
    spacing = 2.0 / max(count - 1, 1)
    sigma = max(float(width_factor) * spacing, 1.0e-8)
    return torch.exp(-0.5 * ((z.unsqueeze(-1) - centres) / sigma) ** 2)


def _open_uniform_knots(
    count: int, degree: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    degree = min(int(degree), count - 1)
    internal_count = count - degree - 1
    internal = (
        torch.linspace(-1.0, 1.0, internal_count + 2, device=device, dtype=dtype)[1:-1]
        if internal_count > 0 else torch.empty(0, device=device, dtype=dtype)
    )
    return torch.cat((
        -torch.ones(degree + 1, device=device, dtype=dtype),
        internal,
        torch.ones(degree + 1, device=device, dtype=dtype),
    ))


def bspline(z: torch.Tensor, count: int, degree: int) -> torch.Tensor:
    degree = min(int(degree), count - 1)
    knots = _open_uniform_knots(count, degree, z.device, z.dtype)
    value = z.unsqueeze(-1)
    basis = ((value >= knots[:-1]) & (value < knots[1:])).to(z.dtype)
    at_right = torch.isclose(value, torch.ones((), dtype=z.dtype, device=z.device))
    last = torch.zeros_like(basis)
    last[..., -1] = 1.0
    basis = torch.where(at_right, last, basis)
    for order in range(1, degree + 1):
        n_new = basis.shape[-1] - 1
        dl = knots[order:order + n_new] - knots[:n_new]
        dr = knots[order + 1:order + 1 + n_new] - knots[1:1 + n_new]
        safe_dl = torch.where(dl.abs() > 0, dl, torch.ones_like(dl))
        safe_dr = torch.where(dr.abs() > 0, dr, torch.ones_like(dr))
        left = torch.where(
            dl.abs() > 0, (value - knots[:n_new]) / safe_dl, torch.zeros_like(value)
        )
        right = torch.where(
            dr.abs() > 0,
            (knots[order + 1:order + 1 + n_new] - value) / safe_dr,
            torch.zeros_like(value),
        )
        basis = left * basis[..., :n_new] + right * basis[..., 1:n_new + 1]
    if basis.shape[-1] != count:
        raise RuntimeError("B-spline basis-size mismatch")
    return basis


def fourier(z: torch.Tensor, count: int) -> torch.Tensor:
    values = [torch.ones_like(z)]
    for index in range(1, count):
        frequency = (index + 1) // 2
        argument = frequency * math.pi * z
        values.append(torch.sin(argument) if index % 2 else torch.cos(argument))
    return _stack(values)


def wavelet(
    z: torch.Tensor, count: int, width_factor: float, wavelet_type: str
) -> torch.Tensor:
    centres = torch.linspace(-1.0, 1.0, count, dtype=z.dtype, device=z.device)
    spacing = 2.0 / max(count - 1, 1)
    scale = max(float(width_factor) * spacing, 1.0e-8)
    q = (z.unsqueeze(-1) - centres) / scale
    envelope = torch.exp(-0.5 * q.square())
    if wavelet_type == "dog":
        return -q * envelope
    if wavelet_type == "mexican_hat":
        return (1.0 - q.square()) * envelope
    if wavelet_type == "morlet":
        return torch.cos(5.0 * q) * envelope
    raise ValueError(f"Unknown wavelet type: {wavelet_type}")


def basis_values(
    z: torch.Tensor, name: str, count: int, **options: Any
) -> torch.Tensor:
    if count < 2:
        raise ValueError("basis count K must be at least 2")
    if name == "chebyshev":
        return chebyshev(z, count)
    if name == "gaussian_rbf":
        return gaussian_rbf(z, count, options.get("rbf_width", 1.5))
    if name == "bspline":
        return bspline(z, count, options.get("bspline_degree", 3))
    if name.startswith("jacobi"):
        suffix = name.removeprefix("jacobi")
        alpha = float(suffix[0]) if len(suffix) == 2 else float(options.get("alpha", 2.0))
        beta = float(suffix[1]) if len(suffix) == 2 else float(options.get("beta", 2.0))
        return jacobi(z, count, alpha, beta)
    if name == "legendre":
        return legendre(z, count)
    if name == "hermite":
        return hermite(z, count)
    if name == "laguerre":
        return laguerre(z, count, float(options.get("laguerre_alpha", 0.0)))
    if name == "bessel":
        return bessel(z, count)
    if name == "taylor":
        return taylor(z, count)
    if name == "fourier":
        return fourier(z, count)
    if name == "wavelet":
        return wavelet(
            z, count, options.get("wavelet_width", 1.5),
            options.get("wavelet_type", "dog"),
        )
    raise ValueError(f"Unknown basis: {name}. Choices: {BASIS_NAMES}")


def rms_scale(name: str, count: int, **options: Any) -> torch.Tensor:
    """Fixed RMS scaling prevents high-order families dominating optimization."""
    grid = torch.linspace(-0.999999, 0.999999, 4097, dtype=torch.float64)[:, None]
    values = basis_values(grid, name, count, **options)
    return torch.sqrt(torch.mean(values.square(), dim=(0, 1))).clamp_min(1.0e-8)

