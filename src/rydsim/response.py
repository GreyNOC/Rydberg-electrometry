"""Thermally averaged superhet beat response H(delta) and its 3 dB bandwidth.

spec 08 §2.3 requires the COMPLEX response to be averaged over the velocity
distribution before taking a modulus. `lindblad.linear_response` solves one
velocity class; using its v = 0 bandwidth next to a Doppler-averaged NEF mixes
two different ensembles and overstated hot-vapor bandwidth by up to ~50x.

Method
------
In the weak-probe limit (the limit `eit.chi_ladder`, and hence the NEF, already
uses) the ground coherences x = (rho_10, rho_20, rho_30) obey

    dx/dt = -(A + i v K) x + s,     K = diag(cumulative Doppler wavevectors)

so with Omega_RF -> Omega_L + dOmega cos(delta t) the first-order response is

    y(delta, v) = -(A - i delta + i v K)^{-1} (dA/dOmega) (A + i v K)^{-1} s.

Each resolvent is a sum of three simple poles in v, and the Maxwell-Boltzmann
average of a pole is a Faddeeva function, so the average is closed-form: there
is no velocity grid to alias. tests/test_response.py checks it against
brute-force velocity quadrature of the full 16x16 Lindblad response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import wofz

from .constants import KB
from .provenance import IntegrityError

if TYPE_CHECKING:
    from .experiment import LadderConfig

#: Upper edge of the bandwidth scan [Hz]. A numerical search limit, not a
#: physical one; it must stay well above any bandwidth being reported.
SCAN_MAX_HZ = 1e9

# Beyond this eigenvector condition number the pole expansion loses more than
# half of double precision (poles about to merge).
_MAX_CONDITION = 1e8


def _pole_average(p: np.ndarray, sigma: float) -> np.ndarray:
    """<1/(v - p)> over a zero-mean normal distribution, p off the real axis."""
    upper = p.imag > 0
    z = np.where(upper, p, p.conj()) / (np.sqrt(2.0) * sigma)
    val = 1j * np.sqrt(np.pi / 2.0) / sigma * wofz(z)
    return np.where(upper, val, val.conj())


def _ladder_matrices(cfg: "LadderConfig", omega_rf: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    from .experiment import _chi_params

    p = _chi_params(cfg, with_rf=True)
    detuning = np.cumsum(p.deltas)
    a = np.diag(p.coherence_decays - 1j * detuning).astype(complex)
    a[0, 1] = a[1, 0] = -0.5j * cfg.omega_coupling
    a[1, 2] = a[2, 1] = -0.5j * omega_rf
    return a, np.cumsum(p.k_signed)


#: dA/dOmega_RF
_D_RF = np.array([[0, 0, 0], [0, 0, -0.5j], [0, -0.5j, 0]])


def beat_response(cfg: "LadderConfig", omega_lo: float,
                  deltas: np.ndarray) -> np.ndarray:
    """Complex d(Re S)/dOmega_RF at beat frequencies `deltas` [rad/s].

    S is the normalized probe response of `eit.chi_ladder` (Re S = absorption);
    probe power follows Re S, so this is the superhet gain up to a constant.
    Averaged over cfg.temperature when cfg.doppler, else the v = 0 class.
    Beats must be non-zero: the two resolvents share their poles at zero.
    """
    d = np.atleast_1d(np.asarray(deltas, float))
    if np.any(d == 0) or not np.all(np.isfinite(d)):
        raise ValueError("beat frequencies must be finite and non-zero")
    a, k = _ladder_matrices(cfg, omega_lo)
    eye = np.eye(3)
    signed = np.concatenate([d, -d])
    a_beat = a[None] - 1j * signed[:, None, None] * eye

    if not cfg.doppler:
        x0 = np.linalg.solve(a, eye[:, 0])
        rhs = np.broadcast_to(-(_D_RF @ x0)[:, None], (signed.size, 3, 1))
        y = np.linalg.solve(a_beat, rhs)[:, 0, 0]
    else:
        if np.any(np.abs(k) < 1e-9 * np.max(np.abs(k))):
            raise IntegrityError("a ladder level has no residual Doppler shift; "
                                 "the pole expansion in velocity is undefined")
        sigma = float(np.sqrt(KB * cfg.temperature / cfg.mass))
        # A + i v K = i K (v - B), B = i K^-1 A
        inv_ik = 1.0 / (1j * k)
        w0, r0 = np.linalg.eig((1j / k)[:, None] * a)
        w1, r1 = np.linalg.eig((1j / k)[None, :, None] * a_beat)
        worst = max(float(np.linalg.cond(r0)), float(np.max(np.linalg.cond(r1))))
        if worst > _MAX_CONDITION:
            raise IntegrityError(
                f"velocity poles nearly degenerate (condition {worst:.2g}); "
                "the closed-form Doppler average is not trustworthy here")
        # amplitudes of 1/(v - w) on each side of the RF vertex
        right = r0 * np.linalg.solve(r0, eye[:, 0] * inv_ik)[None, :]
        left = r1[:, 0, :, None] * np.linalg.inv(r1) * inv_ik[None, None, :]
        amp = -np.einsum("mja,ab,bl->mjl", left, _D_RF, right)
        z1 = _pole_average(w1, sigma)[:, :, None]
        z0 = _pole_average(w0, sigma)[None, None, :]
        # partial fractions: <1/((v-p)(v-q))> = (<1/(v-p)> - <1/(v-q)>)/(p-q)
        y = np.sum(amp * (z1 - z0) / (w1[:, :, None] - w0[None, None, :]),
                   axis=(1, 2))
    return 0.5 * (y[:d.size] + y[d.size:].conj())


@dataclass(frozen=True)
class ResponseBandwidth:
    """First 3 dB crossing of |H|, plus what happens beyond it."""

    f_3db_hz: float
    #: Largest |H|/|H(0)| above f_3db_hz. Past ~0.71 the response climbs back
    #: over the 3 dB line, so f_3db_hz alone does not describe the receiver.
    revival: float


def response_bandwidth(cfg: "LadderConfig", omega_lo: float,
                       n_scan: int = 400) -> ResponseBandwidth:
    """3 dB bandwidth of the (thermally averaged) beat response at the LO."""
    tau = 2 * np.pi
    g_min = float(np.min(_ladder_matrices(cfg, omega_lo)[0].diagonal().real))
    if g_min <= 0:
        raise IntegrityError("every excited coherence needs a positive decay")
    # |H| is even in delta, so this departs from the DC gain only at O(1e-6)
    d0 = 1e-3 * g_min
    grid = np.geomspace(d0, tau * SCAN_MAX_HZ, n_scan)
    mag = np.abs(beat_response(cfg, omega_lo, grid))
    target = mag[0] / np.sqrt(2.0)
    below = np.flatnonzero(mag < target)
    if not mag[0] > 0 or below.size == 0:
        raise IntegrityError(
            f"no 3 dB point below {SCAN_MAX_HZ:.3g} Hz; the bandwidth is "
            "outside the scan, not equal to its edge")
    i = int(below[0])
    lo, hi = grid[i - 1], grid[i]
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        if abs(beat_response(cfg, omega_lo, np.array([mid]))[0]) > target:
            lo = mid
        else:
            hi = mid
    return ResponseBandwidth(float(np.sqrt(lo * hi) / tau),
                             float(np.max(mag[i:]) / mag[0]))
