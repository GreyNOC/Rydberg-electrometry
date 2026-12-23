"""Thermally averaged beat response: spec 08 §2.3 contract and regressions.

The defect these lock out: `objective.evaluate` paired a Doppler-averaged NEF
with the bandwidth of the v = 0 velocity class alone.
"""

import dataclasses

import numpy as np
import pytest

from rydsim import response
from rydsim.constants import AU_DIPOLE, KB
from rydsim.eit import doppler_average
from rydsim.experiment import LadderConfig, _chi_params
from rydsim.lindblad import LadderSystem, ibw_3db
from rydsim.objective import SensorDesign, _to_ladder_config, evaluate
from rydsim.provenance import IntegrityError
from rydsim.response import beat_response, response_bandwidth

TAU = 2 * np.pi
MHZ = TAU * 1e6


def _cfg(coupling_mhz: float = 12.0, **kw) -> LadderConfig:
    design = SensorDesign(n=60, state="D5/2", rf_partner="P3/2",
                          coupling_rabi_hz=coupling_mhz * 1e6)
    return dataclasses.replace(_to_ladder_config(design, 1000 * AU_DIPOLE), **kw)


def _lindblad(cfg: LadderConfig, omega_lo: float, v: float) -> LadderSystem:
    k = cfg.k_signed(3)
    return LadderSystem(
        omegas=[cfg.omega_probe, cfg.omega_coupling, omega_lo],
        deltas=[cfg.delta_probe - k[0] * v, cfg.delta_coupling - k[1] * v,
                cfg.delta_rf],
        decays=[0.0, cfg.gamma_e, cfg.gamma_r, cfg.gamma_rp],
        dephasings=[0.0, 0.0, cfg.deph_r, cfg.deph_r], transit=cfg.transit)


def _lindblad_quadrature(cfg: LadderConfig, omega_lo: float,
                         deltas: np.ndarray) -> np.ndarray:
    """Brute-force velocity average of the full 16x16 linear response."""
    sigma = np.sqrt(KB * cfg.temperature / cfg.mass)
    fine = np.arange(-120.0, 120.0 + 0.05, 0.1)
    wing = np.arange(121.0, 6 * sigma, 1.0)
    v = np.concatenate([-wing[::-1], fine, wing])
    weight = (np.gradient(v) * np.exp(-v**2 / (2 * sigma**2))
              / (sigma * np.sqrt(TAU)))

    base = _lindblad(cfg, omega_lo, 0.0).liouvillian()
    per_v = _lindblad(cfg, omega_lo, 1.0).liouvillian() - base
    lv = base[None] + v[:, None, None] * per_v[None]
    scale = np.abs(base).max()
    steady = lv.copy()
    steady[:, 0, :] = 0.0
    steady[:, 0, ::5] = scale
    b = np.zeros((v.size, 16, 1), dtype=complex)
    b[:, 0, 0] = scale
    rho0 = np.linalg.solve(steady, b)

    dh = np.zeros((4, 4))
    dh[2, 3] = dh[3, 2] = -0.5
    l1 = -1j * (np.kron(dh, np.eye(4)) - np.kron(np.eye(4), dh.T))
    rhs = -(l1 @ rho0)
    out = []
    for d in deltas:
        x = np.linalg.solve(lv + 1j * d * np.eye(16), rhs)[:, :, 0]
        # Im rho_10 = (Omega_p/2) Re S
        out.append(np.sum(weight * (x[:, 4] - x[:, 1])) / 2j
                   / (cfg.omega_probe / 2))
    return np.array(out)


@pytest.mark.parametrize("coupling_mhz,lo_mhz,probe_det_mhz", [
    (5.0, 4.3, 0.0), (30.0, 23.0, 0.0), (12.0, 9.0, 3.0)])
def test_closed_form_matches_full_lindblad_velocity_quadrature(
        coupling_mhz, lo_mhz, probe_det_mhz):
    cfg = _cfg(coupling_mhz, omega_probe=TAU * 5e3,
               delta_probe=probe_det_mhz * MHZ)
    deltas = TAU * np.array([1e4, 1e6, 3e6, 1e7, 2.1e7, 6e7])
    got = beat_response(cfg, lo_mhz * MHZ, deltas)
    want = _lindblad_quadrature(cfg, lo_mhz * MHZ, deltas)
    assert np.max(np.abs(got - want)) < 1e-4 * np.max(np.abs(want))


@pytest.mark.parametrize("doppler", [True, False])
def test_low_frequency_response_is_the_static_slope(doppler):
    """Mandatory self-check of spec 08 §2.3: H(0) = dS/dOmega."""
    cfg = _cfg(doppler=doppler)
    lo = 9 * MHZ
    h = 1e-3 * lo

    def static(om: float) -> float:
        p = _chi_params(dataclasses.replace(cfg, omega_rf=om), with_rf=True)
        if not doppler:
            from rydsim.eit import chi_ladder
            return float(chi_ladder(p, np.array([0.0]), 0.0)[0].real)
        return float(doppler_average(p, np.array([0.0]), cfg.mass,
                                     cfg.temperature)[0].real)

    slope = (static(lo + h) - static(lo - h)) / (2 * h)
    got = beat_response(cfg, lo, np.array([TAU * 10.0]))[0]
    assert got.real == pytest.approx(slope, rel=1e-3)
    assert abs(got.imag) < 1e-3 * abs(got.real)


@pytest.mark.parametrize("coupling_mhz", [5.0, 30.0])
def test_motionless_atoms_recover_the_single_class_bandwidth(coupling_mhz):
    cfg = _cfg(coupling_mhz, omega_probe=TAU * 5e3)
    lo = 0.8 * coupling_mhz * MHZ
    single = ibw_3db(_lindblad(cfg, lo, 0.0), 3, delta_max=TAU * 1e9) / TAU
    off = response_bandwidth(dataclasses.replace(cfg, doppler=False), lo)
    cold = response_bandwidth(dataclasses.replace(cfg, temperature=1e-7), lo)
    assert off.f_3db_hz == pytest.approx(single, rel=1e-4)
    assert cold.f_3db_hz == pytest.approx(single, rel=1e-3)


def test_objective_bandwidth_is_thermally_averaged():
    """Regression: at 30 MHz coupling the v = 0 class alone gives ~57 MHz."""
    ev = evaluate(SensorDesign(n=60, state="D5/2", rf_partner="P3/2",
                               coupling_rabi_hz=30e6, cell_length_m=2e-3),
                  lo_points=32)
    assert ev.feasible, ev.reason
    assert 1e6 < ev.ibw_hz < 3e6
    assert ev.ibw_revival > 1.0


def test_no_artificial_feasibility_edge_at_strong_coupling():
    """Regression: a 100 MHz scan cap used to reject everything above
    ~52 MHz coupling, which a finding then reported as a physical limit."""
    ev = evaluate(SensorDesign(n=60, state="D5/2", rf_partner="P3/2",
                               coupling_rabi_hz=100e6, cell_length_m=2e-3),
                  lo_points=32)
    assert ev.feasible, ev.reason


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_unusable_beat_frequency_refused(bad):
    with pytest.raises(ValueError):
        beat_response(_cfg(), 9 * MHZ, np.array([1e6, bad]))


def test_bandwidth_outside_the_scan_is_refused_not_clipped(monkeypatch):
    monkeypatch.setattr(response, "SCAN_MAX_HZ", 1e5)
    with pytest.raises(IntegrityError, match="no 3 dB point"):
        response_bandwidth(_cfg(), 9 * MHZ)


def test_vanishing_residual_doppler_refused():
    cfg = _cfg()
    with pytest.raises(IntegrityError, match="residual Doppler"):
        response_bandwidth(
            dataclasses.replace(cfg, lambda_coupling=cfg.lambda_probe), 9 * MHZ)


def test_undamped_coherence_refused():
    with pytest.raises(IntegrityError, match="positive decay"):
        response_bandwidth(_cfg(gamma_r=0.0, gamma_rp=0.0, deph_r=0.0),
                           9 * MHZ)
