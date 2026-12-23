> **CORRECTED 2026-12-23: the bandwidth line only.** 9.795 MHz is the
> zero-velocity value; averaged over the 300 K vapor it is 3.82 MHz. The
> 50 kHz interferer offset is still inside the 0.02 x IBW validity limit
> (76 kHz), and every blocking, NEF and spur figure is unchanged on re-run.

# Finding: T3 co-site: hidden signal beside a strong interferer [rb87-default-1000ea0]

*GreyNOC RydSim 0.2.0 · 2026-11-25T01:40:49+00:00 · config `75df1de4cd4322db` · python 3.13.18 / Linux 6.18.44-fc-v880*

## Result

- **LO operating point**: 0.316215 V/m
- **NEF, no interferer**: 1.116 nV/cm/rtHz
- **instantaneous bandwidth (resolvent, Doppler-free)**: 9.795e+06 Hz
- **interferer / signal offsets**: 50000 Hz / 13000 Hz
- **weak-interferer desensitization law**: desense ~= 11.2 dB x (E_I/E_LO)^2.001
- **1 dB blocking level**: 0.0977 V/m (0.309 x E_LO)
- **3 dB blocking level**: 0.1694 V/m (0.536 x E_LO)
- **largest hidden-below-interferer margin in scan**: 121.1 dB at E_I = 0.2144 V/m (1 s, SNR 1)
- **scan (E_I | desense | NEF | E_min | hidden below E_I)**: ['0.0003162 V/m | 0.0000 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 69.0 dB', '0.0004198 V/m | 0.0000 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 71.5 dB', '0.0005574 V/m | 0.0000 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 74.0 dB', '0.0007401 V/m | 0.0001 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 76.4 dB', '0.0009826 V/m | 0.0001 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 78.9 dB', '0.001305 V/m | 0.0002 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 81.4 dB', '0.001732 V/m | 0.0003 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 83.8 dB', '0.0023 V/m | 0.0006 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 86.3 dB', '0.003053 V/m | 0.0010 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 88.7 dB', '0.004053 V/m | 0.0018 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 91.2 dB', '0.005382 V/m | 0.0032 dB | 1.116 nV/cm/rtHz | 1.116e-07 V/m | 93.7 dB', '0.007145 V/m | 0.0057 dB | 1.117 nV/cm/rtHz | 1.117e-07 V/m | 96.1 dB', '0.009486 V/m | 0.0101 dB | 1.117 nV/cm/rtHz | 1.117e-07 V/m | 98.6 dB', '0.01259 V/m | 0.0177 dB | 1.118 nV/cm/rtHz | 1.118e-07 V/m | 101.0 dB', '0.01672 V/m | 0.0313 dB | 1.12 nV/cm/rtHz | 1.12e-07 V/m | 103.5 dB', '0.0222 V/m | 0.0548 dB | 1.123 nV/cm/rtHz | 1.123e-07 V/m | 105.9 dB', '0.02948 V/m | 0.0945 dB | 1.128 nV/cm/rtHz | 1.128e-07 V/m | 108.3 dB', '0.03914 V/m | 0.1623 dB | 1.136 nV/cm/rtHz | 1.136e-07 V/m | 110.7 dB', '0.05196 V/m | 0.2802 dB | 1.152 nV/cm/rtHz | 1.152e-07 V/m | 113.1 dB', '0.06899 V/m | 0.4874 dB | 1.179 nV/cm/rtHz | 1.179e-07 V/m | 115.3 dB', '0.09159 V/m | 0.8529 dB | 1.228 nV/cm/rtHz | 1.228e-07 V/m | 117.5 dB', '0.1216 V/m | 1.4989 dB | 1.321 nV/cm/rtHz | 1.321e-07 V/m | 119.3 dB', '0.1615 V/m | 2.6472 dB | 1.503 nV/cm/rtHz | 1.503e-07 V/m | 120.6 dB', '0.2144 V/m | 4.7185 dB | 1.898 nV/cm/rtHz | 1.898e-07 V/m | 121.1 dB', '0.2846 V/m | 8.7024 dB | 2.98 nV/cm/rtHz | 2.98e-07 V/m | 119.6 dB']
- **interferer spurs at E_I = 0.0977 V/m (dB above no-interferer floor)**: {'1 x 50000 Hz': 118.36, '2 x 50000 Hz': 97.73, '3 x 50000 Hz': 56.98, '4 x 50000 Hz': 55.26, '5 x 50000 Hz': 33.17}

## Uncertainty budget

- **LO grid convergence**: NEF moved 0.03% on the last doubling (192 points)
- **transfer-curve interpolation**: gain changes 4.3e-04 (relative) when the transfer curve is resampled at half density
- **theta quadrature**: converged to 1e-9 relative by node doubling at every scan point
- **quasi-static model**: offsets held below 0.1 x IBW; single-pole roll-off there is <= 0.04 dB

## Cross-method checks

- {'quantity': 'hidden-signal gain at E_I = 0.009486 V/m', 'methods': {'phase-average': 5.810858241067645e-05, 'two-tone DFT': 5.810858241131571e-05}, 'spread_rel': 1.1001114239884194e-11, 'tolerance_rel': 0.0001}

## Validation state

- see rydsim validate (tests/test_cosite.py, tests/test_lo_convergence.py cover this command)

## Constants on the critical path

- (none recorded)

## Caveats (standing model limitations)

- Model potential / quantum-defect accuracy bounds apply to all atomic data.
- Neglected: Rydberg-Rydberg interactions at high density, free-ion fields, cell-wall microphysics beyond the phenomenological screening model.
- Laser technical noise modeled as stationary PSDs; real lasers drift.
- Steady-state OBE: dynamics faster than the atomic response bandwidth are outside the model's validity.
- Interferer and hidden signal are assumed to drive the same Rydberg RF transition as the LO (co-channel). Out-of-band interferers beyond the atomic response bandwidth are refused, not modeled: they need a time-domain / Floquet OBE solver.
- IBW from the single-velocity-class OBE resolvent; Doppler averaging of the response bandwidth is not applied.
- Noise budget is shot + RIN + detector at the interferer-shifted mean probe power; laser frequency noise is omitted here (included in objective.evaluate, not in this command).
- Signal offsets on an interferer harmonic are refused; the spur table gives the masking level there instead.

## Reproduce

```bash
rydsim run --config <saved config for 75df1de4cd4322db>
```

*Reproducible or it didn't happen.*
