# Finding: D3 v3: with thermal averaging, coupling power does not buy bandwidth on Rb-87 nD5/2 (supersedes the retracted v2)

*GreyNOC RydSim 0.2.0 · 2026-12-23T03:49:36+00:00 · config `c8b264fe72bb4b7b` · python 3.13.18 / Linux 6.18.44-fc-v5705*

## Result

- **case A: n=60, 300 K, 2 mm**: NEF minimum 5.43 nV/cm/rtHz at Omega_c/2pi = 94.9 MHz; first 3 dB point 1.7-5.6 MHz over the whole 3-300 MHz sweep
- **case A: n=60, 300 K, 2 mm (Omega_c/2pi MHz | NEF nV/cm/rtHz | first 3 dB MHz | max |H|/|H(0)| beyond it)**: ['3 | 14.67 | 2.32 | 0.703', '4.001 | 11.91 | 3.06 | 0.698', '5.335 | 10.28 | 4.08 | 0.697', '7.114 | 9.217 | 5.61 | 0.687', '9.487 | 8.49 | 1.99 | 0.964', '12.65 | 7.928 | 1.81 | 1.07', '16.87 | 7.445 | 1.75 | 1.19', '22.5 | 6.997 | 1.72 | 1.31', '30 | 6.568 | 1.7 | 1.44', '40.01 | 6.158 | 1.7 | 1.57', '53.35 | 5.793 | 1.7 | 1.68', '71.14 | 5.527 | 1.7 | 1.72', '94.87 | 5.427 | 1.71 | 1.7', '126.5 | 5.564 | 1.71 | 1.78', '168.7 | 6.01 | 1.72 | 1.88', '225 | 6.846 | 1.72 | 2.05', '300 | 6.947 | 4.11 | 2.84']
- **case B: n=60, 300 K, 50 mm**: NEF minimum 0.38 nV/cm/rtHz at Omega_c/2pi = 22.5 MHz; first 3 dB point 1.7-5.6 MHz over the whole 3-300 MHz sweep
- **case B: n=60, 300 K, 50 mm (Omega_c/2pi MHz | NEF nV/cm/rtHz | first 3 dB MHz | max |H|/|H(0)| beyond it)**: ['3 | 0.6827 | 2.21 | 0.697', '4.001 | 0.5523 | 3.06 | 0.698', '5.335 | 0.4755 | 4.08 | 0.697', '7.114 | 0.4313 | 5.61 | 0.687', '9.487 | 0.4055 | 1.99 | 0.964', '12.65 | 0.3905 | 1.81 | 1.07', '16.87 | 0.3825 | 1.75 | 1.19', '22.5 | 0.3802 | 1.72 | 1.31', '30 | 0.3838 | 1.7 | 1.44', '40.01 | 0.395 | 1.7 | 1.57', '53.35 | 0.417 | 1.7 | 1.68', '71.14 | 0.4457 | 2.24 | 1.79', '94.87 | 0.4885 | 2.44 | 1.98', '126.5 | 0.5517 | 2.7 | 2.26', '168.7 | 0.6438 | 3.05 | 2.66', '225 | 0.7766 | 3.51 | 3.06', '300 | 0.9647 | 4.11 | 2.84']
- **case C: n=50, 300 K, 2 mm**: NEF minimum 7.9 nV/cm/rtHz at Omega_c/2pi = 94.9 MHz; first 3 dB point 1.7-5.6 MHz over the whole 3-300 MHz sweep
- **case C: n=50, 300 K, 2 mm (Omega_c/2pi MHz | NEF nV/cm/rtHz | first 3 dB MHz | max |H|/|H(0)| beyond it)**: ['3 | 21.26 | 2.32 | 0.702', '4.001 | 17.26 | 3.07 | 0.697', '5.335 | 14.91 | 4.08 | 0.695', '7.114 | 13.37 | 5.61 | 0.685', '9.487 | 12.31 | 1.98 | 0.965', '12.65 | 11.5 | 1.81 | 1.07', '16.87 | 10.8 | 1.74 | 1.19', '22.5 | 10.15 | 1.71 | 1.32', '30 | 9.527 | 1.7 | 1.45', '40.01 | 8.935 | 1.7 | 1.58', '53.35 | 8.412 | 1.7 | 1.69', '71.14 | 8.034 | 1.7 | 1.74', '94.87 | 7.904 | 1.71 | 1.69', '126.5 | 8.125 | 1.71 | 1.77', '168.7 | 8.802 | 1.72 | 1.88', '225 | 9.84 | 3.47 | 3.07', '300 | 9.94 | 4.07 | 2.89']
- **case D: n=60, 310 K, 1 mm**: NEF minimum 4.06 nV/cm/rtHz at Omega_c/2pi = 94.9 MHz; first 3 dB point 1.7-5.6 MHz over the whole 3-300 MHz sweep
- **case D: n=60, 310 K, 1 mm (Omega_c/2pi MHz | NEF nV/cm/rtHz | first 3 dB MHz | max |H|/|H(0)| beyond it)**: ['3 | 10.88 | 2.32 | 0.703', '4.001 | 8.833 | 3.06 | 0.698', '5.335 | 7.619 | 4.08 | 0.697', '7.114 | 6.835 | 5.61 | 0.686', '9.487 | 6.297 | 1.99 | 0.964', '12.65 | 5.883 | 1.81 | 1.07', '16.87 | 5.527 | 1.75 | 1.19', '22.5 | 5.199 | 1.72 | 1.31', '30 | 4.885 | 1.7 | 1.44', '40.01 | 4.586 | 1.7 | 1.57', '53.35 | 4.321 | 1.7 | 1.68', '71.14 | 4.129 | 1.7 | 1.72', '94.87 | 4.061 | 1.71 | 1.7', '126.5 | 4.169 | 1.71 | 1.78', '168.7 | 4.504 | 1.72 | 1.88', '225 | 5.123 | 1.72 | 2.05', '300 | 5.256 | 4.11 | 2.84']
- **headline**: Coupling power does not buy bandwidth in the thermally averaged model. The v2 law IBW ~ Omega_c^1.00 belonged to the v = 0 velocity class alone.
- **no trade exponent is reported**: The first 3 dB point is discontinuous in Omega_c: a dip in |H| deepens through the 3 dB line (5.6 -> 2.0 MHz between the 7.1 and 9.5 MHz settings) and the response then recovers, exceeding its DC value at strong coupling. A power law NEF ~ IBW^alpha does not describe this; the full NEF(delta) curve is needed.
- **what survives from v2**: NEF is U-shaped in Omega_c. The optimum moves with cell length and absorption, so no single location is claimed.

## Uncertainty budget

- **Doppler average**: closed form; agrees with velocity quadrature of the full Lindblad response to < 1e-4 (tests/test_response.py)
- **LO optimization**: 64-point log grid; the grid itself was not refined to convergence
- **dephasing**: 100 kHz is an assumed laboratory input and moves the bandwidth strongly; it is not varied here

## Validation state

- see rydsim validate (tests/test_response.py, tests/test_search.py)

## Constants on the critical path

- rydsim.atom, rydsim.radial, rydsim.lifetimes (audited)
- CODATA via scipy.constants

## Caveats (standing model limitations)

- Model potential / quantum-defect accuracy bounds apply to all atomic data.
- Neglected: Rydberg-Rydberg interactions at high density, free-ion fields, cell-wall microphysics beyond the phenomenological screening model.
- Laser technical noise modeled as stationary PSDs; real lasers drift.
- Steady-state OBE: dynamics faster than the atomic response bandwidth are outside the model's validity.
- Simulation only; no measured curve has been compared.
- Weak-probe response, linearized in absorption. Transit broadening is zero and laser frequency noise cancels only because the probe is assumed locked exactly on resonance.
- NEF is the near-DC value; NEF at the band edge is higher.

## Reproduce

```bash
python findings/reproduce_d3_v3.py
```

*Reproducible or it didn't happen.*
