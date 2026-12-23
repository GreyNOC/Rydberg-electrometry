"""Regenerate findings/d3-trade-law-v3-*: python findings/reproduce_d3_v3.py"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rydsim import __version__
from rydsim.experiment import STANDING_CAVEATS
from rydsim.objective import Evaluation, SensorDesign, evaluate
from rydsim.paths import findings_dir
from rydsim.provenance import Finding

COUPLING_MHZ = np.geomspace(3, 300, 17)
CASES = {
    "A": dict(n=60, temperature_k=300.0, cell_length_m=2e-3),
    "B": dict(n=60, temperature_k=300.0, cell_length_m=5e-2),
    "C": dict(n=50, temperature_k=300.0, cell_length_m=2e-3),
    "D": dict(n=60, temperature_k=310.0, cell_length_m=1e-3),
}
LO_POINTS = 64


def _run(job: tuple[str, float]) -> Evaluation:
    case, mhz = job
    ev = evaluate(SensorDesign(state="D5/2", rf_partner="P3/2",
                               coupling_rabi_hz=mhz * 1e6, **CASES[case]),
                  lo_points=LO_POINTS)
    if not ev.feasible:
        raise SystemExit(f"case {case} at {mhz:.4g} MHz refused: {ev.reason}")
    return ev


def main() -> None:
    jobs = [(c, float(m)) for c in CASES for m in COUPLING_MHZ]
    with ProcessPoolExecutor() as pool:
        evs = dict(zip(jobs, pool.map(_run, jobs)))

    result: dict = {}
    for case, spec in CASES.items():
        rows = [evs[case, float(m)] for m in COUPLING_MHZ]
        nef = np.array([e.nef_nv_per_cm_rthz for e in rows])
        ibw = np.array([e.ibw_hz for e in rows]) / 1e6
        i = int(np.argmin(nef))
        label = (f"case {case}: n={spec['n']}, {spec['temperature_k']:g} K, "
                 f"{spec['cell_length_m'] * 1e3:g} mm")
        result[label] = (
            f"NEF minimum {nef[i]:.3g} nV/cm/rtHz at Omega_c/2pi = "
            f"{COUPLING_MHZ[i]:.3g} MHz; first 3 dB point {ibw.min():.2g}-"
            f"{ibw.max():.2g} MHz over the whole 3-300 MHz sweep")
        result[f"{label} (Omega_c/2pi MHz | NEF nV/cm/rtHz | first 3 dB MHz | "
               "max |H|/|H(0)| beyond it)"] = [
            f"{m:.4g} | {e.nef_nv_per_cm_rthz:.4g} | {e.ibw_hz / 1e6:.3g} | "
            f"{e.ibw_revival:.3g}" for m, e in zip(COUPLING_MHZ, rows)]
    result["headline"] = (
        "Coupling power does not buy bandwidth in the thermally averaged "
        "model. The v2 law IBW ~ Omega_c^1.00 belonged to the v = 0 velocity "
        "class alone.")
    result["no trade exponent is reported"] = (
        "The first 3 dB point is discontinuous in Omega_c: a dip in |H| "
        "deepens through the 3 dB line (5.6 -> 2.0 MHz between the 7.1 and "
        "9.5 MHz settings) and the response then recovers, exceeding its DC "
        "value at strong coupling. A power law NEF ~ IBW^alpha does not "
        "describe this; the full NEF(delta) curve is needed.")
    result["what survives from v2"] = (
        "NEF is U-shaped in Omega_c. The optimum moves with cell length and "
        "absorption, so no single location is claimed.")

    f = Finding(
        title="D3 v3: with thermal averaging, coupling power does not buy "
              "bandwidth on Rb-87 nD5/2 (supersedes the retracted v2)",
        result=result,
        config={"script": "findings/reproduce_d3_v3.py", "cases": CASES,
                "coupling_mhz": [round(float(m), 6) for m in COUPLING_MHZ],
                "transition": "nD5/2 -> (n+1)P3/2", "lo_points": LO_POINTS,
                "oracle": "rydsim.objective.evaluate, other fields default"},
        uncertainty_budget={
            "Doppler average": "closed form; agrees with velocity quadrature "
                               "of the full Lindblad response to < 1e-4 "
                               "(tests/test_response.py)",
            "LO optimization": f"{LO_POINTS}-point log grid; the grid itself "
                               "was not refined to convergence",
            "dephasing": "100 kHz is an assumed laboratory input and moves "
                         "the bandwidth strongly; it is not varied here"},
        constants_used=["rydsim.atom, rydsim.radial, rydsim.lifetimes (audited)",
                        "CODATA via scipy.constants"],
        caveats=list(STANDING_CAVEATS) + [
            "Simulation only; no measured curve has been compared.",
            "Weak-probe response, linearized in absorption. Transit "
            "broadening is zero and laser frequency noise cancels only "
            "because the probe is assumed locked exactly on resonance.",
            "NEF is the near-DC value; NEF at the band edge is higher."],
        validation_state="see rydsim validate (tests/test_response.py, "
                         "tests/test_search.py)",
    ).finalize(__version__)

    stem = findings_dir() / f"d3-trade-law-v3-{f.config_hash}"
    md = f.to_markdown().replace(
        f"rydsim run --config <saved config for {f.config_hash}>",
        "python findings/reproduce_d3_v3.py")
    stem.with_suffix(".json").write_text(f.to_json() + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(stem)


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
