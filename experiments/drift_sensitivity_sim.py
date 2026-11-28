"""E1 - Sensitivity of the project's PSI + KS drift rule to the size of a shift.

Rebuilt from Appendix C of the report. It calls the project's own
calculate_psi, calculate_ks and interpret_drift from src/drift/detector.py
unchanged, on synthetic log-normal "flow bytes" (ln x ~ N(6, 1)).

Run from the project root:
    python experiments/drift_sensitivity_sim.py

Writes experiments/results/sim.json and prints Table 4.3 style rows.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift.detector import calculate_ks, calculate_psi, interpret_drift  # noqa: E402

SEED = 42
TRIALS = 500
SHIFTS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]   # shift of the log-mean, in log-std units
WINDOWS = [50, 100, 200, 500]               # current-window sizes at zero shift


def main():
    rng = np.random.default_rng(SEED)

    rows = []
    for d in SHIFTS:
        psis, ks_hits = [], 0
        verdicts = {"NO_DRIFT": 0, "MODERATE_DRIFT": 0, "SIGNIFICANT_DRIFT": 0}

        for _ in range(TRIALS):
            ref = rng.lognormal(6.0, 1.0, 1000)
            cur = rng.lognormal(6.0 + d, 1.0, 100)

            psi = calculate_psi(ref, cur)
            _, p_value = calculate_ks(ref, cur)

            psis.append(psi)
            ks_hits += p_value < 0.05
            verdicts[interpret_drift(psi, p_value)] += 1

        rows.append(dict(
            shift=d,
            psi_mean=float(np.mean(psis)),
            psi_sd=float(np.std(psis)),
            ks_rate=ks_hits / TRIALS,
            **{k: v / TRIALS for k, v in verdicts.items()},
        ))

    windows = []
    for n in WINDOWS:
        psis, alarms = [], 0

        for _ in range(TRIALS):
            ref = rng.lognormal(6, 1, 1000)
            cur = rng.lognormal(6, 1, n)

            psi = calculate_psi(ref, cur)
            _, p_value = calculate_ks(ref, cur)

            psis.append(psi)
            alarms += interpret_drift(psi, p_value) != "NO_DRIFT"

        windows.append(dict(
            n=n,
            psi_mean=float(np.mean(psis)),
            false_alarm=alarms / TRIALS,
        ))

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "sim.json", "w", encoding="utf-8") as file:
        json.dump(dict(shift=rows, window=windows), file, indent=2)

    print("E1  shift sensitivity (Nr=1000, Nc=100, B=10, "
          f"{TRIALS} trials, seed {SEED})")
    print(f"{'delta':>6} {'mean PSI':>9} {'sd':>6} {'KS p<.05':>9} "
          f"{'no drift':>9} {'moderate':>9} {'signif.':>8}")
    for r in rows:
        print(f"{r['shift']:>6.2f} {r['psi_mean']:>9.3f} {r['psi_sd']:>6.3f} "
              f"{r['ks_rate']:>9.1%} {r['NO_DRIFT']:>9.1%} "
              f"{r['MODERATE_DRIFT']:>9.1%} {r['SIGNIFICANT_DRIFT']:>8.1%}")

    print("\nWindow size at zero shift")
    for w in windows:
        print(f"  Nc={w['n']:>4}  mean PSI {w['psi_mean']:.3f}  "
              f"false alarm {w['false_alarm']:.1%}")

    print(f"\nSaved: {out_dir / 'sim.json'}")


if __name__ == "__main__":
    main()