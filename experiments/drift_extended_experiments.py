"""E2-E6 - Window size, bins, reference size, attack-probability signal, cost.

Rebuilt from Sections 3.11.2 and 4.3-4.6 of the report. Like E1 it calls the
project's own calculate_psi, calculate_ks and interpret_drift unchanged.

Run from the project root:
    python experiments/drift_extended_experiments.py

Writes experiments/results/extended.json and prints tables in the layout of
Tables 4.4, 4.5 and 4.6 plus the E5 and E6 results.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift.detector import calculate_ks, calculate_psi, interpret_drift  # noqa: E402

SEED = 42
TRIALS = 500
MU, SIGMA = 6.0, 1.0


def one_trial(rng, nr, nc, bins, delta):
    ref = rng.lognormal(MU, SIGMA, nr)
    cur = rng.lognormal(MU + delta, SIGMA, nc)

    psi = calculate_psi(ref, cur, bins=bins)
    _, p_value = calculate_ks(ref, cur)

    return psi, interpret_drift(psi, p_value)


def cell(rng, nr, nc, bins, delta):
    """Run TRIALS windows; return mean PSI, any-alarm rate, SIGNIFICANT rate."""

    psis, any_alarm, significant = [], 0, 0

    for _ in range(TRIALS):
        psi, verdict = one_trial(rng, nr, nc, bins, delta)
        psis.append(psi)
        any_alarm += verdict != "NO_DRIFT"
        significant += verdict == "SIGNIFICANT_DRIFT"

    return dict(
        psi=float(np.mean(psis)),
        any=any_alarm / TRIALS,
        sig=significant / TRIALS,
    )


def e2_window_size(rng):
    rows = []

    for nc in [50, 100, 200, 500]:
        null = cell(rng, 1000, nc, 10, 0.0)
        small = cell(rng, 1000, nc, 10, 0.25)
        half = cell(rng, 1000, nc, 10, 0.5)

        rows.append(dict(
            nc=nc,
            null_psi=null["psi"],
            eq_4_1=(10 - 1) * (1 / 1000 + 1 / nc),
            false_alarm=null["any"],
            any_025=small["any"],
            sig_025=small["sig"],
            sig_05=half["sig"],
        ))

    return rows


def e3_bins(rng):
    rows = []

    for bins in [5, 10, 20]:
        null = cell(rng, 1000, 100, bins, 0.0)
        half = cell(rng, 1000, 100, bins, 0.5)

        rows.append(dict(
            bins=bins,
            null_psi=null["psi"],
            false_alarm=null["any"],
            false_sig=null["sig"],
            psi_05=half["psi"],
            sig_05=half["sig"],
        ))

    return rows


def e4_reference_size(rng):
    rows = []

    for nr in [250, 500, 1000, 2000]:
        null = cell(rng, nr, 100, 10, 0.0)
        half = cell(rng, nr, 100, 10, 0.5)

        rows.append(dict(
            nr=nr,
            false_alarm=null["any"],
            false_sig=null["sig"],
            sig_05=half["sig"],
        ))

    return rows


def attack_probability(rng, n, attack_share):
    """Benign scores: 85% exact zeros, the rest uniform in [0, 0.3].
    A share of flows is replaced by attack-like scores in [0.6, 1.0]."""

    scores = np.where(rng.random(n) < 0.85, 0.0, rng.uniform(0.0, 0.3, n))

    attacks = rng.random(n) < attack_share
    scores[attacks] = rng.uniform(0.6, 1.0, attacks.sum())

    return scores


def e5_attack_signal(rng):
    rows = []

    for share in [0.0, 0.05, 0.10, 0.20, 0.40]:
        psis, any_alarm, significant = [], 0, 0

        for _ in range(TRIALS):
            ref = attack_probability(rng, 1000, 0.0)      # reference: attack-free
            cur = attack_probability(rng, 100, share)

            psi = calculate_psi(ref, cur)
            _, p_value = calculate_ks(ref, cur)
            verdict = interpret_drift(psi, p_value)

            psis.append(psi)
            any_alarm += verdict != "NO_DRIFT"
            significant += verdict == "SIGNIFICANT_DRIFT"

        rows.append(dict(
            attack_share=share,
            psi=float(np.mean(psis)),
            any=any_alarm / TRIALS,
            sig=significant / TRIALS,
        ))

    return rows


def e6_cost(rng):
    repeats = 2000
    ref = rng.lognormal(MU, SIGMA, 1000)
    cur = rng.lognormal(MU, SIGMA, 100)

    start = time.perf_counter()

    for _ in range(repeats):
        psi = calculate_psi(ref, cur)
        _, p_value = calculate_ks(ref, cur)
        interpret_drift(psi, p_value)

    ms = (time.perf_counter() - start) / repeats * 1000

    return dict(repeats=repeats, ms_per_check=ms, ms_three_variables=3 * ms)


def main():
    rng = np.random.default_rng(SEED)

    results = dict(
        e2=e2_window_size(rng),
        e3=e3_bins(rng),
        e4=e4_reference_size(rng),
        e5=e5_attack_signal(rng),
        e6=e6_cost(rng),
    )

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "extended.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"E2  window size (Nr=1000, B=10, {TRIALS} trials, seed {SEED})")
    print(f"{'Nc':>5} {'null PSI':>9} {'Eq.4.1':>7} {'false alarm':>12} "
          f"{'any d=.25':>10} {'sig d=.25':>10} {'sig d=.5':>9}")
    for r in results["e2"]:
        print(f"{r['nc']:>5} {r['null_psi']:>9.3f} {r['eq_4_1']:>7.3f} "
              f"{r['false_alarm']:>12.1%} {r['any_025']:>10.1%} "
              f"{r['sig_025']:>10.1%} {r['sig_05']:>9.1%}")

    print("\nE3  bins (Nr=1000, Nc=100)")
    print(f"{'B':>4} {'null PSI':>9} {'false alarm':>12} {'false sig':>10} "
          f"{'PSI d=.5':>9} {'sig d=.5':>9}")
    for r in results["e3"]:
        print(f"{r['bins']:>4} {r['null_psi']:>9.3f} {r['false_alarm']:>12.1%} "
              f"{r['false_sig']:>10.1%} {r['psi_05']:>9.3f} {r['sig_05']:>9.1%}")

    print("\nE4  reference size (Nc=100, B=10)")
    print(f"{'Nr':>6} {'false alarm':>12} {'false sig':>10} {'sig d=.5':>9}")
    for r in results["e4"]:
        print(f"{r['nr']:>6} {r['false_alarm']:>12.1%} "
              f"{r['false_sig']:>10.1%} {r['sig_05']:>9.1%}")

    print("\nE5  attack-probability signal (reference attack-free)")
    print(f"{'attack share':>13} {'mean PSI':>9} {'any alarm':>10} {'signif.':>8}")
    for r in results["e5"]:
        print(f"{r['attack_share']:>13.0%} {r['psi']:>9.3f} "
              f"{r['any']:>10.1%} {r['sig']:>8.1%}")

    c = results["e6"]
    print(f"\nE6  cost over {c['repeats']} repetitions: "
          f"{c['ms_per_check']:.2f} ms per variable, "
          f"{c['ms_three_variables']:.2f} ms for three")

    print(f"\nSaved: {out_dir / 'extended.json'}")


if __name__ == "__main__":
    main()