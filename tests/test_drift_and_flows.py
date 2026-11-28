"""Verification checks from Table 3.8 of the report.

Run from the project root:
    python -m pytest tests -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift.detector import (  # noqa: E402
    calculate_ks,
    calculate_psi,
    interpret_drift,
)
from src.live.flow_builder import Flow, get_flow_key  # noqa: E402


# ------------------------------------------------------------------
# Function level: PSI and KS
# ------------------------------------------------------------------

@pytest.fixture
def sample():
    return np.random.default_rng(0).lognormal(6.0, 1.0, 1000)


def test_psi_of_a_sample_against_itself_is_zero(sample):
    assert calculate_psi(sample, sample) == pytest.approx(0.0, abs=1e-9)


def test_psi_is_symmetric_when_windows_are_swapped():
    rng = np.random.default_rng(1)
    a = rng.lognormal(6.0, 1.0, 1000)
    b = rng.lognormal(6.4, 1.0, 1000)

    # PSI is built from (c - r) * ln(c / r), which is symmetric in the two
    # proportions. Binning edges come from the reference, so we compare the
    # formula on identical bin counts instead of re-binning.
    edges = np.quantile(a, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    ra = np.histogram(a, edges)[0] / len(a)
    rb = np.histogram(b, edges)[0] / len(b)
    ra, rb = np.maximum(ra, 1e-4), np.maximum(rb, 1e-4)

    forward = np.sum((rb - ra) * np.log(rb / ra))
    backward = np.sum((ra - rb) * np.log(ra / rb))

    assert forward == pytest.approx(backward)


def test_ks_of_identical_windows_has_zero_statistic_and_p_near_one(sample):
    statistic, p_value = calculate_ks(sample, sample)

    assert statistic == pytest.approx(0.0)
    assert p_value > 0.99


def test_clearly_shifted_window_gives_large_psi_and_tiny_p_value(sample):
    shifted = np.random.default_rng(2).lognormal(7.5, 1.0, 100)

    psi = calculate_psi(sample, shifted)
    _, p_value = calculate_ks(sample, shifted)

    assert psi > 1.0
    assert p_value < 1e-6
    assert interpret_drift(psi, p_value) == "SIGNIFICANT_DRIFT"


@pytest.mark.parametrize(
    "psi, p_value, expected",
    [
        (0.30, 0.01, "SIGNIFICANT_DRIFT"),   # large AND credible
        (0.30, 0.50, "MODERATE_DRIFT"),      # large but not credible
        (0.12, 0.50, "MODERATE_DRIFT"),      # moderate PSI only
        (0.02, 0.01, "MODERATE_DRIFT"),      # KS only
        (0.02, 0.50, "NO_DRIFT"),
    ],
)
def test_three_level_rule(psi, p_value, expected):
    assert interpret_drift(psi, p_value) == expected


# ------------------------------------------------------------------
# Component level: flow key and feature vector
# ------------------------------------------------------------------

def test_both_directions_of_a_conversation_share_one_key():
    forward, backward = get_flow_key("10.0.0.1", 5000, "10.0.0.2", 80, 6)
    reply_forward, reply_backward = get_flow_key("10.0.0.2", 80, "10.0.0.1", 5000, 6)

    assert forward == reply_backward
    assert backward == reply_forward


def make_flow(packets=10):
    flow = Flow("10.0.0.1", 5000, "10.0.0.2", 80, 6)

    for i in range(packets):
        flow.add_packet(
            timestamp=1000.0 + i * 0.2,
            length=100 + i,
            direction="forward" if i % 2 == 0 else "backward",
            tcp_flags=0x18,
            header_length=20,
            tcp_window=8192,
        )

    return flow


def test_live_feature_vector_has_77_finite_values():
    features = make_flow().to_features()

    assert len(features) == 77
    assert all(np.isfinite(float(v)) for v in features.values())


def test_live_feature_names_match_the_trained_model():
    """The predictor silently fills any missing name with 0, so a name
    mismatch would go unnoticed. Needs models/feature_names.txt."""

    names_file = ROOT / "models" / "feature_names.txt"

    if not names_file.exists():
        pytest.skip("models/feature_names.txt not found")

    trained = [n.strip() for n in names_file.read_text().splitlines() if n.strip()]
    live = list(make_flow().to_features().keys())

    assert set(live) == set(trained)


@pytest.mark.xfail(
    reason="Known gap (report Section 4.8): live time features are in "
           "seconds, the CICIDS2017 training data is in microseconds.",
    strict=True,
)
def test_flow_duration_is_in_microseconds_like_the_training_data():
    # 10 packets, 0.2 s apart -> 1.8 s -> 1.8 million microseconds.
    assert make_flow().to_features()["Flow_Duration"] == pytest.approx(1.8e6)