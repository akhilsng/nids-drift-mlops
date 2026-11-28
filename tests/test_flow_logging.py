import csv

import pytest

nids = pytest.importorskip("src.live.nids")


class FakePredictor:
    def predict(self, features):
        return {"prediction": 0, "label": "BENIGN", "attack_probability": 0.02}


def make_flow(sport, n_packets, start=1000.0):
    flow = nids.Flow("10.0.0.1", sport, "10.0.0.2", 443, 6)
    for i in range(n_packets):
        flow.add_packet(
            timestamp=start + i * 0.1,
            length=100,
            direction="forward" if i % 2 == 0 else "backward",
        )
    return flow


@pytest.fixture
def clean(monkeypatch, tmp_path):
    monkeypatch.setattr(nids, "predictor", FakePredictor())
    monkeypatch.setattr(nids, "LOG_FILE", str(tmp_path / "log.csv"))
    nids.flows.clear()
    nids.flows_logged = 0
    return tmp_path / "log.csv"


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_one_row_per_flow_regardless_of_size(clean):
    nids.flows["a"] = make_flow(1, 500)
    nids.flows["b"] = make_flow(2, 20)
    nids.flush_all_flows()
    assert len(rows(clean)) == 2
    assert not nids.flows


def test_short_flows_are_not_logged(clean):
    nids.flows["a"] = make_flow(1, nids.PREDICT_AFTER_PACKETS - 1)
    nids.flush_all_flows()
    assert not clean.exists()


def test_idle_flows_expire_active_flows_stay(clean):
    nids.flows["old"] = make_flow(1, 10, start=1000.0)
    nids.flows["live"] = make_flow(2, 10, start=1000.0 + 500)
    nids.expire_idle_flows(now=1000.0 + 500 + 1)
    assert "old" not in nids.flows and "live" in nids.flows
    assert len(rows(clean)) == 1
