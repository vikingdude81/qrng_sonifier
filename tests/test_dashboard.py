"""Standalone dashboard tests: API routes, in-process pushes, replay feeder."""

import numpy as np
import pytest

import web_dashboard.app as app_mod
from dashboard import feeder, frame_to_dict
from features import FeatureEngine, FeatureFrame
from ingest import ReplayIngestor
from anomaly_triggers import AnomalyDetector
from web_dashboard.app import QRNGDashboard, generate_templates


def _fake_frame(i: int = 0) -> dict:
    return {
        "index": i, "entropy": 0.99, "bias": 0.01, "autocorr_lag1": 0.0,
        "runs_z": 0.1, "hurst": 0.5, "spectral_flat": 0.56,
        "chi_square": 512.0, "serial_corr": 0.0, "gap_test_z": 0.2,
        "periodicity_z": 0.3,
    }


@pytest.fixture
def dash(tmp_path, monkeypatch):
    """Dashboard with templates redirected to a temp dir (no repo pollution)."""
    monkeypatch.setattr(app_mod, "TEMPLATES_DIR", tmp_path / "templates")
    generate_templates()
    d = QRNGDashboard()
    d.setup_routes()
    return d


def test_routes_empty(dash):
    client = dash.app.test_client()
    assert client.get("/api/frames").get_json()["count"] == 0
    assert client.get("/api/latest").get_json() == {}
    assert client.get("/api/fdr").get_json()["n_tests"] == 0
    assert client.get("/api/anomalies").get_json()["count"] == 0


def test_push_frame_visible(dash):
    dash.push_frame(_fake_frame(1))
    body = dash.app.test_client().get("/api/frames").get_json()
    assert body["count"] == 1
    assert body["frames"][0]["periodicity_z"] == 0.3
    assert body["frames"][0]["entropy"] == 0.99


def test_push_anomaly_and_fdr(dash):
    dash.push_anomaly({"trigger_name": "bias_drift", "severity": "warning",
                       "source": "qrng", "frame_index": 3, "timestamp": 0.0,
                       "feature_value": 1.2, "threshold": 1.0, "message": "x",
                       "extra": {}})
    dash.push_fdr({"n_tests": 7, "expected_false_positives": 0.35,
                   "bh_critical_p": 0.006, "bh_survivors": {}})
    client = dash.app.test_client()
    assert client.get("/api/anomalies").get_json()["count"] == 1
    fdr = client.get("/api/fdr").get_json()
    assert fdr["n_tests"] == 7
    assert fdr["bh_survivors"] == {}


def test_index_renders_new_panels(dash):
    html = dash.app.test_client().get("/").get_data(as_text=True)
    assert "Multiplicity Accounting" in html
    assert "Periodicity Z" in html
    assert "fdr_update" in html


def test_frame_to_dict_drops_window():
    frame = FeatureFrame(raw_window=np.zeros(8, dtype=np.uint8))
    frame.entropy = 0.9
    frame.periodicity_z = 0.1
    d = frame_to_dict(frame, index=7)
    assert "raw_window" not in d
    assert d["periodicity_z"] == 0.1
    assert d["index"] == 7


def test_end_to_end_replay(tmp_path, dash):
    """Replay a small archive through the full feeder: frames + FDR land."""
    data = np.random.default_rng(0).integers(0, 256, size=4096, dtype=np.uint8)
    path = tmp_path / "archive.bin"
    path.write_bytes(data.tobytes())

    ingestor = ReplayIngestor(path=str(path), batch_size=512, loop=False,
                              verbose=False)
    engine = FeatureEngine(window=512, step=128)
    detector = AnomalyDetector(output_dir=str(tmp_path), audio=False)

    feeder(dashboard=dash, ingestor=ingestor, engine=engine, detector=detector)

    client = dash.app.test_client()
    frames = client.get("/api/frames").get_json()
    assert frames["count"] > 0
    assert "periodicity_z" in frames["frames"][0]
    fdr = client.get("/api/fdr").get_json()
    assert fdr["n_tests"] > 0