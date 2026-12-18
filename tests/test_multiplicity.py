"""Tests for periodicity_z (Fisher-g) and multiplicity accounting."""

import numpy as np

from features import FeatureEngine
from multiplicity import MultiplicityTracker, p_two_sided_z, z_from_autocorr
from anomaly_triggers import AnomalyDetector


def _engine(window=512, step=512):
    return FeatureEngine(window=window, step=step, history=10)


def test_white_noise_low_periodicity():
    rng = np.random.default_rng(1234)
    vals = []
    for _ in range(30):
        frames = _engine().push(rng.integers(0, 256, 512, dtype=np.uint8))
        vals.append(frames[0].periodicity_z)
    assert np.median(vals) < 2.5, vals  # one-sided z under null is small


def test_pulsed_periodicity_detected():
    """A stream built from a repeating 16-sample block (stuck-bit /
    clock-refresh artifact shape) must produce a large z."""
    rng = np.random.default_rng(7)
    blk = rng.integers(0, 256, 16, dtype=np.uint8)
    w = np.tile(blk, 32)  # 512 samples, period 16
    z = _engine().push(w)[0].periodicity_z
    assert z > 4.0, z


def test_white_noise_periodicity_in_range():
    rng = np.random.default_rng(99)
    w = rng.integers(0, 256, 512, dtype=np.uint8)
    z = _engine().push(w)[0].periodicity_z
    assert 0.0 <= z <= 40.0


def test_constant_stream_returns_zero():
    w = np.full(512, 77, dtype=np.uint8)
    assert _engine().push(w)[0].periodicity_z == 0.0


def test_detector_fires_periodicity_alarm(tmp_path):
    det = AnomalyDetector(output_dir=str(tmp_path), audio=False)
    rng = np.random.default_rng(11)
    blk = rng.integers(0, 256, 16, dtype=np.uint8)
    w = np.tile(blk, 32)
    eng = _engine()
    fired_names = set()
    for _ in range(4):
        frames = eng.push(w)
        for fr in frames:
            for ev in det.push(fr):
                fired_names.add(ev.trigger_name)
    det.close()
    assert "periodicity_alarm" in fired_names


def test_bh_step_up_basic():
    tr = MultiplicityTracker(output_dir="/tmp", alpha=0.05)
    m = 100
    for i in range(m):
        tr.add("runs_anomaly", (i + 1) / (m * 10.0), fired=False, frame_index=i)
    # one genuine signal
    tr.add("periodicity_alarm", 1e-9, fired=True, frame_index=m)
    crit = tr.bh_threshold()
    assert crit is not None
    surv = tr.survivors()
    assert surv.get("periodicity_alarm") == 1


def test_expected_false_positives_sum():
    tr = MultiplicityTracker(output_dir="/tmp")
    for _ in range(1000):
        tr.add("runs_anomaly", 0.05, fired=False, frame_index=0)
    assert abs(tr.expected_false_positives() - 50.0) < 1e-9


def test_autocorr_z_conversion():
    # r = 0.12 at n=512 -> z ~= 2.715
    assert abs(z_from_autocorr(0.12, 512) - 0.12 * np.sqrt(512)) < 1e-9
    assert 0 < p_two_sided_z(2.715) < 0.01
