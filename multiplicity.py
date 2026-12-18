"""
multiplicity.py — False-positive control for the multi-trigger detector.

The detector runs ~10 threshold tests on every FeatureFrame. With windows
arriving every `step` samples, some triggers WILL fire by chance: an
uncorrected anomaly log overstates what the stream actually shows.
(This is the "correction for the number of triggers checked" gap.)

Two layers of accounting:

1. Expected false positives (EFP): for every test whose null distribution
   is known in closed form (z-type statistics under an iid stream),
   accumulate the nominal p-values. E[false firings] = sum of p-values.
   Logged once per run — "of N tests run, k fired; expected by chance: EFP".

2. Benjamini-Hochberg step-up over the collected p-values, at a chosen
   FDR level (default 5%). A fired trigger is *surviving* only if its
   p-value is BH-significant given everything else that was tested.

Statistics with no closed-form null under iid sampling (entropy of a
finite window, Hurst via single R/S estimate, spectral flatness of a
histogram) are deliberately EXCLUDED from the p-value pool — they are
screening heuristics, and pretending otherwise would fabricate
multiplicity control. They keep their consecutive-frame + cooldown
gates, and the report says so.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Discrete uniform on 0..255: sd = sqrt((256^2 - 1)/12)
UNIFORM_UINT8_SD = math.sqrt((256**2 - 1) / 12.0)


def p_two_sided_z(z: float) -> float:
    """Two-sided p from a standard normal z."""
    from statistics import NormalDist
    return 2.0 * NormalDist().cdf(-abs(z))


def p_upper_z(z: float) -> float:
    """One-sided upper-tail p from a standard normal z."""
    from statistics import NormalDist
    return NormalDist().cdf(-z)


def z_from_autocorr(r: float, n: int) -> float:
    """Bartlett: sample autocorrelation at one lag ~ N(0, 1/sqrt(n))."""
    return r * math.sqrt(n) if n > 1 else 0.0


def z_from_bias(bias_norm: float, n: int) -> float:
    """bias_norm = (mean-127.5)/127.5 -> z of the sample mean."""
    if n < 2:
        return 0.0
    return abs(bias_norm) * 127.5 * math.sqrt(n) / UNIFORM_UINT8_SD


def z_from_chi_norm(v: float) -> float:
    """Invert features._chi_square normalisation v = tanh(z/5)/2 + 0.5."""
    x = 2.0 * v - 1.0
    x = max(-0.999999, min(0.999999, x))
    return 5.0 * math.atanh(x)


@dataclass
class TestRecord:
    trigger: str
    p: float
    fired: bool
    frame_index: int


class MultiplicityTracker:
    """
    Collects per-frame nominal p-values for the closed-null subset of
    triggers; produces an expected-false-positive count and a
    Benjamini-Hochberg survivor list at close().
    """

    def __init__(self, output_dir: str = "./output", alpha: float = 0.05):
        self.alpha = alpha
        self._records: List[TestRecord] = []
        os.makedirs(output_dir, exist_ok=True)
        self._report_path = os.path.join(
            output_dir, f"fdr_report_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        )

    def add(self, trigger: str, p: float, fired: bool, frame_index: int) -> None:
        if p is None or not math.isfinite(p):
            return
        self._records.append(TestRecord(trigger, max(p, 1e-300), fired, frame_index))

    @property
    def n_tests(self) -> int:
        return len(self._records)

    def expected_false_positives(self) -> float:
        """Under a global iid null, the expected number of per-frame
        nominal rejections (p <= alpha) across all tracked tests."""
        return self.alpha * self.n_tests

    def mean_p(self) -> float:
        """Mean nominal p across tracked tests; 0.5 under a global null."""
        if not self._records:
            return float("nan")
        return sum(r.p for r in self._records) / len(self._records)

    def bh_threshold(self) -> Optional[float]:
        """BH step-up critical p-value; None if nothing is significant."""
        ps = sorted(r.p for r in self._records)
        m = len(ps)
        crit = None
        for i, p in enumerate(ps, start=1):
            if p <= self.alpha * i / m:
                crit = p
        return crit

    def survivors(self) -> Dict[str, int]:
        """Fired events whose p clears the BH step-up threshold, by trigger."""
        crit = self.bh_threshold()
        if crit is None:
            return {}
        out: Dict[str, int] = {}
        for r in self._records:
            if r.fired and r.p <= crit:
                out[r.trigger] = out.get(r.trigger, 0) + 1
        return out

    def write_report(self, extra_notes: Optional[List[str]] = None) -> str:
        crit = self.bh_threshold()
        efp = self.expected_false_positives()
        surv = self.survivors()
        fired = sum(1 for r in self._records if r.fired)
        with open(self._report_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            w.writerow(["tests_with_closed_null", self.n_tests])
            w.writerow(["fired_on_closed_null_tests", fired])
            w.writerow(["expected_false_positives", f"{efp:.3f}"])
            w.writerow(["fdr_alpha", self.alpha])
            w.writerow(["bh_critical_p", f"{crit:.3e}" if crit is not None else "none"])
            w.writerow(["bh_survivors_total", sum(surv.values())])
            for t, k in sorted(surv.items()):
                w.writerow([f"bh_survivor:{t}", k])
            for note in extra_notes or []:
                w.writerow(["note", note])
        logger.info(
            "FDR report -> %s (tests=%d, fired=%d, EFP=%.2f, survivors=%d)",
            self._report_path, self.n_tests, fired, efp, sum(surv.values()),
        )
        return self._report_path
