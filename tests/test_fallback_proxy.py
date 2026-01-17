from pathlib import Path

import numpy as np
from aa_affinity.config import ProxySection
from aa_affinity.model.fallback_proxy import ensemble_uncertainty_stats, map_score_to_log10kd


def test_map_score_monotonic():
    cfg = ProxySection(proxy_a=-6.0, proxy_b=0.25, decay_A=2.0, clamp_min_log10KD=-14.0, clamp_max_log10KD=2.0)
    low = map_score_to_log10kd(0.0, cfg)
    high = map_score_to_log10kd(10.0, cfg)
    # higher interface score => lower predicted log10KD (tighter)
    assert high < low


def test_uncertainty_stats():
    stats = ensemble_uncertainty_stats(np.array([-8.0, -7.5, -7.0], dtype=float))
    assert abs(stats["mean"] - (-7.5)) < 1e-6
    assert stats["std"] > 0
    assert stats["iqr"] >= 0
