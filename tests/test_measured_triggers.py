"""Regression checks for fixed-passage trigger readings."""

import unittest

from src.ai_sleep.performance_monitor import FixedProbeMonitor


class TestFixedProbeMonitor(unittest.TestCase):
    def test_degradation_and_drift_streaks_reset_after_a_healthy_evaluation(self):
        monitor = FixedProbeMonitor()
        baseline = (2.0,) * 8
        degraded = (2.4,) * 8
        self.assertEqual(monitor.observe(baseline, 0.15, 0.05)["p_value"], 1.0)
        for expected in (1, 2):
            reading = monitor.observe(degraded, 0.15, 0.05)
            self.assertEqual(reading["degradation_streak"], expected)
            self.assertEqual(reading["drift_streak"], expected)
        reading = monitor.observe(baseline, 0.15, 0.05)
        self.assertEqual(reading["degradation_streak"], 0)
        self.assertEqual(reading["drift_streak"], 0)
        for expected in (1, 2, 3):
            reading = monitor.observe(degraded, 0.15, 0.05)
            self.assertEqual(reading["degradation_streak"], expected)
            self.assertEqual(reading["drift_streak"], expected)

    def test_drift_can_fire_below_degradation_limit_and_requires_worsening(self):
        monitor = FixedProbeMonitor()
        monitor.observe((2.0,) * 8, 0.15, 0.05)
        for _ in range(3):
            reading = monitor.observe((2.1,) * 8, 0.15, 0.05)
        self.assertEqual(reading["degradation_streak"], 0)
        self.assertEqual(reading["drift_streak"], 3)
        self.assertAlmostEqual(reading["p_value"], 1 / 256)
        improved = monitor.observe((1.0,) * 8, 0.15, 0.05)
        self.assertEqual(improved["drift_streak"], 0)
        self.assertEqual(improved["p_value"], 1.0)
