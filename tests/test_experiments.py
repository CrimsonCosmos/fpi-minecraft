"""Smoke tests for experiments — each function runs without error."""

import sys
import os

# Ensure experiments module is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

from experiments.run_experiments import (
    experiment_1_self_model_survival,
    experiment_2_embodiment_vs_zscore,
    experiment_3_multiscale_vs_single,
)


class TestExperiment1:
    def test_runs_without_error(self) -> None:
        """Experiment 1 completes with reduced episode count."""
        result = experiment_1_self_model_survival(
            num_episodes=5, max_steps=50, phase_length=15,
        )
        assert "standard" in result
        assert "self-model" in result
        assert result["standard"]["mean"] > 0
        assert result["self-model"]["mean"] > 0


class TestExperiment2:
    def test_runs_without_error(self) -> None:
        """Experiment 2 completes and returns z-scores and valence."""
        result = experiment_2_embodiment_vs_zscore()
        assert "z_score_benign_spike" in result
        assert "z_score_destab_spike" in result
        # Both z-scores should be positive (including inf)
        assert result["z_score_benign_spike"] > 0 or result["z_score_benign_spike"] == float("inf")


class TestExperiment3:
    def test_runs_without_error(self) -> None:
        """Experiment 3 completes with reduced tick count."""
        result = experiment_3_multiscale_vs_single(num_ticks=90, context_length=20)
        assert "no-hierarchy" in result
        assert "single-scale-3" in result
        assert "multi-scale-3,4" in result
        for cfg in result.values():
            assert "avg_surprise" in cfg
            assert cfg["avg_surprise"] >= 0
