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
    experiment_4_social_vs_blind,
    experiment_5_proprioceptive_control,
    experiment_6_social_facilitation,
    experiment_7_patch_foraging,
    experiment_8_social_content_control,
    experiment_9_salience,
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


class TestExperiment4:
    def test_runs_without_error(self) -> None:
        """Experiment 4 completes with reduced params."""
        result = experiment_4_social_vs_blind(
            num_episodes=3, max_steps=30, n_agents=3, grid_size=10,
        )
        assert "blind" in result
        assert "social" in result
        assert result["blind"]["mean_steps"] > 0
        assert result["social"]["mean_steps"] > 0
        assert result["social"]["mean_patterns"] > 0


class TestExperiment5:
    def test_runs_without_error(self) -> None:
        """Experiment 5 completes with reduced params."""
        result = experiment_5_proprioceptive_control(
            num_episodes=3, max_steps=30, n_agents=3, grid_size=12,
        )
        assert "blind" in result
        assert "social" in result
        assert "proprioceptive" in result
        assert result["blind"]["mean_steps"] > 0
        assert result["social"]["mean_steps"] > 0
        assert result["proprioceptive"]["mean_steps"] > 0
        assert result["proprioceptive"]["mean_patterns"] > 0


class TestExperiment6:
    def test_runs_without_error(self) -> None:
        """Experiment 6 (2D grid) completes with reduced params."""
        result = experiment_6_social_facilitation(
            num_episodes=3, max_steps=30, n_agents=3, grid_size=8,
        )
        for key in ("blind", "social", "proprioceptive"):
            assert result[key]["mean_steps"] > 0
            assert result[key]["mean_patterns"] > 0
            assert "mean_follow_ratio" in result[key]
            assert "mean_spike_follow_rate" in result[key]
            assert "mean_nospike_follow_rate" in result[key]
            assert "mean_resource_rate" in result[key]


class TestExperiment7:
    def test_runs_without_error(self) -> None:
        """Experiment 7 (patch foraging) completes with reduced params."""
        result = experiment_7_patch_foraging(
            num_episodes=3, max_steps=30, n_agents=3, num_patches=4,
        )
        for key in ("blind", "social", "proprioceptive"):
            assert result[key]["mean_steps"] > 0
            assert result[key]["mean_patterns"] > 0
            assert "mean_copy_ratio" in result[key]
            assert "mean_spike_copy_rate" in result[key]
            assert "mean_nospike_copy_rate" in result[key]
            assert "mean_resource_rate" in result[key]


class TestExperiment8:
    def test_runs_without_error(self) -> None:
        """Experiment 8 (controlled content test) completes with reduced params."""
        result = experiment_8_social_content_control(
            num_episodes=3, max_steps=30, n_agents=3, grid_size=8,
        )
        for key in ("scrambled", "social_real", "proprio_real"):
            assert result[key]["mean_steps"] > 0
            assert result[key]["mean_patterns"] > 0
            assert "follow_ratio_ci" in result[key]
            assert "survival_ci" in result[key]
            assert "resource_rate_ci" in result[key]
            assert "distant_ratio_ci" in result[key]
            # CI is a 3-tuple (mean, lo, hi)
            ci = result[key]["survival_ci"]
            assert len(ci) == 3
            assert ci[1] <= ci[0] <= ci[2]


class TestExperiment9:
    def test_runs_without_error(self) -> None:
        """Experiment 9 (salience) completes with reduced params."""
        result = experiment_9_salience(
            num_episodes=3, max_steps=30, n_agents=3, grid_size=8,
        )
        for key in ("no_salience", "salience_real", "salience_scrambled"):
            assert result[key]["mean_steps"] > 0
            assert result[key]["mean_patterns"] > 0
            assert "survival_ci" in result[key]
            assert "resource_rate_ci" in result[key]
            # CI is a 3-tuple (mean, lo, hi)
            ci = result[key]["survival_ci"]
            assert len(ci) == 3
            assert ci[1] <= ci[0] <= ci[2]
        # Salience conditions should have weight profiles
        assert result["salience_real"]["salience_pos_weight"] > 0
        assert result["salience_real"]["salience_soc_weight"] > 0
        # No-salience should have zero weight (not initialized)
        assert result["no_salience"]["salience_pos_weight"] == 0.0
