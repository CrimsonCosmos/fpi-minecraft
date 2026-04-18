"""Experiments: Does the Architecture Actually Matter? (Phase 8 — Revised)

Three experiments testing whether temporal credit assignment, self-model action
scoring, and multi-scale hierarchy produce measurable advantages on harder
environments.

Run: PYTHONPATH=src .venv/bin/python experiments/run_experiments.py
"""

from __future__ import annotations

import numpy as np

from fpi.agent.core import Agent
from fpi.agent.introspection import SelfModel
from fpi.env.base import ContextualSurvivalEnv
from fpi.live.encoder import NumericEncoder
from fpi.live.stream import Stream
from fpi.live.watcher import Watcher
from fpi.primitives.vitality import Vitality


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ListStream(Stream):
    """A stream backed by a pre-built list of string values."""

    def __init__(self, values: list[str], stream_name: str = "list") -> None:
        self._values = list(values)
        self._pos = 0
        self._name = stream_name

    @property
    def name(self) -> str:
        return self._name

    def poll(self) -> list[str]:
        if self._pos < len(self._values):
            val = self._values[self._pos]
            self._pos += 1
            return [val]
        return []

    def reset(self) -> None:
        self._pos = 0


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    """Print a simple ASCII table."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(f"  {header_line}")
    print(f"  {'-+-'.join('-' * w for w in widths)}")
    for row in rows:
        line = " | ".join(r.ljust(w) for r, w in zip(row, widths))
        print(f"  {line}")
    print()


# ---------------------------------------------------------------------------
# Experiment 1: Self-Model on Contextual Survival (harder env)
# ---------------------------------------------------------------------------

def experiment_1_self_model_survival(
    num_episodes: int = 100,
    max_steps: int = 200,
    phase_length: int = 50,
) -> dict:
    """Compare survival with and without self-model on ContextualSurvivalEnv.

    The contextual env shifts resources every phase_length steps.
    Self-model should help: surprise_momentum spikes at transitions,
    causing the agent to discount stale predictions and become conservative.

    Returns dict with results for both conditions.
    """
    print("\n>>> Experiment 1: Self-Model on Contextual Survival")
    print(f"    {num_episodes} episodes, {max_steps} steps, phase={phase_length}")

    results = {}

    for label, use_self_model in [("standard", False), ("self-model", True)]:
        survival_times: list[int] = []
        for episode in range(num_episodes):
            seed = episode  # Same seed sequence for fairness
            sm = SelfModel() if use_self_model else None
            agent = Agent(
                similarity_threshold=0.7,
                seed=seed,
                max_patterns=20,
                max_associations=60,
                association_decay_rate=0.005,
                self_model=sm,
            )
            env = ContextualSurvivalEnv(
                grid_size=10,
                phase_length=phase_length,
                resource_sets=[[2, 4], [6, 8]],
                max_steps=max_steps,
            )
            episode_results = agent.run_survival_episode(env, max_steps=max_steps)
            survival_times.append(len(episode_results))

        arr = np.array(survival_times, dtype=float)
        results[label] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "max": int(np.max(arr)),
            "min": int(np.min(arr)),
            "std": float(np.std(arr)),
        }

    # Print results
    print_table(
        "Experiment 1: Self-Model on Contextual Survival",
        ["Condition", "Mean", "Median", "Max", "Min", "Std"],
        [
            [
                label,
                f"{r['mean']:.1f}",
                f"{r['median']:.1f}",
                str(r["max"]),
                str(r["min"]),
                f"{r['std']:.1f}",
            ]
            for label, r in results.items()
        ],
    )

    diff = results["self-model"]["mean"] - results["standard"]["mean"]
    pct = (diff / max(results["standard"]["mean"], 1.0)) * 100
    print(f"  Difference: {diff:+.1f} steps ({pct:+.1f}%)")
    if diff > 0:
        print("  Result: Self-model agent survives LONGER. Null hypothesis REJECTED.")
    elif diff < 0:
        print("  Result: Self-model agent survives SHORTER. Null hypothesis CONFIRMED.")
    else:
        print("  Result: No difference. Null hypothesis CONFIRMED.")

    return results


# ---------------------------------------------------------------------------
# Experiment 2: Temporal Credit Assignment (retroactive valence)
# ---------------------------------------------------------------------------

def experiment_2_embodiment_vs_zscore() -> dict:
    """Compare valence-based ranking to z-score for distinguishing
    benign outliers from destabilizing anomalies.

    With retroactive valence adjustment, the "95" pattern should get
    WORSE valence when followed by chaos (retrospective penalty flows
    backward from the chaotic aftermath).

    Returns dict with results.
    """
    print("\n>>> Experiment 2: Temporal Credit Assignment (Retroactive Valence)")

    # Build synthetic data stream (200 values)
    values: list[str] = []

    # Phase 1: Baseline (ticks 0-59) — stable "50"
    values.extend(["50"] * 60)
    # Phase 2: Benign spike (tick 60) then recovery (ticks 61-79)
    values.append("95")
    values.extend(["50"] * 19)
    # Phase 3: Second baseline (ticks 80-119) — stable "50"
    values.extend(["50"] * 40)
    # Phase 4: Destabilizing spike (tick 120) then chaos (ticks 121-139)
    values.append("95")
    chaos_values = ["20", "35", "65", "80"]
    for i in range(19):
        values.append(chaos_values[i % len(chaos_values)])
    # Phase 5: Recovery (ticks 140-199) — stable "50"
    values.extend(["50"] * 60)

    assert len(values) == 200

    # --- Z-score baseline ---
    window = 20
    z_scores_at_spikes = {}
    running: list[float] = []
    for i, v in enumerate(values):
        fv = float(v)
        running.append(fv)
        if len(running) > window:
            running = running[-window:]
        if i in (60, 120):  # The two "95" spikes
            arr = np.array(running[:-1])  # Exclude current value
            mean = float(np.mean(arr))
            std = float(np.std(arr))
            if std > 0:
                z = abs(fv - mean) / std
            elif abs(fv - mean) > 0:
                z = float("inf")
            else:
                z = 0.0
            z_scores_at_spikes[i] = z

    # --- Watcher (now with retroactive valence) ---
    stream = ListStream(values, stream_name="exp2")
    watcher = Watcher(
        stream=stream,
        surprise_threshold=0.3,
        agent_kwargs={
            "similarity_threshold": 0.7,
            "max_patterns": 30,
            "max_associations": 100,
            "association_decay_rate": 0.005,
        },
    )

    pid_95: int | None = None
    valence_after_benign: float | None = None
    valence_after_destab: float | None = None
    vitality_at_benign_spike: float | None = None
    vitality_after_benign: float | None = None
    vitality_at_destab_spike: float | None = None
    vitality_after_destab: float | None = None

    for tick in range(200):
        watcher.poll_and_observe()
        cp = watcher.agent.world_model.current_pattern

        if tick == 60 and cp is not None:
            pid_95 = cp.pattern_id
            vitality_at_benign_spike = watcher.agent.vitality.energy

        if tick == 79:
            vitality_after_benign = watcher.agent.vitality.energy
            if pid_95 is not None:
                valence_after_benign = watcher.agent.valence.get(pid_95)

        if tick == 120:
            vitality_at_destab_spike = watcher.agent.vitality.energy

        if tick == 139:
            vitality_after_destab = watcher.agent.vitality.energy
            if pid_95 is not None:
                valence_after_destab = watcher.agent.valence.get(pid_95)

    benign_vitality_change = (
        (vitality_after_benign - vitality_at_benign_spike)
        if vitality_after_benign is not None and vitality_at_benign_spike is not None
        else None
    )
    destab_vitality_change = (
        (vitality_after_destab - vitality_at_destab_spike)
        if vitality_after_destab is not None and vitality_at_destab_spike is not None
        else None
    )

    valence_benign_context = valence_after_benign
    valence_destab_context = valence_after_destab

    results = {
        "z_score_benign_spike": z_scores_at_spikes.get(60, 0.0),
        "z_score_destab_spike": z_scores_at_spikes.get(120, 0.0),
        "valence_benign_context": valence_benign_context,
        "valence_destab_context": valence_destab_context,
        "benign_vitality_change": benign_vitality_change,
        "destab_vitality_change": destab_vitality_change,
    }

    # Print results
    print_table(
        "Experiment 2: Temporal Credit Assignment",
        ["Metric", "Benign '95'", "Destab '95'", "Same?"],
        [
            [
                "Z-score",
                f"{results['z_score_benign_spike']:.2f}" if np.isfinite(results["z_score_benign_spike"]) else "inf",
                f"{results['z_score_destab_spike']:.2f}" if np.isfinite(results["z_score_destab_spike"]) else "inf",
                "YES" if (
                    results["z_score_benign_spike"] == results["z_score_destab_spike"]
                    or (
                        np.isfinite(results["z_score_benign_spike"])
                        and np.isfinite(results["z_score_destab_spike"])
                        and abs(results["z_score_benign_spike"] - results["z_score_destab_spike"]) < 0.01
                    )
                ) else "NO",
            ],
            [
                "Valence",
                f"{results['valence_benign_context']:.4f}" if results["valence_benign_context"] is not None else "N/A",
                f"{results['valence_destab_context']:.4f}" if results["valence_destab_context"] is not None else "N/A",
                "YES" if (
                    results["valence_benign_context"] is not None
                    and results["valence_destab_context"] is not None
                    and abs(results["valence_benign_context"] - results["valence_destab_context"]) < 0.001
                ) else "NO",
            ],
        ],
    )

    z_b = results["z_score_benign_spike"]
    z_d = results["z_score_destab_spike"]
    z_same = (z_b == z_d) or (np.isfinite(z_b) and np.isfinite(z_d) and abs(z_b - z_d) < 0.01)
    v_diff = (
        results["valence_benign_context"] is not None
        and results["valence_destab_context"] is not None
        and abs(results["valence_benign_context"] - results["valence_destab_context"]) > 0.001
    )

    if z_same and v_diff:
        print("  Z-scores are identical (memoryless). Valence differs (context-aware).")
        print("  Result: Retroactive valence distinguishes what z-score cannot.")
        print("  Null hypothesis REJECTED.")
    elif not v_diff:
        print("  Valence is the same in both contexts.")
        print("  Result: Retroactive valence adds nothing. Null hypothesis CONFIRMED.")
    else:
        print("  Z-scores differ (unexpected). Results inconclusive.")

    return results


# ---------------------------------------------------------------------------
# Experiment 3: Multi-Scale on Context-Switching Data
# ---------------------------------------------------------------------------

def experiment_3_multiscale_vs_single(
    num_ticks: int = 300,
    context_length: int = 50,
) -> dict:
    """Compare prediction quality on context-switching data.

    Two contexts with different cycle lengths:
    - Context A: cycle "10" -> "20" -> "30" (period 3)
    - Context B: cycle "40" -> "50" -> "60" -> "70" (period 4)
    Alternates every context_length ticks.

    Single-scale window=3 or 4 can only learn one context well.
    Multi-scale (3, 4) should catch both.

    Returns dict with results.
    """
    print("\n>>> Experiment 3: Multi-Scale on Context-Switching Data")

    # Build context-switching data
    cycle_a = ["10", "20", "30"]  # period 3
    cycle_b = ["40", "50", "60", "70"]  # period 4
    values: list[str] = []
    for block in range(num_ticks // context_length + 1):
        if block % 2 == 0:
            # Context A
            for i in range(context_length):
                values.append(cycle_a[i % len(cycle_a)])
        else:
            # Context B
            for i in range(context_length):
                values.append(cycle_b[i % len(cycle_b)])
    values = values[:num_ticks]

    configs = {
        "no-hierarchy": {"sequence_window": 0, "temporal_scales": None},
        "single-scale-3": {"sequence_window": 3, "temporal_scales": None},
        "multi-scale-3,4": {"sequence_window": 0, "temporal_scales": (3, 4)},
    }

    results = {}
    # Measure surprise over last 2/3 of ticks (after learning)
    learning_period = num_ticks * 2 // 3

    for label, cfg in configs.items():
        stream = ListStream(list(values), stream_name=f"exp3-{label}")
        watcher = Watcher(
            stream=stream,
            surprise_threshold=0.5,
            agent_kwargs={
                "similarity_threshold": 0.7,
                "max_patterns": 30,
                "max_associations": 100,
                "association_decay_rate": 0.005,
            },
            sequence_window=cfg["sequence_window"],
            temporal_scales=cfg["temporal_scales"],
        )

        surprises: list[float] = []
        for tick in range(num_ticks):
            watcher.poll_and_observe()
            s = watcher.agent.world_model.last_surprise
            if tick >= (num_ticks - learning_period):
                surprises.append(s)

        status = watcher.get_status()
        arr = np.array(surprises)

        results[label] = {
            "avg_surprise": float(np.mean(arr)),
            "median_surprise": float(np.median(arr)),
            "pattern_count": status["patterns_learned"],
            "has_temporal": status.get("temporal") is not None,
            "has_sequences": status.get("sequences") is not None,
        }

        if status.get("temporal"):
            scales_info = status["temporal"]["scales"]
            for scale_key, info in scales_info.items():
                results[label][f"temporal_scale_{scale_key}_patterns"] = info["pattern_count"]

    # Print results
    print_table(
        "Experiment 3: Multi-Scale on Context-Switching Data",
        ["Configuration", "Avg Surprise", "Median Surprise", "L1 Patterns"],
        [
            [
                label,
                f"{r['avg_surprise']:.4f}",
                f"{r['median_surprise']:.4f}",
                str(r["pattern_count"]),
            ]
            for label, r in results.items()
        ],
    )

    # Print temporal hierarchy details if available
    for label, r in results.items():
        temporal_keys = [k for k in r if k.startswith("temporal_scale_")]
        if temporal_keys:
            print(f"  {label} temporal details: ", end="")
            parts = [f"scale {k.split('_')[2]}: {r[k]} patterns" for k in temporal_keys]
            print(", ".join(parts))

    # Compare
    no_hier = results["no-hierarchy"]["avg_surprise"]
    single = results["single-scale-3"]["avg_surprise"]
    multi = results["multi-scale-3,4"]["avg_surprise"]

    print(f"\n  No hierarchy avg surprise:  {no_hier:.4f}")
    print(f"  Single-scale avg surprise:  {single:.4f}")
    print(f"  Multi-scale avg surprise:   {multi:.4f}")

    if multi < single - 0.001:
        print("  Result: Multi-scale achieves lower surprise. Null hypothesis REJECTED.")
    elif single < no_hier - 0.001:
        print("  Result: Single-scale helps but multi-scale doesn't add more.")
        print("  Null hypothesis PARTIALLY CONFIRMED (multi adds nothing over single).")
    else:
        print("  Result: No meaningful difference. Null hypothesis CONFIRMED.")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  FP Intelligence: Phase 8 Experiments")
    print("  Close the Loops — Credit Assignment + Harder Environments")
    print("=" * 60)

    r1 = experiment_1_self_model_survival()
    r2 = experiment_2_embodiment_vs_zscore()
    r3 = experiment_3_multiscale_vs_single()

    print("\n" + "=" * 60)
    print("  All experiments complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
