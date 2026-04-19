"""Experiments: Does the Architecture Actually Matter? (Phase 8 + 9)

Experiments testing whether temporal credit assignment, self-model action
scoring, multi-scale hierarchy, and social perception produce measurable
advantages.

Run: PYTHONPATH=src .venv/bin/python experiments/run_experiments.py
"""

from __future__ import annotations

import numpy as np

from fpi.agent.core import Agent
from fpi.agent.introspection import SelfModel
from fpi.env.base import ContextualSurvivalEnv
from fpi.env.shared import SharedGridEnv
from fpi.env.social import SocialGridEnv
from fpi.env.shared_2d import SharedGrid2DEnv
from fpi.env.social_2d import SocialGrid2DEnv
from fpi.env.patch import PatchForagingEnv
from fpi.evolution.genome import Genome
from fpi.live.encoder import NumericEncoder
from fpi.live.stream import Stream
from fpi.live.watcher import Watcher
from fpi.primitives.vitality import Vitality
from fpi.society.core import Society
from fpi.society.social_society import SocialSociety
from fpi.society.bridge import SignalBridge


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


def bootstrap_ci(
    data: np.ndarray, n_boot: int = 1000, ci: float = 0.95,
) -> tuple[float, float, float]:
    """Return (mean, lower_95, upper_95) via bootstrap resampling."""
    if len(data) == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(42)
    means = np.array([
        float(np.mean(rng.choice(data, size=len(data), replace=True)))
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    return (
        float(np.mean(data)),
        float(np.percentile(means, alpha * 100)),
        float(np.percentile(means, (1 - alpha) * 100)),
    )


def fmt_ci(mean: float, lo: float, hi: float, decimals: int = 1) -> str:
    """Format a CI as 'mean (lo - hi)'."""
    return f"{mean:.{decimals}f} ({lo:.{decimals}f}-{hi:.{decimals}f})"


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
# Experiment 4: Social Perception vs Blind (Phase 9)
# ---------------------------------------------------------------------------

def experiment_4_social_vs_blind(
    num_episodes: int = 50,
    max_steps: int = 200,
    n_agents: int = 6,
    grid_size: int = 20,
    perception_radius: int = 5,
) -> dict:
    """Compare survival of blind agents vs social agents.

    Blind: SharedGridEnv (6-dim observations, position only).
    Social: SocialGridEnv (21-dim observations, includes leaked state).

    Hypothesis: Social agents survive longer because they learn that
    observation patterns including high-vitality-neighbor signals
    precede finding resources. Not programmed — emerges from WorldModel
    learning on 21-dim signals.

    Returns dict with results for both conditions.
    """
    print("\n>>> Experiment 4: Social Perception vs Blind")
    print(f"    {num_episodes} episodes, {max_steps} steps, {n_agents} agents, "
          f"grid={grid_size}, radius={perception_radius}")

    results = {}

    for label, use_social in [("blind", False), ("social", True)]:
        episode_survivals: list[float] = []
        episode_patterns: list[int] = []

        for episode in range(num_episodes):
            seed = episode + 100  # Offset from exp 1 seeds

            rng = np.random.default_rng(seed)
            agents = []
            for _ in range(n_agents):
                agent = Agent(
                    similarity_threshold=0.7,
                    seed=int(rng.integers(0, 2**31)),
                    max_patterns=20,
                    max_associations=60,
                    association_decay_rate=0.005,
                )
                agents.append(agent)

            if use_social:
                env = SocialGridEnv(
                    grid_size=grid_size,
                    num_resources=4,
                    resource_value=0.3,
                    resource_regen_rate=0.05,
                    move_cost=0.015,
                    stay_cost=0.005,
                    max_steps=max_steps,
                    seed=seed,
                    perception_radius=perception_radius,
                )
                bridge = SignalBridge(grid_size=grid_size, n_regions=4)
                society = SocialSociety(
                    agents=agents, env=env, bridge=bridge, seed=seed,
                )
            else:
                env = SharedGridEnv(
                    grid_size=grid_size,
                    num_resources=4,
                    resource_value=0.3,
                    resource_regen_rate=0.05,
                    move_cost=0.015,
                    stay_cost=0.005,
                    max_steps=max_steps,
                    seed=seed,
                )
                bridge = SignalBridge(grid_size=grid_size, n_regions=4)
                society = Society(
                    agents=agents, env=env, bridge=bridge, seed=seed,
                )

            episode_results = society.run_episode(max_steps=max_steps)

            # Mean survival: how many ticks each agent survived
            alive_at_end = sum(1 for a in agents if a.vitality.alive)
            mean_vitality = (
                sum(a.vitality.energy for a in agents if a.vitality.alive) / max(alive_at_end, 1)
            )
            episode_survivals.append(len(episode_results))
            total_patterns = sum(a.world_model.memory.pattern_count for a in agents)
            episode_patterns.append(total_patterns)

        arr = np.array(episode_survivals, dtype=float)
        pat_arr = np.array(episode_patterns, dtype=float)
        results[label] = {
            "mean_steps": float(np.mean(arr)),
            "median_steps": float(np.median(arr)),
            "std_steps": float(np.std(arr)),
            "mean_patterns": float(np.mean(pat_arr)),
        }

    # Print results
    print_table(
        "Experiment 4: Social Perception vs Blind",
        ["Condition", "Mean Steps", "Median", "Std", "Avg Patterns"],
        [
            [
                label,
                f"{r['mean_steps']:.1f}",
                f"{r['median_steps']:.1f}",
                f"{r['std_steps']:.1f}",
                f"{r['mean_patterns']:.1f}",
            ]
            for label, r in results.items()
        ],
    )

    diff = results["social"]["mean_steps"] - results["blind"]["mean_steps"]
    pct = (diff / max(results["blind"]["mean_steps"], 1.0)) * 100
    print(f"  Difference: {diff:+.1f} steps ({pct:+.1f}%)")
    print(f"  Pattern richness: social {results['social']['mean_patterns']:.0f} vs "
          f"blind {results['blind']['mean_patterns']:.0f}")

    if diff > 0:
        print("  Result: Social agents survive LONGER. Null hypothesis REJECTED.")
    elif diff < 0:
        print("  Result: Social agents survive SHORTER. Null hypothesis CONFIRMED.")
    else:
        print("  Result: No difference. Null hypothesis CONFIRMED.")

    return results


# ---------------------------------------------------------------------------
# Experiment 5: Proprioceptive Control (Phase 10)
# ---------------------------------------------------------------------------

def experiment_5_proprioceptive_control(
    num_episodes: int = 50,
    max_steps: int = 200,
    n_agents: int = 6,
    grid_size: int = 25,
    perception_radius: int = 5,
) -> dict:
    """Compare blind, social, and proprioceptive agents on a harder environment.

    Three conditions:
    1. Blind: SharedGridEnv (6 dims) — baseline
    2. Social: SocialGridEnv, include_self_emission=False (21 dims)
    3. Proprioceptive: SocialGridEnv, include_self_emission=True (32 dims)

    Harder environment (vs Exp 4): larger grid, fewer resources, slower regen.

    Primary metric: mean survival time.
    Secondary metric: action distribution divergence between low and high
    vitality states (instrumental control signature).

    Returns dict with results for all conditions.
    """
    print("\n>>> Experiment 5: Proprioceptive Control (Phase 10)")
    print(f"    {num_episodes} episodes, {max_steps} steps, {n_agents} agents, "
          f"grid={grid_size}, radius={perception_radius}")

    # Harder env params
    num_resources = 2
    resource_regen_rate = 0.02
    resource_value = 0.35

    # Condition: (label, use_social, use_self_emission, similarity_threshold)
    # Centered self-emission produces lower cosine similarities than uncentered
    # Gaussian encoding, so proprioceptive agents need a lower threshold to
    # maintain similar pattern granularity (~30-40 total patterns).
    conditions = [
        ("blind", False, False, 0.7),
        ("social", True, False, 0.7),
        ("proprioceptive", True, True, 0.6),
    ]

    results = {}

    for label, use_social, use_self_emission, sim_threshold in conditions:
        episode_survivals: list[float] = []
        episode_patterns: list[int] = []
        all_action_divergences: list[float] = []

        for episode in range(num_episodes):
            seed = episode + 200  # Offset from other experiments

            rng = np.random.default_rng(seed)
            agents = []
            for _ in range(n_agents):
                agent = Agent(
                    similarity_threshold=sim_threshold,
                    seed=int(rng.integers(0, 2**31)),
                    max_patterns=20,
                    max_associations=60,
                    association_decay_rate=0.005,
                )
                agents.append(agent)

            env_kwargs = dict(
                grid_size=grid_size,
                num_resources=num_resources,
                resource_value=resource_value,
                resource_regen_rate=resource_regen_rate,
                move_cost=0.015,
                stay_cost=0.005,
                max_steps=max_steps,
                seed=seed,
            )

            if use_social:
                env = SocialGridEnv(
                    **env_kwargs,
                    perception_radius=perception_radius,
                    include_self_emission=use_self_emission,
                )
                bridge = SignalBridge(grid_size=grid_size, n_regions=4)
                society = SocialSociety(
                    agents=agents, env=env, bridge=bridge, seed=seed,
                )
            else:
                env = SharedGridEnv(**env_kwargs)
                bridge = SignalBridge(grid_size=grid_size, n_regions=4)
                society = Society(
                    agents=agents, env=env, bridge=bridge, seed=seed,
                )

            episode_results = society.run_episode(max_steps=max_steps)
            episode_survivals.append(len(episode_results))

            total_patterns = sum(a.world_model.memory.pattern_count for a in agents)
            episode_patterns.append(total_patterns)

            # Compute action divergence: L1 distance between action distributions
            # in low-vitality vs high-vitality states
            for agent in agents:
                low_actions = np.zeros(3)
                high_actions = np.zeros(3)
                for step in agent.history:
                    if step.action is not None and 0 <= step.action < 3:
                        if step.vitality < 0.4:
                            low_actions[step.action] += 1
                        elif step.vitality > 0.6:
                            high_actions[step.action] += 1

                low_total = low_actions.sum()
                high_total = high_actions.sum()
                if low_total > 5 and high_total > 5:
                    low_dist = low_actions / low_total
                    high_dist = high_actions / high_total
                    divergence = float(np.sum(np.abs(low_dist - high_dist)))
                    all_action_divergences.append(divergence)

        arr = np.array(episode_survivals, dtype=float)
        pat_arr = np.array(episode_patterns, dtype=float)
        div_arr = np.array(all_action_divergences) if all_action_divergences else np.array([0.0])

        results[label] = {
            "mean_steps": float(np.mean(arr)),
            "median_steps": float(np.median(arr)),
            "std_steps": float(np.std(arr)),
            "mean_patterns": float(np.mean(pat_arr)),
            "mean_action_divergence": float(np.mean(div_arr)),
            "n_divergence_samples": len(all_action_divergences),
        }

    # Print results
    print_table(
        "Experiment 5: Proprioceptive Control",
        ["Condition", "Mean Steps", "Median", "Std", "Patterns", "Act Diverg", "N"],
        [
            [
                label,
                f"{r['mean_steps']:.1f}",
                f"{r['median_steps']:.1f}",
                f"{r['std_steps']:.1f}",
                f"{r['mean_patterns']:.1f}",
                f"{r['mean_action_divergence']:.3f}",
                str(r["n_divergence_samples"]),
            ]
            for label, r in results.items()
        ],
    )

    # Survival comparison
    blind_mean = results["blind"]["mean_steps"]
    social_mean = results["social"]["mean_steps"]
    proprio_mean = results["proprioceptive"]["mean_steps"]

    print(f"\n  Survival: blind={blind_mean:.1f}, social={social_mean:.1f}, "
          f"proprioceptive={proprio_mean:.1f}")
    if proprio_mean > social_mean > blind_mean:
        print("  Result: Proprioceptive > Social > Blind. Full gradient confirmed.")
    elif proprio_mean > blind_mean:
        print("  Result: Proprioceptive agents survive longer than blind.")
    else:
        print("  Result: No survival advantage for proprioception. Null confirmed.")

    # Action divergence comparison
    blind_div = results["blind"]["mean_action_divergence"]
    social_div = results["social"]["mean_action_divergence"]
    proprio_div = results["proprioceptive"]["mean_action_divergence"]

    print(f"\n  Action divergence: blind={blind_div:.3f}, social={social_div:.3f}, "
          f"proprioceptive={proprio_div:.3f}")
    if proprio_div > social_div + 0.01:
        print("  Result: Proprioceptive agents show MORE state-dependent behavior.")
        print("  Instrumental control signature DETECTED.")
    elif proprio_div > blind_div + 0.01:
        print("  Result: Proprioceptive divergence exceeds blind but not social.")
    else:
        print("  Result: No divergence advantage. Null confirmed.")

    return results


# ---------------------------------------------------------------------------
# Experiment 6: Social Facilitation — 2D Grid (Phase 10, Step 4)
# ---------------------------------------------------------------------------

def experiment_6_social_facilitation(
    num_episodes: int = 50,
    max_steps: int = 200,
    n_agents: int = 6,
    grid_size: int = 15,
    perception_radius: int = 5,
) -> dict:
    """Test social facilitation on a 2D grid with agent persistence.

    2D fixes the 1D information bottleneck: direction now carries real
    information (4 options, not 2). Clustered resources mean following
    A's direction narrows the search from 4 to 1 direction.

    Agent persistence: WorldModel/Valence persist across episodes.
    Only Vitality/history/tick reset between episodes. This allows
    learning to accumulate.

    Key metric: conditional following rate (same as before, adapted for 2D).

    Returns dict with results for all conditions.
    """
    print("\n>>> Experiment 6: Social Facilitation — 2D Grid")
    print(f"    {num_episodes} episodes, {max_steps} steps, {n_agents} agents, "
          f"grid={grid_size}, radius={perception_radius}")
    print(f"    Agent persistence: WorldModel/Valence persist across episodes")
    print(f"    Clustered resources: regen=0.002, cluster_prob=0.8, value=0.4")

    num_resources = 4
    resource_regen_rate = 0.002
    resource_cluster_prob = 0.8
    resource_value = 0.4

    # Condition: (label, use_social, use_self_emission, similarity_threshold)
    conditions = [
        ("blind", False, False, 0.7),
        ("social", True, False, 0.7),
        ("proprioceptive", True, True, 0.6),
    ]

    results = {}

    for label, use_social, use_self_emission, sim_threshold in conditions:
        episode_survivals: list[float] = []
        episode_patterns: list[int] = []
        all_resource_rates: list[float] = []
        all_spike_follow_rates: list[float] = []
        all_nospike_follow_rates: list[float] = []
        all_follow_ratios: list[float] = []

        seed_base = 300
        rng = np.random.default_rng(seed_base)

        # Create persistent agents ONCE
        agents = []
        for _ in range(n_agents):
            agent = Agent(
                similarity_threshold=sim_threshold,
                seed=int(rng.integers(0, 2**31)),
                max_patterns=20,
                max_associations=60,
                association_decay_rate=0.005,
            )
            agents.append(agent)

        for episode in range(num_episodes):
            seed = episode + seed_base

            # Reset agents for new episode (preserve WorldModel/Valence)
            for agent in agents:
                agent.vitality = Vitality()
                agent._tick = 0
                agent.history = []
                agent.world_model.reset_stats()

            if use_social:
                env = SocialGrid2DEnv(
                    grid_size=grid_size,
                    num_resources=num_resources,
                    resource_value=resource_value,
                    resource_regen_rate=resource_regen_rate,
                    resource_cluster_prob=resource_cluster_prob,
                    move_cost=0.015,
                    stay_cost=0.005,
                    max_steps=max_steps,
                    seed=seed,
                    perception_radius=perception_radius,
                    include_self_emission=use_self_emission,
                )
            else:
                env = SharedGrid2DEnv(
                    grid_size=grid_size,
                    num_resources=num_resources,
                    resource_value=resource_value,
                    resource_regen_rate=resource_regen_rate,
                    resource_cluster_prob=resource_cluster_prob,
                    move_cost=0.015,
                    stay_cost=0.005,
                    max_steps=max_steps,
                    seed=seed,
                )

            # Register agents
            for idx in range(n_agents):
                obs = env.register_agent(idx)
                agents[idx].step_with_action(obs, 0.0, None)
                if use_social:
                    env.update_agent_state(
                        idx, agents[idx].vitality.energy,
                        agents[idx].world_model.last_surprise,
                    )

            # Manual step loop
            action_log: list[dict[int, int]] = []  # tick → {agent_id: action}
            for tick in range(max_steps):
                alive = [i for i in range(n_agents) if agents[i].vitality.alive]
                if not alive:
                    break

                tick_actions: dict[int, int] = {}
                rng_ep = np.random.default_rng(seed * 10000 + tick)
                order = list(alive)
                rng_ep.shuffle(order)

                for idx in order:
                    action = agents[idx].select_action(env.action_space)
                    obs, delta, done = env.step_agent(idx, action)
                    agents[idx].step_with_action(obs, delta, action)
                    if use_social:
                        env.update_agent_state(
                            idx, agents[idx].vitality.energy,
                            agents[idx].world_model.last_surprise,
                        )
                    tick_actions[idx] = action

                env.tick()
                action_log.append(tick_actions)
                if done:
                    break

            survival = len(action_log)
            episode_survivals.append(survival)
            total_patterns = sum(a.world_model.memory.pattern_count for a in agents)
            episode_patterns.append(total_patterns)

            # --- Conditional following metric (2D) ---
            # "Following" = B's action matches A's previous action (same direction)
            # Random baseline = 25% (1 of 4 movement directions)
            follow_after_spike = 0
            total_after_spike = 0
            follow_after_nospike = 0
            total_after_nospike = 0

            for t in range(1, len(action_log)):
                for b_id in range(n_agents):
                    if t >= len(agents[b_id].history):
                        continue
                    if not agents[b_id].vitality.alive:
                        continue

                    # Find B's nearest neighbor (Manhattan distance)
                    pos_b = env.agent_positions.get(b_id)
                    if pos_b is None:
                        continue
                    nearest_a = None
                    nearest_dist = float("inf")
                    for a_id in range(n_agents):
                        if a_id == b_id:
                            continue
                        pos_a = env.agent_positions.get(a_id)
                        if pos_a is None:
                            continue
                        d = abs(pos_b[0] - pos_a[0]) + abs(pos_b[1] - pos_a[1])
                        if d <= perception_radius and d < nearest_dist:
                            nearest_dist = d
                            nearest_a = a_id

                    if nearest_a is None:
                        continue
                    if t - 1 >= len(agents[nearest_a].history):
                        continue

                    a_vit_delta = agents[nearest_a].history[t - 1].vitality_delta
                    a_action = agents[nearest_a].history[t - 1].action
                    b_action = agents[b_id].history[t].action

                    # Only count movement actions (0-3, not stay=4)
                    if b_action is None or a_action is None:
                        continue
                    if b_action == 4 or a_action == 4:
                        continue
                    following = b_action == a_action

                    if a_vit_delta > 0:
                        total_after_spike += 1
                        follow_after_spike += int(following)
                    else:
                        total_after_nospike += 1
                        follow_after_nospike += int(following)

            spike_rate = follow_after_spike / max(total_after_spike, 1)
            nospike_rate = follow_after_nospike / max(total_after_nospike, 1)
            follow_ratio = spike_rate / max(nospike_rate, 0.001)

            if total_after_spike > 0:
                all_spike_follow_rates.append(spike_rate)
                all_nospike_follow_rates.append(nospike_rate)
                all_follow_ratios.append(follow_ratio)

            # Resource discovery rate
            total_alive_ticks = 0
            total_finds = 0
            for agent in agents:
                for step in agent.history:
                    total_alive_ticks += 1
                    if step.vitality_delta > 0:
                        total_finds += 1
            resource_rate = total_finds / max(total_alive_ticks, 1)
            all_resource_rates.append(resource_rate)

        arr = np.array(episode_survivals, dtype=float)
        pat_arr = np.array(episode_patterns, dtype=float)
        rate_arr = np.array(all_resource_rates)
        spike_arr = np.array(all_spike_follow_rates) if all_spike_follow_rates else np.array([0.0])
        nospike_arr = np.array(all_nospike_follow_rates) if all_nospike_follow_rates else np.array([0.0])
        ratio_arr = np.array(all_follow_ratios) if all_follow_ratios else np.array([1.0])

        results[label] = {
            "mean_steps": float(np.mean(arr)),
            "median_steps": float(np.median(arr)),
            "std_steps": float(np.std(arr)),
            "mean_patterns": float(np.mean(pat_arr)),
            "mean_spike_follow_rate": float(np.mean(spike_arr)),
            "mean_nospike_follow_rate": float(np.mean(nospike_arr)),
            "mean_follow_ratio": float(np.mean(ratio_arr)),
            "mean_resource_rate": float(np.mean(rate_arr)),
            "n_follow_samples": len(all_follow_ratios),
        }

    # Print results
    print_table(
        "Experiment 6: Social Facilitation — 2D Grid (Persistent Agents)",
        ["Condition", "Steps", "Patterns", "Spike Follow", "NoSpike Follow", "Ratio", "Res Rate"],
        [
            [
                label,
                f"{r['mean_steps']:.1f}",
                f"{r['mean_patterns']:.1f}",
                f"{r['mean_spike_follow_rate']:.3f}",
                f"{r['mean_nospike_follow_rate']:.3f}",
                f"{r['mean_follow_ratio']:.3f}",
                f"{r['mean_resource_rate']:.4f}",
            ]
            for label, r in results.items()
        ],
    )

    blind_mean = results["blind"]["mean_steps"]
    social_mean = results["social"]["mean_steps"]
    proprio_mean = results["proprioceptive"]["mean_steps"]

    print(f"\n  Survival: blind={blind_mean:.1f}, social={social_mean:.1f}, "
          f"proprioceptive={proprio_mean:.1f}")

    blind_ratio = results["blind"]["mean_follow_ratio"]
    social_ratio = results["social"]["mean_follow_ratio"]
    proprio_ratio = results["proprioceptive"]["mean_follow_ratio"]

    print(f"\n  Conditional follow ratio (1.0 = no differential, random = 0.25 per dir):")
    print(f"    blind={blind_ratio:.3f}, social={social_ratio:.3f}, "
          f"proprioceptive={proprio_ratio:.3f}")

    if social_ratio > blind_ratio + 0.05 and social_ratio > 1.05:
        print("  Result: Social agents follow MORE after neighbor vitality spike.")
        print("  Social facilitation via gaze following DETECTED.")
    elif proprio_ratio > blind_ratio + 0.05 and proprio_ratio > 1.05:
        print("  Result: Proprioceptive agents show differential following.")
        print("  Social facilitation DETECTED (proprioceptive only).")
    else:
        print("  Result: No differential following detected in 2D grid.")

    return results


# ---------------------------------------------------------------------------
# Experiment 7: Social Facilitation — Patch Foraging (Phase 10, Step 4)
# ---------------------------------------------------------------------------

def experiment_7_patch_foraging(
    num_episodes: int = 50,
    max_steps: int = 200,
    n_agents: int = 6,
    num_patches: int = 8,
) -> dict:
    """Test social facilitation via patch copying.

    Patch foraging is the cleanest possible social learning test: Agent A's
    patch choice is directly observable, and B can copy it. No spatial
    navigation to confound the signal.

    Key metric: conditional patch copying rate.
    P(B chooses same patch as A | A got reward there last tick)
    vs P(B chooses same patch as A | A did NOT get reward last tick)
    Random baseline: 1/num_patches = 12.5% for 8 patches.

    Agent persistence: WorldModel/Valence persist across episodes.

    Returns dict with results for all conditions.
    """
    print("\n>>> Experiment 7: Social Facilitation — Patch Foraging")
    print(f"    {num_episodes} episodes, {max_steps} steps, {n_agents} agents, "
          f"{num_patches} patches")
    print(f"    Agent persistence: WorldModel/Valence persist across episodes")

    # Condition: (label, include_social, include_self_emission, similarity_threshold)
    conditions = [
        ("blind", False, False, 0.7),
        ("social", True, False, 0.7),
        ("proprioceptive", True, True, 0.6),
    ]

    results = {}

    for label, include_social, include_self_emission, sim_threshold in conditions:
        episode_survivals: list[float] = []
        episode_patterns: list[int] = []
        all_resource_rates: list[float] = []
        all_spike_copy_rates: list[float] = []
        all_nospike_copy_rates: list[float] = []
        all_copy_ratios: list[float] = []

        seed_base = 400
        rng = np.random.default_rng(seed_base)

        # Create persistent agents ONCE
        agents = []
        for _ in range(n_agents):
            agent = Agent(
                similarity_threshold=sim_threshold,
                seed=int(rng.integers(0, 2**31)),
                max_patterns=20,
                max_associations=60,
                association_decay_rate=0.005,
            )
            agents.append(agent)

        for episode in range(num_episodes):
            seed = episode + seed_base

            # Reset agents for new episode (preserve WorldModel/Valence)
            for agent in agents:
                agent.vitality = Vitality()
                agent._tick = 0
                agent.history = []
                agent.world_model.reset_stats()

            env = PatchForagingEnv(
                num_patches=num_patches,
                num_rich=2,
                rich_prob=0.5,
                poor_prob=0.05,
                resource_value=0.4,
                visit_cost=0.01,
                max_steps=max_steps,
                seed=seed,
                include_social=include_social,
                include_self_emission=include_self_emission,
            )

            # Register agents
            for idx in range(n_agents):
                obs = env.register_agent(idx)
                agents[idx].step_with_action(obs, 0.0, None)
                if include_social:
                    env.update_agent_state(
                        idx, agents[idx].vitality.energy,
                        agents[idx].world_model.last_surprise,
                    )

            # Manual step loop
            patch_log: list[dict[int, int]] = []  # tick → {agent_id: patch}
            for tick in range(max_steps):
                alive = [i for i in range(n_agents) if agents[i].vitality.alive]
                if not alive:
                    break

                rng_ep = np.random.default_rng(seed * 10000 + tick)
                order = list(alive)
                rng_ep.shuffle(order)

                tick_patches: dict[int, int] = {}
                for idx in order:
                    action = agents[idx].select_action(env.action_space)
                    obs, delta, done = env.step_agent(idx, action)
                    agents[idx].step_with_action(obs, delta, action)
                    if include_social:
                        env.update_agent_state(
                            idx, agents[idx].vitality.energy,
                            agents[idx].world_model.last_surprise,
                        )
                    tick_patches[idx] = action

                env.tick()
                patch_log.append(tick_patches)
                if done:
                    break

            survival = len(patch_log)
            episode_survivals.append(survival)
            total_patterns = sum(a.world_model.memory.pattern_count for a in agents)
            episode_patterns.append(total_patterns)

            # --- Conditional patch copying metric ---
            # For each pair (A, B): after A chose patch P and got reward,
            # does B choose P at next tick more than when A didn't get reward?
            copy_after_spike = 0
            total_after_spike = 0
            copy_after_nospike = 0
            total_after_nospike = 0

            for t in range(1, len(patch_log)):
                for b_id in range(n_agents):
                    if t >= len(agents[b_id].history):
                        continue
                    b_patch = agents[b_id].history[t].action
                    if b_patch is None:
                        continue

                    for a_id in range(n_agents):
                        if a_id == b_id:
                            continue
                        if t - 1 >= len(agents[a_id].history):
                            continue

                        a_patch = agents[a_id].history[t - 1].action
                        a_vit_delta = agents[a_id].history[t - 1].vitality_delta

                        if a_patch is None:
                            continue

                        copied = b_patch == a_patch

                        if a_vit_delta > 0:
                            total_after_spike += 1
                            copy_after_spike += int(copied)
                        else:
                            total_after_nospike += 1
                            copy_after_nospike += int(copied)

            spike_copy = copy_after_spike / max(total_after_spike, 1)
            nospike_copy = copy_after_nospike / max(total_after_nospike, 1)
            copy_ratio = spike_copy / max(nospike_copy, 0.001)

            if total_after_spike > 0:
                all_spike_copy_rates.append(spike_copy)
                all_nospike_copy_rates.append(nospike_copy)
                all_copy_ratios.append(copy_ratio)

            # Resource discovery rate
            total_alive_ticks = 0
            total_finds = 0
            for agent in agents:
                for step in agent.history:
                    total_alive_ticks += 1
                    if step.vitality_delta > 0:
                        total_finds += 1
            resource_rate = total_finds / max(total_alive_ticks, 1)
            all_resource_rates.append(resource_rate)

        arr = np.array(episode_survivals, dtype=float)
        pat_arr = np.array(episode_patterns, dtype=float)
        rate_arr = np.array(all_resource_rates)
        spike_arr = np.array(all_spike_copy_rates) if all_spike_copy_rates else np.array([0.0])
        nospike_arr = np.array(all_nospike_copy_rates) if all_nospike_copy_rates else np.array([0.0])
        ratio_arr = np.array(all_copy_ratios) if all_copy_ratios else np.array([1.0])

        results[label] = {
            "mean_steps": float(np.mean(arr)),
            "median_steps": float(np.median(arr)),
            "std_steps": float(np.std(arr)),
            "mean_patterns": float(np.mean(pat_arr)),
            "mean_spike_copy_rate": float(np.mean(spike_arr)),
            "mean_nospike_copy_rate": float(np.mean(nospike_arr)),
            "mean_copy_ratio": float(np.mean(ratio_arr)),
            "mean_resource_rate": float(np.mean(rate_arr)),
            "n_copy_samples": len(all_copy_ratios),
        }

    # Print results
    random_baseline = 1.0 / num_patches
    print_table(
        f"Experiment 7: Patch Foraging (random baseline = {random_baseline:.3f})",
        ["Condition", "Steps", "Patterns", "Spike Copy", "NoSpike Copy", "Ratio", "Res Rate"],
        [
            [
                label,
                f"{r['mean_steps']:.1f}",
                f"{r['mean_patterns']:.1f}",
                f"{r['mean_spike_copy_rate']:.3f}",
                f"{r['mean_nospike_copy_rate']:.3f}",
                f"{r['mean_copy_ratio']:.3f}",
                f"{r['mean_resource_rate']:.4f}",
            ]
            for label, r in results.items()
        ],
    )

    blind_mean = results["blind"]["mean_steps"]
    social_mean = results["social"]["mean_steps"]
    proprio_mean = results["proprioceptive"]["mean_steps"]

    print(f"\n  Survival: blind={blind_mean:.1f}, social={social_mean:.1f}, "
          f"proprioceptive={proprio_mean:.1f}")

    blind_ratio = results["blind"]["mean_copy_ratio"]
    social_ratio = results["social"]["mean_copy_ratio"]
    proprio_ratio = results["proprioceptive"]["mean_copy_ratio"]

    print(f"\n  Conditional copy ratio (1.0 = no differential):")
    print(f"    blind={blind_ratio:.3f}, social={social_ratio:.3f}, "
          f"proprioceptive={proprio_ratio:.3f}")

    social_spike = results["social"]["mean_spike_copy_rate"]
    print(f"\n  Social spike copy rate: {social_spike:.3f} vs random baseline: {random_baseline:.3f}")

    if social_ratio > blind_ratio + 0.05 and social_ratio > 1.05:
        print("  Result: Social agents copy A's patch MORE after A's reward.")
        print("  Social facilitation via patch copying DETECTED.")
    elif social_spike > random_baseline * 1.5:
        print("  Result: Social agents' spike copy rate > 1.5x random baseline.")
        print("  Evidence of social information use.")
    else:
        print("  Result: No differential patch copying detected.")

    return results


# ---------------------------------------------------------------------------
# Experiment 8: Controlled Test — Social Content vs Dimensionality
# ---------------------------------------------------------------------------

def experiment_8_social_content_control(
    num_episodes: int = 50,
    max_steps: int = 200,
    n_agents: int = 6,
    grid_size: int = 15,
    perception_radius: int = 5,
) -> dict:
    """Controlled test: does social CONTENT help, or just more dimensions?

    All conditions use:
    - Same observation dimensionality (44 dims)
    - Same similarity threshold (0.7)
    - Same environment parameters
    - Agent persistence across episodes

    Three conditions:
    1. scrambled: social + self-emission dims filled with random values
       from same distributions (dimensionality control)
    2. social_real: REAL social dims, scrambled self-emission
    3. proprio_real: REAL social + REAL self-emission

    If social_real > scrambled → social content helps (not just dims).
    If proprio_real > social_real → self-emission adds beyond social.
    If all ≈ equal → just dimensionality, content doesn't matter.

    All metrics reported with bootstrap 95% CIs.
    """
    print("\n>>> Experiment 8: Controlled Test — Social Content vs Dimensionality")
    print(f"    {num_episodes} episodes, {max_steps} steps, {n_agents} agents, "
          f"grid={grid_size}, radius={perception_radius}")
    print(f"    ALL conditions: 44 dims, threshold=0.7, include_self_emission=True")
    print(f"    Control: scrambled social/self dims vs real dims")

    num_resources = 4
    resource_regen_rate = 0.002
    resource_cluster_prob = 0.8
    resource_value = 0.4
    sim_threshold = 0.7  # SAME for all conditions

    # (label, scramble_social, scramble_self_emission)
    conditions = [
        ("scrambled", True, True),
        ("social_real", False, True),
        ("proprio_real", False, False),
    ]

    results = {}

    for label, scramble_social, scramble_self_emission in conditions:
        episode_survivals: list[float] = []
        episode_patterns: list[int] = []
        all_resource_rates: list[float] = []
        # Within-radius following
        all_spike_follow: list[float] = []
        all_nospike_follow: list[float] = []
        all_follow_ratios: list[float] = []
        # Distant following (spatial gradient control)
        all_distant_spike_follow: list[float] = []
        all_distant_nospike_follow: list[float] = []
        all_distant_ratios: list[float] = []

        seed_base = 500
        rng = np.random.default_rng(seed_base)

        # Create persistent agents ONCE
        agents = []
        for _ in range(n_agents):
            agent = Agent(
                similarity_threshold=sim_threshold,
                seed=int(rng.integers(0, 2**31)),
                max_patterns=20,
                max_associations=60,
                association_decay_rate=0.005,
            )
            agents.append(agent)

        for episode in range(num_episodes):
            seed = episode + seed_base

            # Reset agents (preserve WorldModel/Valence)
            for agent in agents:
                agent.vitality = Vitality()
                agent._tick = 0
                agent.history = []
                agent.world_model.reset_stats()

            env = SocialGrid2DEnv(
                grid_size=grid_size,
                num_resources=num_resources,
                resource_value=resource_value,
                resource_regen_rate=resource_regen_rate,
                resource_cluster_prob=resource_cluster_prob,
                move_cost=0.015,
                stay_cost=0.005,
                max_steps=max_steps,
                seed=seed,
                perception_radius=perception_radius,
                include_self_emission=True,  # ALL conditions have 44 dims
                scramble_social=scramble_social,
                scramble_self_emission=scramble_self_emission,
            )

            # Register agents
            for idx in range(n_agents):
                obs = env.register_agent(idx)
                agents[idx].step_with_action(obs, 0.0, None)
                env.update_agent_state(
                    idx, agents[idx].vitality.energy,
                    agents[idx].world_model.last_surprise,
                )

            # Manual step loop — track positions for metric
            position_log: list[dict[int, tuple[int, int]]] = []
            for tick in range(max_steps):
                alive = [i for i in range(n_agents) if agents[i].vitality.alive]
                if not alive:
                    break

                rng_ep = np.random.default_rng(seed * 10000 + tick)
                order = list(alive)
                rng_ep.shuffle(order)

                for idx in order:
                    action = agents[idx].select_action(env.action_space)
                    obs, delta, done = env.step_agent(idx, action)
                    agents[idx].step_with_action(obs, delta, action)
                    env.update_agent_state(
                        idx, agents[idx].vitality.energy,
                        agents[idx].world_model.last_surprise,
                    )

                position_log.append(dict(env.agent_positions))
                env.tick()
                if done:
                    break

            survival = len(position_log)
            episode_survivals.append(survival)
            total_patterns = sum(a.world_model.memory.pattern_count for a in agents)
            episode_patterns.append(total_patterns)

            # --- Conditional following metric with spatial gradient control ---
            near_spike_f, near_spike_t = 0, 0
            near_nospike_f, near_nospike_t = 0, 0
            far_spike_f, far_spike_t = 0, 0
            far_nospike_f, far_nospike_t = 0, 0

            for t in range(1, len(position_log)):
                pos_t = position_log[t]
                for b_id in range(n_agents):
                    if t >= len(agents[b_id].history):
                        continue
                    b_pos = pos_t.get(b_id)
                    if b_pos is None:
                        continue
                    b_action = agents[b_id].history[t].action
                    if b_action is None or b_action == 4:
                        continue

                    for a_id in range(n_agents):
                        if a_id == b_id:
                            continue
                        if t - 1 >= len(agents[a_id].history):
                            continue
                        a_pos = pos_t.get(a_id)
                        if a_pos is None:
                            continue

                        a_action = agents[a_id].history[t - 1].action
                        a_vit_delta = agents[a_id].history[t - 1].vitality_delta
                        if a_action is None or a_action == 4:
                            continue

                        following = int(b_action == a_action)
                        d = abs(b_pos[0] - a_pos[0]) + abs(b_pos[1] - a_pos[1])

                        if d <= perception_radius:
                            if a_vit_delta > 0:
                                near_spike_t += 1
                                near_spike_f += following
                            else:
                                near_nospike_t += 1
                                near_nospike_f += following
                        else:
                            if a_vit_delta > 0:
                                far_spike_t += 1
                                far_spike_f += following
                            else:
                                far_nospike_t += 1
                                far_nospike_f += following

            # Within-radius ratio
            near_spike_rate = near_spike_f / max(near_spike_t, 1)
            near_nospike_rate = near_nospike_f / max(near_nospike_t, 1)
            near_ratio = near_spike_rate / max(near_nospike_rate, 0.001)
            if near_spike_t > 0:
                all_spike_follow.append(near_spike_rate)
                all_nospike_follow.append(near_nospike_rate)
                all_follow_ratios.append(near_ratio)

            # Distant ratio (spatial gradient control)
            far_spike_rate = far_spike_f / max(far_spike_t, 1)
            far_nospike_rate = far_nospike_f / max(far_nospike_t, 1)
            far_ratio = far_spike_rate / max(far_nospike_rate, 0.001)
            if far_spike_t > 0:
                all_distant_spike_follow.append(far_spike_rate)
                all_distant_nospike_follow.append(far_nospike_rate)
                all_distant_ratios.append(far_ratio)

            # Resource discovery rate
            total_alive_ticks = 0
            total_finds = 0
            for agent in agents:
                for step in agent.history:
                    total_alive_ticks += 1
                    if step.vitality_delta > 0:
                        total_finds += 1
            all_resource_rates.append(total_finds / max(total_alive_ticks, 1))

        # Bootstrap CIs
        surv_arr = np.array(episode_survivals, dtype=float)
        pat_arr = np.array(episode_patterns, dtype=float)
        rate_arr = np.array(all_resource_rates)
        ratio_arr = np.array(all_follow_ratios) if all_follow_ratios else np.array([1.0])
        dist_ratio_arr = np.array(all_distant_ratios) if all_distant_ratios else np.array([1.0])

        surv_ci = bootstrap_ci(surv_arr)
        pat_ci = bootstrap_ci(pat_arr)
        rate_ci = bootstrap_ci(rate_arr)
        ratio_ci = bootstrap_ci(ratio_arr)
        dist_ratio_ci = bootstrap_ci(dist_ratio_arr)

        spike_arr = np.array(all_spike_follow) if all_spike_follow else np.array([0.0])
        nospike_arr = np.array(all_nospike_follow) if all_nospike_follow else np.array([0.0])

        results[label] = {
            "mean_steps": surv_ci[0],
            "survival_ci": surv_ci,
            "mean_patterns": pat_ci[0],
            "patterns_ci": pat_ci,
            "mean_spike_follow_rate": float(np.mean(spike_arr)),
            "mean_nospike_follow_rate": float(np.mean(nospike_arr)),
            "mean_follow_ratio": ratio_ci[0],
            "follow_ratio_ci": ratio_ci,
            "mean_distant_ratio": dist_ratio_ci[0],
            "distant_ratio_ci": dist_ratio_ci,
            "mean_resource_rate": rate_ci[0],
            "resource_rate_ci": rate_ci,
            "n_follow_samples": len(all_follow_ratios),
            "n_distant_samples": len(all_distant_ratios),
        }

    # Print results
    print_table(
        "Experiment 8: Social Content vs Dimensionality (ALL 44-dim, threshold=0.7)",
        ["Condition", "Survival (95% CI)", "Patterns", "Follow Ratio (95% CI)", "Distant Ratio", "Res Rate"],
        [
            [
                label,
                fmt_ci(*r["survival_ci"]),
                f"{r['mean_patterns']:.1f}",
                fmt_ci(*r["follow_ratio_ci"], decimals=3),
                fmt_ci(*r["distant_ratio_ci"], decimals=3),
                fmt_ci(*r["resource_rate_ci"], decimals=4),
            ]
            for label, r in results.items()
        ],
    )

    # Interpretation
    scr = results["scrambled"]
    soc = results["social_real"]
    pro = results["proprio_real"]

    print(f"\n  Key comparisons (bootstrap 95% CIs):")
    print(f"    Survival:     scrambled={fmt_ci(*scr['survival_ci'])}")
    print(f"                  social   ={fmt_ci(*soc['survival_ci'])}")
    print(f"                  proprio  ={fmt_ci(*pro['survival_ci'])}")

    print(f"\n    Follow ratio: scrambled={fmt_ci(*scr['follow_ratio_ci'], decimals=3)}")
    print(f"                  social   ={fmt_ci(*soc['follow_ratio_ci'], decimals=3)}")
    print(f"                  proprio  ={fmt_ci(*pro['follow_ratio_ci'], decimals=3)}")

    # Check CI overlap for social vs scrambled
    soc_lo = soc["survival_ci"][1]
    scr_hi = scr["survival_ci"][2]
    if soc_lo > scr_hi:
        print(f"\n  Social survival CI [{soc_lo:.1f}, {soc['survival_ci'][2]:.1f}] does NOT overlap "
              f"scrambled CI [{scr['survival_ci'][1]:.1f}, {scr_hi:.1f}].")
        print("  Evidence: social content improves survival beyond dimensionality alone.")
    else:
        print(f"\n  Social and scrambled survival CIs overlap.")
        print("  No evidence that social content improves survival beyond dimensionality.")

    # Spatial gradient control
    print(f"\n  Spatial gradient control (distant agents, outside perception radius):")
    for lbl in ("scrambled", "social_real", "proprio_real"):
        r = results[lbl]
        print(f"    {lbl:14s}: distant ratio={fmt_ci(*r['distant_ratio_ci'], decimals=3)} "
              f"(n={r['n_distant_samples']})")
    print("  (Distant ratio should be ~1.0 if metric is not confounded by shared gradients)")

    return results


# ---------------------------------------------------------------------------
# Experiment 9: Salience-Weighted Pattern Matching
# ---------------------------------------------------------------------------

def experiment_9_salience(
    num_episodes: int = 50,
    max_steps: int = 200,
    n_agents: int = 6,
    grid_size: int = 15,
    perception_radius: int = 5,
) -> dict:
    """Does learned dimension weighting (salience) let agents USE social content?

    Experiment 8 showed cosine similarity treats all dims equally, so social
    content doesn't help. Salience learns per-dimension weights from prediction
    errors: dimensions that deviate from pattern centroids when outcomes are
    unexpected get higher weight.

    Three conditions (all 44-dim, threshold=0.7):
    1. no_salience: real social content, uniform weights (Experiment 8 baseline)
    2. salience_real: real social content + learned salience weights
    3. salience_scrambled: scrambled social/self + learned salience (control)

    If salience_real > no_salience → salience helps use social content.
    If salience_real > salience_scrambled → real content + salience > noise + salience.
    """
    print("\n>>> Experiment 9: Retroactive Salience + Modal Similarity")
    print(f"    {num_episodes} episodes, {max_steps} steps, {n_agents} agents, "
          f"grid={grid_size}, radius={perception_radius}")
    print(f"    ALL conditions: 44 dims, threshold=0.7, include_self_emission=True")
    print(f"    Triple fix: retroactive buffer (6-step), modal similarity, lr=0.2")

    num_resources = 4
    resource_regen_rate = 0.002
    resource_cluster_prob = 0.8
    resource_value = 0.4
    sim_threshold = 0.7

    # Modality slices for modal similarity: position(0-12), social(12-30), self(30-44)
    modal_slices = [(0, 12), (12, 30), (30, 44)]

    # (label, enable_salience, scramble_social, scramble_self_emission, modality_slices)
    conditions = [
        ("no_salience", False, False, False, None),
        ("salience_real", True, False, False, modal_slices),
        ("salience_scrambled", True, True, True, modal_slices),
    ]

    results = {}

    for label, enable_salience, scramble_social, scramble_self_emission, mod_slices in conditions:
        episode_survivals: list[float] = []
        episode_patterns: list[int] = []
        all_resource_rates: list[float] = []

        seed_base = 600
        rng = np.random.default_rng(seed_base)

        # Create persistent agents ONCE
        agents = []
        for _ in range(n_agents):
            agent = Agent(
                similarity_threshold=sim_threshold,
                seed=int(rng.integers(0, 2**31)),
                max_patterns=20,
                max_associations=60,
                association_decay_rate=0.005,
                enable_salience=enable_salience,
                modality_slices=mod_slices,
            )
            agents.append(agent)

        for episode in range(num_episodes):
            seed = episode + seed_base

            # Reset agents (preserve WorldModel/Valence/Salience)
            for agent in agents:
                agent.vitality = Vitality()
                agent._tick = 0
                agent.history = []
                agent.world_model.reset_stats()

            env = SocialGrid2DEnv(
                grid_size=grid_size,
                num_resources=num_resources,
                resource_value=resource_value,
                resource_regen_rate=resource_regen_rate,
                resource_cluster_prob=resource_cluster_prob,
                move_cost=0.015,
                stay_cost=0.005,
                max_steps=max_steps,
                seed=seed,
                perception_radius=perception_radius,
                include_self_emission=True,
                scramble_social=scramble_social,
                scramble_self_emission=scramble_self_emission,
            )

            # Register agents
            for idx in range(n_agents):
                obs = env.register_agent(idx)
                agents[idx].step_with_action(obs, 0.0, None)
                env.update_agent_state(
                    idx, agents[idx].vitality.energy,
                    agents[idx].world_model.last_surprise,
                )

            # Manual step loop
            step_count = 0
            for tick in range(max_steps):
                alive = [i for i in range(n_agents) if agents[i].vitality.alive]
                if not alive:
                    break

                rng_ep = np.random.default_rng(seed * 10000 + tick)
                order = list(alive)
                rng_ep.shuffle(order)

                for idx in order:
                    action = agents[idx].select_action(env.action_space)
                    obs, delta, done = env.step_agent(idx, action)
                    agents[idx].step_with_action(obs, delta, action)
                    env.update_agent_state(
                        idx, agents[idx].vitality.energy,
                        agents[idx].world_model.last_surprise,
                    )

                step_count += 1
                env.tick()
                if done:
                    break

            episode_survivals.append(step_count)
            total_patterns = sum(a.world_model.memory.pattern_count for a in agents)
            episode_patterns.append(total_patterns)

            # Resource discovery rate
            total_alive_ticks = 0
            total_finds = 0
            for agent in agents:
                for step in agent.history:
                    total_alive_ticks += 1
                    if step.vitality_delta > 0:
                        total_finds += 1
            all_resource_rates.append(total_finds / max(total_alive_ticks, 1))

        # Bootstrap CIs
        surv_arr = np.array(episode_survivals, dtype=float)
        pat_arr = np.array(episode_patterns, dtype=float)
        rate_arr = np.array(all_resource_rates)

        surv_ci = bootstrap_ci(surv_arr)
        pat_ci = bootstrap_ci(pat_arr)
        rate_ci = bootstrap_ci(rate_arr)

        # Salience weight profile (average across agents)
        pos_weight = 0.0
        soc_weight = 0.0
        self_weight = 0.0
        n_with_salience = 0
        for agent in agents:
            sal = agent.world_model.memory.distinction._salience
            if sal is not None and sal.dim >= 44:
                pos_weight += float(np.mean(sal.weights[0:12]))
                soc_weight += float(np.mean(sal.weights[12:30]))
                self_weight += float(np.mean(sal.weights[30:44]))
                n_with_salience += 1

        if n_with_salience > 0:
            pos_weight /= n_with_salience
            soc_weight /= n_with_salience
            self_weight /= n_with_salience

        results[label] = {
            "mean_steps": surv_ci[0],
            "survival_ci": surv_ci,
            "mean_patterns": pat_ci[0],
            "patterns_ci": pat_ci,
            "mean_resource_rate": rate_ci[0],
            "resource_rate_ci": rate_ci,
            "salience_pos_weight": pos_weight,
            "salience_soc_weight": soc_weight,
            "salience_self_weight": self_weight,
        }

    # Print results
    print_table(
        "Experiment 9: Salience-Weighted Pattern Matching (ALL 44-dim, threshold=0.7)",
        ["Condition", "Survival (95% CI)", "Patterns", "Res Rate (95% CI)", "Sal: Pos", "Sal: Soc", "Sal: Self"],
        [
            [
                label,
                fmt_ci(*r["survival_ci"]),
                f"{r['mean_patterns']:.1f}",
                fmt_ci(*r["resource_rate_ci"], decimals=4),
                f"{r['salience_pos_weight']:.3f}" if r['salience_pos_weight'] > 0 else "n/a",
                f"{r['salience_soc_weight']:.3f}" if r['salience_soc_weight'] > 0 else "n/a",
                f"{r['salience_self_weight']:.3f}" if r['salience_self_weight'] > 0 else "n/a",
            ]
            for label, r in results.items()
        ],
    )

    # Interpretation
    ns = results["no_salience"]
    sr = results["salience_real"]
    ss = results["salience_scrambled"]

    print(f"\n  Key comparisons (bootstrap 95% CIs):")
    print(f"    Survival:     no_salience      ={fmt_ci(*ns['survival_ci'])}")
    print(f"                  salience_real     ={fmt_ci(*sr['survival_ci'])}")
    print(f"                  salience_scrambled={fmt_ci(*ss['survival_ci'])}")

    print(f"\n    Resource rate: no_salience      ={fmt_ci(*ns['resource_rate_ci'], decimals=4)}")
    print(f"                   salience_real     ={fmt_ci(*sr['resource_rate_ci'], decimals=4)}")
    print(f"                   salience_scrambled={fmt_ci(*ss['resource_rate_ci'], decimals=4)}")

    # Check salience_real vs no_salience
    sr_lo = sr["survival_ci"][1]
    ns_hi = ns["survival_ci"][2]
    if sr_lo > ns_hi:
        print(f"\n  Salience_real survival CI DOES NOT overlap no_salience.")
        print("  Evidence: salience helps agents use social content for survival.")
    else:
        print(f"\n  Salience_real and no_salience survival CIs overlap.")
        print("  No definitive evidence that salience improves survival.")

    # Check salience_real vs salience_scrambled
    sr_rate_lo = sr["resource_rate_ci"][1]
    ss_rate_hi = ss["resource_rate_ci"][2]
    if sr_rate_lo > ss_rate_hi:
        print(f"\n  Salience_real resource rate separates from salience_scrambled.")
        print("  Evidence: learned weights + real content > learned weights + noise.")
    else:
        print("  Salience_real and salience_scrambled resource rates overlap.")

    # Salience profile
    if sr["salience_soc_weight"] > 0:
        print(f"\n  Salience weight profile (salience_real):")
        print(f"    Position dims (0-11):      {sr['salience_pos_weight']:.3f}")
        print(f"    Social dims (12-29):       {sr['salience_soc_weight']:.3f}")
        print(f"    Self-emission dims (30-43): {sr['salience_self_weight']:.3f}")

    if ss["salience_soc_weight"] > 0:
        print(f"\n  Salience weight profile (salience_scrambled):")
        print(f"    Position dims (0-11):      {ss['salience_pos_weight']:.3f}")
        print(f"    Social dims (12-29):       {ss['salience_soc_weight']:.3f}")
        print(f"    Self-emission dims (30-43): {ss['salience_self_weight']:.3f}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  FP Intelligence: Phase 8–10 Experiments")
    print("  Credit Assignment + Social Perception + Proprioceptive Control")
    print("  + Social Facilitation (2D Grid + Patch Foraging)")
    print("  + Controlled Content Test + Salience")
    print("=" * 60)

    r1 = experiment_1_self_model_survival()
    r2 = experiment_2_embodiment_vs_zscore()
    r3 = experiment_3_multiscale_vs_single()
    r4 = experiment_4_social_vs_blind()
    r5 = experiment_5_proprioceptive_control()
    r6 = experiment_6_social_facilitation()
    r7 = experiment_7_patch_foraging()
    r8 = experiment_8_social_content_control()
    r9 = experiment_9_salience()

    print("\n" + "=" * 60)
    print("  All experiments complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
