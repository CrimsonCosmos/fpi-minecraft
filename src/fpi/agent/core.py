"""Agent — the core sense-predict-act loop.

The Agent is the central coordinator. Each tick it:
1. Senses (receives a signal from the environment)
2. Distinguishes (matches the signal to a pattern)
3. Predicts (what pattern comes next?)
4. Compares (prediction vs. reality = surprise)
5. Updates (strengthen/weaken associations)
6. Acts (selects action based on predicted vitality outcomes)

In Phase 2, the agent has VITALITY — finite energy under entropy — and
must ACT to survive. Action selection is driven by internal state (vitality)
and learned valence (which patterns correlate with energy gain/loss).
This is volition: action from within, not from external prompts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from typing import TYPE_CHECKING

from ..primitives.signal import Signal
from ..primitives.vitality import Vitality
from ..primitives.valence import Valence
from ..world_model.model import WorldModel
from ..env.base import Environment, SurvivalEnv

if TYPE_CHECKING:
    from .introspection import SelfModel


@dataclass
class StepResult:
    """The outcome of a single agent step."""

    observation: Signal
    surprise: float
    predicted_correctly: bool
    tick: int
    action: int | None = None
    vitality: float = 1.0
    vitality_delta: float = 0.0


class Agent:
    """The sense-predict-act loop incarnated.

    The agent has:
    - A world model that learns to predict signals and action outcomes.
    - Vitality: finite energy that depletes under entropy.
    - Valence: learned mapping from patterns to vitality-change correlation.

    Volition emerges from: vitality (why act) + valence (what's good/bad) +
    world model (what will happen if I do X) → action selection.

    Attributes:
        world_model: The predictive engine that learns temporal structure.
        vitality: Finite energy — the ground of all motivation.
        valence: Learned pattern evaluations — what correlates with survival.
        history: Log of per-step results.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.8,
        seed: int | None = None,
        exploration_base: float = 0.15,
        valence_learning_rate: float = 0.3,
        max_patterns: int | None = None,
        max_associations: int | None = None,
        association_decay_rate: float = 0.0,
        maintenance_cost_per_pattern: float = 0.0,
        maintenance_cost_per_association: float = 0.0,
        self_model: SelfModel | None = None,
        enable_salience: bool = False,
        modality_slices: list[tuple[int, int]] | None = None,
    ) -> None:
        self.world_model = WorldModel(
            similarity_threshold=similarity_threshold,
            max_patterns=max_patterns,
            max_associations=max_associations,
            association_decay_rate=association_decay_rate,
            maintenance_cost_per_pattern=maintenance_cost_per_pattern,
            maintenance_cost_per_association=maintenance_cost_per_association,
            enable_salience=enable_salience,
            modality_slices=modality_slices,
        )
        self.vitality = Vitality()
        self.valence = Valence(learning_rate=valence_learning_rate)
        self._exploration_base = exploration_base
        self._self_model = self_model
        self.history: list[StepResult] = []
        self._tick = 0
        self._rng = np.random.default_rng(seed)
        self._recent_pattern_ids: list[int] = []
        self._retroactive_window = 6

    # ------------------------------------------------------------------
    # Phase 1 interface (backward compatible — passive observation)
    # ------------------------------------------------------------------

    def step(self, observation: Signal) -> StepResult:
        """Process one observation from the environment (passive mode).

        Returns a StepResult with the surprise value and whether the
        prediction was correct.
        """
        surprise = self.world_model.observe(observation)
        predicted_correctly = surprise == 0.0

        result = StepResult(
            observation=observation,
            surprise=surprise,
            predicted_correctly=predicted_correctly,
            tick=self._tick,
        )
        self.history.append(result)
        self._tick += 1
        return result

    def run_episode(self, env: Environment, max_steps: int = 1000) -> list[StepResult]:
        """Run a full episode in a passive environment.

        Returns the list of step results for this episode.
        """
        obs = env.reset()
        episode_results: list[StepResult] = []

        result = self.step(obs)
        episode_results.append(result)

        for _ in range(max_steps - 1):
            obs, _reward, done = env.step()
            result = self.step(obs)
            episode_results.append(result)
            if done:
                break

        return episode_results

    # ------------------------------------------------------------------
    # Phase 2 interface — volition (active survival)
    # ------------------------------------------------------------------

    def select_action(self, action_space: list[int]) -> int:
        """Choose an action based on predicted outcomes and valence.

        This IS volition: action driven by internal state, not external prompts.

        Strategy:
        1. For each action, predict outcome and expected vitality change.
        2. Score by: predicted valence * confidence + exploration bonus.
        3. Exploration bonus scales with (1 - urgency): explore when safe,
           exploit when dying.
        4. With some probability, explore randomly (decreases with urgency).
        """
        if not action_space:
            return -1

        current = self.world_model.current_pattern
        if current is None:
            # No model yet — explore randomly
            return int(self._rng.choice(action_space))

        # Cognitive modulations from self-model (all default to neutral)
        chaotic_discount = 1.0
        load_discount = 1.0
        learning_explore_boost = 1.0
        if self._self_model is not None:
            vitals = self._self_model.vitals
            # Chaos dampening: when surprise is trending up, discount predictions
            chaotic_discount = 1.0 - 0.5 * vitals.surprise_momentum
            # Saturation penalty: when cognitive load is high, discount uncertain predictions
            load_discount = 1.0 - vitals.cognitive_load * 0.3
            # Volatility exploration bonus: when learning rate is high, explore more
            learning_explore_boost = 1.0 + vitals.learning_rate

        scores: list[float] = []
        for action in action_space:
            # Try direct vitality prediction first (most useful)
            predicted_vitality = self.world_model.predict_action_vitality(action)
            prediction = self.world_model.predict_action_outcome(action)

            if predicted_vitality is not None and prediction is not None:
                _pattern, confidence = prediction
                confidence_effective = confidence * load_discount
                # Score = expected vitality impact, weighted by confidence + chaos
                score = predicted_vitality * confidence_effective * chaotic_discount
                # Small exploration bonus for uncertain outcomes
                uncertainty = 1.0 - confidence_effective
                explore_bonus = uncertainty * 0.05 * (1.0 - self.vitality.urgency)
                score += explore_bonus * learning_explore_boost
                scores.append(score)
            elif prediction is not None:
                # Have state prediction but no vitality data — use pattern valence
                pattern, confidence = prediction
                confidence_effective = confidence * load_discount
                v = self.valence.get(pattern.pattern_id)
                score = v * confidence_effective * chaotic_discount
                uncertainty = 1.0 - confidence_effective
                explore_bonus = uncertainty * 0.05 * (1.0 - self.vitality.urgency)
                score += explore_bonus * learning_explore_boost
                scores.append(score)
            else:
                # Unknown outcome — exploration bonus (higher when safe)
                explore_bonus = 0.05 * (1.0 - self.vitality.urgency)
                scores.append(explore_bonus * learning_explore_boost)

        # With some probability, explore instead of exploit
        # Exploration probability decreases with urgency
        explore_prob = self._exploration_base * (1.0 - self.vitality.urgency)
        # Self-model modulation: when surprise is trending up (chaotic world),
        # reduce exploration to exploit known-safe paths
        if self._self_model is not None:
            explore_prob *= (1.0 - self._self_model.vitals.surprise_momentum)
        if self._rng.random() < explore_prob:
            return int(self._rng.choice(action_space))

        # Choose the highest-scoring action
        best_idx = int(np.argmax(scores))
        return action_space[best_idx]

    def step_with_action(
        self,
        observation: Signal,
        energy_delta: float,
        action_taken: int | None,
    ) -> StepResult:
        """Process one observation + vitality update (active mode).

        This is the Phase 2 step function used in survival environments.
        In Phase 3, also applies maintenance cost from world_model.tick().
        """
        # Track vitality before changes
        vitality_before = self.vitality.energy

        # Apply energy delta from environment
        if energy_delta > 0:
            self.vitality.restore(energy_delta)
        elif energy_delta < 0:
            self.vitality.spend(abs(energy_delta))

        # Apply entropy (existence costs energy)
        self.vitality.tick()

        # Apply maintenance cost — thinking costs energy (Phase 3)
        maintenance_cost = self.world_model.tick()
        if maintenance_cost > 0:
            self.vitality.spend(maintenance_cost)

        vitality_after = self.vitality.energy
        actual_delta = vitality_after - vitality_before

        # Observe the world (learn patterns, associations, predictions)
        surprise = self.world_model.observe(observation)
        predicted_correctly = surprise == 0.0

        # Feed self-model with cognitive state from this observation
        if self._self_model is not None:
            pred = self.world_model.last_prediction
            pred_conf = pred[1] if pred is not None else None
            max_pats = self.world_model.memory.distinction.max_patterns or 30
            self._self_model.observe(
                surprise=surprise,
                pattern_count=self.pattern_count,
                max_patterns=max_pats,
                prediction_confidence=pred_conf,
            )

        # Update valence: associate current pattern with vitality change
        if self.world_model.current_pattern is not None:
            self.valence.update(
                self.world_model.current_pattern.pattern_id,
                actual_delta,
            )

        # Temporal credit assignment: retroactively adjust predecessors
        if self.world_model.current_pattern is not None:
            self._recent_pattern_ids.append(
                self.world_model.current_pattern.pattern_id,
            )
            if len(self._recent_pattern_ids) > self._retroactive_window:
                self._recent_pattern_ids = self._recent_pattern_ids[
                    -self._retroactive_window :
                ]

            # On bad outcome (high surprise + vitality loss), penalize predecessors
            if surprise >= 0.5 and actual_delta < -0.01 and len(self._recent_pattern_ids) > 1:
                predecessors = self._recent_pattern_ids[:-1]
                self.valence.adjust_retroactive(
                    predecessors, outcome_delta=actual_delta, strength=0.1,
                )
            # On good outcome (low surprise + vitality gain), boost predecessors (weaker)
            elif surprise < 0.2 and actual_delta > 0.01 and len(self._recent_pattern_ids) > 1:
                predecessors = self._recent_pattern_ids[:-1]
                self.valence.adjust_retroactive(
                    predecessors, outcome_delta=actual_delta, strength=0.05,
                )

        # Record action-outcome in world model
        if action_taken is not None:
            self.world_model.record_action_outcome(
                action_taken,
                self.world_model.current_pattern,
                actual_delta,
            )

        # Update salience weights (learn which dimensions predict outcomes)
        self.world_model.update_salience(actual_delta, action_taken)

        result = StepResult(
            observation=observation,
            surprise=surprise,
            predicted_correctly=predicted_correctly,
            tick=self._tick,
            action=action_taken,
            vitality=self.vitality.energy,
            vitality_delta=actual_delta,
        )
        self.history.append(result)
        self._tick += 1
        return result

    def run_survival_episode(
        self, env: SurvivalEnv, max_steps: int = 200,
    ) -> list[StepResult]:
        """Run an episode where the agent must survive.

        Returns when done, or when the agent dies (vitality = 0).
        """
        obs = env.reset()
        self.vitality = Vitality()  # Fresh energy each episode
        episode_results: list[StepResult] = []

        # First step: observe, no action yet
        result = self.step_with_action(obs, 0.0, None)
        episode_results.append(result)

        for _ in range(max_steps - 1):
            if not self.vitality.alive:
                break

            # Choose action based on internal state + learned model
            action = self.select_action(env.action_space)

            # Act and observe result
            obs, energy_delta, done = env.step(action)

            # Process result
            result = self.step_with_action(obs, energy_delta, action)
            episode_results.append(result)

            if done:
                break

        return episode_results

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def average_surprise(self) -> float:
        return self.world_model.average_surprise

    @property
    def pattern_count(self) -> int:
        return self.world_model.memory.pattern_count

    @property
    def association_count(self) -> int:
        return self.world_model.memory.association_count
