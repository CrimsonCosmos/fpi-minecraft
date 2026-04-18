"""Pattern & Distinction — recognizing structure in the signal stream.

A Pattern is a recognized regularity: a centroid vector that summarizes a
cluster of similar signals. Distinction is the machinery that maps new signals
to existing patterns (or decides they're novel).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .signal import Signal


@dataclass(slots=True, eq=False)
class Pattern:
    """A recognized regularity in the signal stream.

    The centroid is a running average of all signals that matched this pattern.
    exposure_count tracks how many times this pattern has been activated —
    more-exposed patterns are more stable and harder to shift.

    In Phase 3, patterns compete for survival: each has a last_activated tick
    and a fitness score. Under capacity pressure, the least-fit patterns are
    evicted — Neural Darwinism at the pattern level.

    Attributes:
        centroid: The representative vector for this pattern.
        pattern_id: Unique identifier.
        exposure_count: How many signals have contributed to this centroid.
        last_activated: Tick when this pattern was last matched.
    """

    centroid: NDArray[np.float64]
    pattern_id: int
    exposure_count: int = 0
    last_activated: int = 0

    @property
    def dim(self) -> int:
        return len(self.centroid)

    def similarity(self, signal: Signal) -> float:
        """Cosine similarity between this pattern's centroid and a signal."""
        norm_c = np.linalg.norm(self.centroid)
        norm_s = np.linalg.norm(signal.data)
        if norm_c == 0.0 or norm_s == 0.0:
            return 0.0
        return float(np.dot(self.centroid, signal.data) / (norm_c * norm_s))

    def fitness(self, current_tick: int) -> float:
        """How valuable is this pattern? Used for eviction decisions.

        Fitness = exposure_count * recency. Patterns that are both frequently
        used and recently active survive. Unused or stale patterns die.
        """
        age = max(1, current_tick - self.last_activated)
        recency = 1.0 / age
        return self.exposure_count * recency

    def update_centroid(self, signal: Signal, learning_rate: float | None = None, tick: int = 0) -> None:
        """Shift the centroid toward a matching signal.

        If no explicit learning_rate is given, we use 1/(exposure_count+1)
        so early signals have a large effect and the centroid stabilizes
        over time.
        """
        if learning_rate is None:
            learning_rate = 1.0 / (self.exposure_count + 1)
        self.centroid = self.centroid + learning_rate * (signal.data - self.centroid)
        self.exposure_count += 1
        self.last_activated = tick


@dataclass(slots=True)
class Distinction:
    """The machinery of categorization — mapping signals to patterns.

    Distinction maintains a set of known patterns and, given a new signal,
    either matches it to an existing pattern or creates a new one.

    In Phase 3, Distinction has a capacity limit. When full, the least-fit
    pattern is evicted to make room — Neural Darwinism. The brain can't
    remember everything; useful patterns survive, useless ones die.

    Attributes:
        patterns: All known patterns.
        similarity_threshold: Minimum cosine similarity to count as a match.
        max_patterns: Capacity limit (None = unlimited, backward compatible).
        _next_id: Counter for assigning pattern IDs.
        _current_tick: Internal clock for fitness calculation.
        _last_evicted: Pattern ID of most recently evicted pattern (for cascade cleanup).
    """

    patterns: list[Pattern] = field(default_factory=list)
    similarity_threshold: float = 0.8
    max_patterns: int | None = None
    _next_id: int = 0
    _current_tick: int = 0
    _last_evicted: int | None = None

    def advance_tick(self) -> None:
        """Advance the internal clock."""
        self._current_tick += 1

    def distinguish(self, signal: Signal) -> tuple[Pattern, float]:
        """Map a signal to its best-matching pattern, or create a new one.

        Returns:
            (matched_pattern, similarity_score).
            If a new pattern was created, similarity is 1.0 (exact match to itself).
        """
        self._last_evicted = None  # Reset per call

        if not self.patterns:
            return self._create_pattern(signal), 1.0

        best_pattern = self.patterns[0]
        best_sim = best_pattern.similarity(signal)
        for p in self.patterns[1:]:
            sim = p.similarity(signal)
            if sim > best_sim:
                best_sim = sim
                best_pattern = p

        if best_sim >= self.similarity_threshold:
            best_pattern.update_centroid(signal, tick=self._current_tick)
            return best_pattern, best_sim

        return self._create_pattern(signal), 1.0

    def find_closest(self, signal: Signal) -> tuple[Pattern, float] | None:
        """Find the closest pattern without creating or updating anything."""
        if not self.patterns:
            return None
        best_pattern = self.patterns[0]
        best_sim = best_pattern.similarity(signal)
        for p in self.patterns[1:]:
            sim = p.similarity(signal)
            if sim > best_sim:
                best_sim = sim
                best_pattern = p
        return best_pattern, best_sim

    def _evict_weakest(self) -> int:
        """Evict the least-fit pattern. Returns the evicted pattern_id."""
        weakest = min(self.patterns, key=lambda p: p.fitness(self._current_tick))
        evicted_id = weakest.pattern_id
        self.patterns.remove(weakest)
        return evicted_id

    def _create_pattern(self, signal: Signal) -> Pattern:
        # Evict if at capacity
        if self.max_patterns is not None and len(self.patterns) >= self.max_patterns:
            self._last_evicted = self._evict_weakest()

        pid = self._next_id
        self._next_id += 1
        pattern = Pattern(
            centroid=signal.data.copy(), pattern_id=pid,
            exposure_count=1, last_activated=self._current_tick,
        )
        self.patterns.append(pattern)
        return pattern
