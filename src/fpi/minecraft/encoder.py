"""Minecraft state encoder — game state dict to 64-dim Signal.

Encodes Minecraft game state using Gaussian basis functions, the same
technique used by SurvivalEnv (position encoding) and SocialGridEnv
(vitality/surprise/direction encoding). This ensures cosine similarity
produces meaningful distances: similar game states have high similarity,
different states have low similarity.

Signal layout (64 dimensions):

  Slice    Dims  What                    Encoding
  [0:4]      4   Health                  Gaussian bases over [0, 20]
  [4:8]      4   Food / hunger           Gaussian bases over [0, 20]
  [8:12]     4   Combined urgency        1-(health+food)/40, Gaussian over [0,1]
  [12:16]    4   Time of day             Gaussian bases over [0, 24000]
  [16:20]    4   Light level             Gaussian bases over [0, 15]
  [20:28]    8   Block composition       8 category ratios, L2-normalized
  [28:36]    8   Nearest hostile entity   4 distance + 4 type bases
  [36:44]    8   Nearest passive entity   4 distance + 4 type bases
  [44:48]    4   Situational flags       on_ground, in_water, raining, altitude
  [48:52]    4   Inventory fullness      Gaussian bases over [0, 36]
  [52:56]    4   Inventory flags         has_weapon, has_food, has_tool, has_wood
  [56:60]    4   XP level                Gaussian bases over [0, 30]
  [60:64]    4   Movement / orientation  yaw quadrant + pitch sign
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ..primitives.signal import Signal


# Block category order matching bot.js scanNearbyBlocks output
BLOCK_CATEGORIES = ("air", "stone", "dirt", "wood", "water", "ore", "danger", "other")

# Hostile entity type indices (matching bot.js HOSTILE_TYPE_MAP)
HOSTILE_TYPES = {"zombie": 0, "skeleton": 1, "spider": 2, "creeper": 3}

# Passive entity type indices (matching bot.js PASSIVE_TYPE_MAP)
PASSIVE_TYPES = {"cow": 0, "pig": 1, "sheep": 2, "chicken": 3}


class MinecraftStateEncoder:
    """Encodes Minecraft game state into a 64-dimensional Signal.

    Uses Gaussian basis encoding throughout, following the pattern
    established by SurvivalEnv and SocialGridEnv.
    """

    SIGNAL_DIM = 64

    # Modality slices for attention gating and salience learning.
    MODALITY_SLICES: list[tuple[int, int]] = [
        (0, 12),   # body: health + food + urgency
        (12, 20),  # environment: time + light
        (20, 28),  # terrain: block composition
        (28, 44),  # entities: hostile + passive
        (44, 56),  # inventory + situation
        (56, 64),  # xp + movement
    ]

    def __init__(self) -> None:
        # Health: 4 bases over [0, 20]
        self._health_centers = np.linspace(0.0, 20.0, 4)
        self._health_sigma = 3.0

        # Food: 4 bases over [0, 20]
        self._food_centers = np.linspace(0.0, 20.0, 4)
        self._food_sigma = 3.0

        # Urgency: 4 bases over [0, 1]
        self._urgency_centers = np.linspace(0.0, 1.0, 4)
        self._urgency_sigma = 0.2

        # Time of day: 4 bases over [0, 24000]
        self._time_centers = np.linspace(0.0, 24000.0, 4)
        self._time_sigma = 4000.0

        # Light level: 4 bases over [0, 15]
        self._light_centers = np.linspace(0.0, 15.0, 4)
        self._light_sigma = 2.5

        # Entity distance: 4 bases over [0, 32]
        self._entity_dist_centers = np.linspace(0.0, 32.0, 4)
        self._entity_dist_sigma = 5.0

        # Inventory fullness: 4 bases over [0, 36]
        self._inv_centers = np.linspace(0.0, 36.0, 4)
        self._inv_sigma = 6.0

        # XP level: 4 bases over [0, 30]
        self._xp_centers = np.linspace(0.0, 30.0, 4)
        self._xp_sigma = 5.0

        # Yaw quadrant: 4 bases over [0, 3] (N=0, E=1, S=2, W=3)
        self._yaw_centers = np.linspace(0.0, 3.0, 4)
        self._yaw_sigma = 0.5

    def encode(self, state: dict, timestamp: int = 0) -> Signal:
        """Encode a Minecraft game state dict into a 64-dim Signal.

        Args:
            state: Game state dict from the Mineflayer bridge. Expected keys:
                health, food, time_of_day, light_level, block_composition,
                entities, inventory, on_ground, is_in_water, is_raining,
                altitude, xp_level, yaw, pitch, alive.
            timestamp: Discrete tick number.

        Returns:
            Signal with 64-dim float64 data array, modality "minecraft".
        """
        data = np.zeros(self.SIGNAL_DIM, dtype=np.float64)

        # [0:4] Health
        health = float(state.get("health", 20.0))
        data[0:4] = self._gaussian(health, self._health_centers, self._health_sigma)

        # [4:8] Food
        food = float(state.get("food", 20.0))
        data[4:8] = self._gaussian(food, self._food_centers, self._food_sigma)

        # [8:12] Combined urgency: 1 - (health + food) / 40
        urgency = 1.0 - (health + food) / 40.0
        urgency = max(0.0, min(1.0, urgency))
        data[8:12] = self._gaussian(urgency, self._urgency_centers, self._urgency_sigma)

        # [12:16] Time of day
        time_of_day = float(state.get("time_of_day", 6000))
        data[12:16] = self._gaussian(time_of_day, self._time_centers, self._time_sigma)

        # [16:20] Light level
        light = float(state.get("light_level", 15))
        data[16:20] = self._gaussian(light, self._light_centers, self._light_sigma)

        # [20:28] Block composition (8 category ratios, L2-normalized)
        block_comp = state.get("block_composition", {})
        block_vec = np.array(
            [float(block_comp.get(cat, 0.0)) for cat in BLOCK_CATEGORIES],
            dtype=np.float64,
        )
        norm = np.linalg.norm(block_vec)
        if norm > 0:
            block_vec /= norm
        data[20:28] = block_vec

        # [28:36] Nearest hostile entity
        entities = state.get("entities", {})
        hostile = entities.get("hostile")
        data[28:36] = self._encode_entity(hostile, HOSTILE_TYPES)

        # [36:44] Nearest passive entity
        passive = entities.get("passive")
        data[36:44] = self._encode_entity(passive, PASSIVE_TYPES)

        # [44:48] Situational flags
        data[44] = 1.0 if state.get("on_ground", True) else 0.0
        data[45] = 1.0 if state.get("is_in_water", False) else 0.0
        data[46] = 1.0 if state.get("is_raining", False) else 0.0
        # Altitude band: normalize to [0, 1] range (y=0 to y=320)
        altitude = float(state.get("altitude", 64.0))
        data[47] = max(0.0, min(1.0, altitude / 320.0))

        # [48:52] Inventory fullness
        inv = state.get("inventory", {})
        slots_used = float(inv.get("slots_used", 0))
        data[48:52] = self._gaussian(slots_used, self._inv_centers, self._inv_sigma)

        # [52:56] Inventory flags
        data[52] = 1.0 if inv.get("has_weapon", False) else 0.0
        data[53] = 1.0 if inv.get("has_food", False) else 0.0
        data[54] = 1.0 if inv.get("has_tool", False) else 0.0
        data[55] = 1.0 if inv.get("has_wood", False) else 0.0

        # [56:60] XP level
        xp_level = float(state.get("xp_level", 0))
        data[56:60] = self._gaussian(xp_level, self._xp_centers, self._xp_sigma)

        # [60:64] Movement / orientation
        yaw = float(state.get("yaw", 0.0))
        pitch = float(state.get("pitch", 0.0))
        data[60:64] = self._encode_orientation(yaw, pitch)

        # L2-normalize each modality slice independently.
        # This ensures no single modality dominates cosine similarity.
        # Without this, constant dimensions (health=20, food=20, empty
        # inventory) produce identical high-magnitude activations that
        # overwhelm the few varying dimensions (yaw, block composition).
        for start, end in self.MODALITY_SLICES:
            slc = data[start:end]
            norm = np.linalg.norm(slc)
            if norm > 0:
                data[start:end] = slc / norm

        return Signal(data=data, timestamp=timestamp, modality="minecraft")

    def _gaussian(
        self,
        value: float,
        centers: NDArray[np.float64],
        sigma: float,
    ) -> NDArray[np.float64]:
        """Gaussian basis encoding of a scalar value.

        Same function used in SurvivalEnv._make_observation and
        SocialGridEnv._encode_gaussian.
        """
        return np.exp(-((value - centers) ** 2) / (2 * sigma**2))

    def _encode_entity(
        self,
        entity: dict | None,
        type_map: dict[str, int],
    ) -> NDArray[np.float64]:
        """Encode nearest entity as 8 dims: 4 distance bases + 4 type bases.

        If no entity is present, returns zeros (distinct "alone" pattern).
        """
        result = np.zeros(8, dtype=np.float64)
        if entity is None:
            return result

        # Distance: 4 Gaussian bases over [0, 32]
        dist = float(entity.get("distance", 32.0))
        result[0:4] = self._gaussian(dist, self._entity_dist_centers, self._entity_dist_sigma)

        # Type: one-hot-ish encoding over 4 types
        name = entity.get("name", "")
        type_idx = type_map.get(name, -1)
        if type_idx < 0:
            # Unknown type: hash to index
            type_idx = abs(hash(name)) % 4
        result[4 + type_idx] = 1.0

        return result

    def _encode_orientation(self, yaw: float, pitch: float) -> NDArray[np.float64]:
        """Encode yaw/pitch as 4 dims.

        Yaw is converted to a quadrant index (N=0, E=1, S=2, W=3) and
        encoded with Gaussian bases. Pitch sign indicates up/level/down
        as a continuous value.
        """
        result = np.zeros(4, dtype=np.float64)

        # Yaw to quadrant: normalize to [0, 2*pi), then to [0, 4)
        yaw_norm = yaw % (2 * math.pi)
        quadrant = (yaw_norm / (2 * math.pi)) * 4.0
        result[0:3] = self._gaussian(quadrant, self._yaw_centers[:3], self._yaw_sigma)

        # Pitch: normalize from [-pi/2, pi/2] to [0, 1]
        # 0 = looking straight up, 0.5 = level, 1.0 = looking down
        pitch_norm = (pitch + math.pi / 2) / math.pi
        pitch_norm = max(0.0, min(1.0, pitch_norm))
        result[3] = pitch_norm

        return result
