"""MinecraftEnv — Minecraft environment for FPI agents.

Implements the standard Environment interface so that the Agent can
interact with Minecraft using the same step_with_action() loop used
for SurvivalEnv. Communication with the Minecraft game happens
through a Mineflayer bot accessed via TCP bridge.

The environment is continuous — there are no fixed-length episodes.
On death, the bot auto-respawns and the agent's vitality is reset
externally (see runner.py), but learned knowledge persists.

Hardcoded Minecraft knowledge in the reward signal:
- Night (time 13000-23000) is dangerous: hostile mobs spawn outdoors
- Low light (<7) is dangerous: mobs can spawn in dark areas
- Water is dangerous: drowning risk, drowned mobs
- Food animals (cow, pig, sheep, chicken) are the best mobs to kill:
  they drop meat which can be eaten to restore hunger
- Standard hostiles (zombie, skeleton, spider) are worth killing for XP
- Dangerous hostiles (creeper, enderman, witch) are not worth the risk
- Eating (food level increase) is important for survival
"""

from __future__ import annotations

from ..env.base import Environment
from ..primitives.signal import Signal
from .actions import PHASE_1_ACTIONS, PHASE_2_ACTIONS
from .bridge import MinecraftBridge
from .encoder import MinecraftStateEncoder

# ---- Hardcoded Minecraft knowledge ----

# Mob kill rewards by type. Higher = more worth killing.
# Tier 1: Food animals — best targets (drop meat + XP, low danger)
# Tier 2: Standard hostiles — worth killing (XP, manageable danger)
# Tier 3: Dangerous hostiles — not worth the risk (low reward)
MOB_KILL_REWARDS: dict[str, float] = {
    # Tier 1: food animals
    "cow": 0.08, "pig": 0.08, "sheep": 0.06, "chicken": 0.05,
    "rabbit": 0.04, "mooshroom": 0.08,
    # Tier 2: standard hostiles
    "zombie": 0.04, "skeleton": 0.04, "spider": 0.03,
    "drowned": 0.03, "husk": 0.04, "stray": 0.04,
    "cave_spider": 0.03, "slime": 0.02, "silverfish": 0.02,
    "magma_cube": 0.02,
    # Tier 3: dangerous — not worth fighting
    "creeper": 0.01, "enderman": 0.01, "witch": 0.01,
    "phantom": 0.01, "pillager": 0.01, "vindicator": 0.01,
    "evoker": 0.005, "ravager": 0.0, "warden": 0.0,
    "piglin_brute": 0.0,
}

# Mobs that are dangerous to be near. Penalty per step when within range.
DANGEROUS_MOB_PENALTIES: dict[str, float] = {
    "creeper": 0.015,    # Explodes — run away immediately
    "warden": 0.02,      # Near-instant death
    "witch": 0.008,      # Splash potions from range
    "enderman": 0.005,   # Teleports, hard to fight
    "phantom": 0.006,    # Fast, hard to hit
    "evoker": 0.008,     # Summons vexes
    "ravager": 0.01,     # Extremely strong
    "piglin_brute": 0.01,
}


def compute_energy_delta(
    prev: dict,
    curr: dict,
    enable_reward_shaping: bool = False,
    total_items: int = 0,
    total_blocks: int = 0,
) -> float:
    """Compute FPI energy_delta from consecutive Minecraft states.

    Encodes hardcoded Minecraft survival knowledge into the reward signal
    so the agent learns the right associations naturally.

    Args:
        prev: Previous game state dict.
        curr: Current game state dict.
        enable_reward_shaping: If True, add milestone bonuses and world
            knowledge penalties/rewards.
        total_items: Lifetime items collected (for diminishing returns).
        total_blocks: Lifetime blocks broken (for diminishing returns).

    Returns:
        Energy delta in roughly [-1.0, +0.5] range.
    """
    # Death overrides everything
    if not curr.get("alive", True):
        return -1.0

    delta = 0.0

    # ---- Core survival signals ----

    # Health change: scaled to ~[-0.5, +0.5]
    health_change = (curr.get("health", 20.0) - prev.get("health", 20.0)) / 20.0
    delta += health_change * 0.5

    # Extra damage penalty: damage feels 80% worse
    if health_change < 0:
        delta += health_change * 0.3

    # Food change: asymmetric — eating is rewarded more than hunger hurts.
    # This teaches the agent that eating is important for survival.
    food_change = (curr.get("food", 20.0) - prev.get("food", 20.0)) / 20.0
    if food_change > 0:
        delta += food_change * 0.2  # Eating is good
    else:
        delta += food_change * 0.1  # Hunger depletion is less urgent

    # XP gained: positive reward, capped per tick
    xp_change = curr.get("xp_points", 0) - prev.get("xp_points", 0)
    if xp_change > 0:
        delta += min(xp_change * 0.05, 0.3)

    if enable_reward_shaping:
        # ---- Environmental danger knowledge ----

        # Nighttime is dangerous: hostile mobs spawn between 13000-23000 ticks
        time_of_day = curr.get("time_of_day", 6000)
        is_night = 13000 < time_of_day < 23000
        if is_night:
            delta -= 0.005

        # Low light is dangerous: mobs can spawn at light level < 7
        light_level = curr.get("light_level", 15)
        if light_level < 7:
            delta -= 0.003

        # Being in water is risky: drowning, drowned mobs
        if curr.get("is_in_water", False):
            delta -= 0.004

        # ---- Mob proximity danger ----

        entities = curr.get("entities", {})
        hostile = entities.get("hostile")
        if hostile:
            mob_name = hostile.get("name", "")
            mob_dist = hostile.get("distance", 32.0)
            penalty = DANGEROUS_MOB_PENALTIES.get(mob_name, 0.0)
            if penalty > 0 and mob_dist < 16.0:
                # Penalty scales inversely with distance: closer = worse
                proximity = 1.0 - (mob_dist / 16.0)
                delta -= penalty * proximity

        # ---- Mob kill rewards by type ----

        milestones = curr.get("milestones", {})
        mobs_killed = milestones.get("mobs_killed", {})
        for mob_name, count in mobs_killed.items():
            reward = MOB_KILL_REWARDS.get(mob_name, 0.02)
            delta += reward * count

        # ---- Milestone bonuses with diminishing returns ----

        items = milestones.get("items_collected", 0)
        blocks = milestones.get("blocks_broken", 0)
        if items > 0:
            item_decay = 1.0 / (1.0 + total_items / 20.0)
            delta += items * 0.02 * item_decay
        if blocks > 0:
            block_decay = 1.0 / (1.0 + total_blocks / 15.0)
            delta += blocks * 0.03 * block_decay

    # Idle cost: small penalty to incentivize action
    delta -= 0.003

    return delta


class MinecraftEnv(Environment):
    """Minecraft environment accessed through Mineflayer bridge.

    Implements the standard Environment interface:
    - reset(): connect to bot, return initial observation
    - step(action): execute action, return (observation, energy_delta, done)
    - action_space: available discrete actions

    Args:
        host: Mineflayer bridge host.
        port: Mineflayer bridge port.
        phase: 1 = movement only (13 actions), 2 = full (18 actions).
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 3001,
        phase: int = 1,
        enable_reward_shaping: bool = False,
        curiosity_scale: float = 0.0,
    ) -> None:
        self._bridge = MinecraftBridge(host=host, port=port)
        self._encoder = MinecraftStateEncoder()
        self._phase = phase
        self._enable_reward_shaping = enable_reward_shaping
        self._curiosity_scale = curiosity_scale
        self._last_surprise: float = 0.0
        self._prev_state: dict | None = None
        self._step_count: int = 0
        self._death_count: int = 0
        self._total_xp: int = 0
        # Diminishing returns for milestone rewards
        self._total_items_collected: int = 0
        self._total_blocks_broken: int = 0

    @property
    def action_space(self) -> list[int]:
        """Available discrete actions."""
        if self._phase >= 2:
            return PHASE_2_ACTIONS
        return PHASE_1_ACTIONS

    @property
    def death_count(self) -> int:
        return self._death_count

    @property
    def step_count(self) -> int:
        return self._step_count

    def reset(self) -> Signal:
        """Connect to the Mineflayer bot and return the initial observation."""
        self._bridge.connect()
        state = self._bridge.get_state()
        self._prev_state = state
        self._step_count = 0
        self._total_xp = state.get("xp_points", 0)
        return self._encoder.encode(state, timestamp=0)

    def step(self, action: int | None = None) -> tuple[Signal, float, bool]:
        """Execute an action and return the resulting observation.

        Args:
            action: Discrete action index from action_space.

        Returns:
            (observation, energy_delta, done). Done is always False — Minecraft
            is continuous. On death, energy_delta is -1.0 and the bot is
            respawned automatically.
        """
        if action is not None:
            state = self._bridge.send_action(action)
        else:
            state = self._bridge.get_state()

        self._step_count += 1

        # Track milestone totals for diminishing returns
        milestones = state.get("milestones", {})
        new_items = milestones.get("items_collected", 0)
        new_blocks = milestones.get("blocks_broken", 0)

        # Compute energy delta from state change
        energy_delta = compute_energy_delta(
            self._prev_state, state,
            enable_reward_shaping=self._enable_reward_shaping,
            total_items=self._total_items_collected,
            total_blocks=self._total_blocks_broken,
        )

        # Update lifetime counters after computing delta
        self._total_items_collected += new_items
        self._total_blocks_broken += new_blocks

        # Intrinsic curiosity reward: only for genuinely surprising states.
        # Threshold of 0.3 filters out trivial yaw/position changes.
        # Bonus is capped at 0.05 so it can never outweigh health/XP signals.
        if self._curiosity_scale > 0.0 and self._last_surprise > 0.3:
            curiosity_bonus = min(
                (self._last_surprise - 0.3) * self._curiosity_scale, 0.05,
            )
            energy_delta += curiosity_bonus

        # Track XP
        xp_now = state.get("xp_points", 0)
        if xp_now > self._total_xp:
            self._total_xp = xp_now

        # Handle death: respawn the bot
        if not state.get("alive", True):
            self._death_count += 1
            # Respawn and get fresh state
            state = self._bridge.respawn()

        self._prev_state = state
        observation = self._encoder.encode(state, timestamp=self._step_count)

        # Never done — Minecraft is continuous
        return observation, energy_delta, False

    def report_surprise(self, surprise: float) -> None:
        """Feed the agent's surprise from the last step for curiosity reward."""
        self._last_surprise = surprise

    def setup_curriculum(self) -> None:
        """Send curriculum setup command to build a training pen."""
        self._bridge.setup_curriculum()

    def close(self) -> None:
        """Disconnect from the Mineflayer bot."""
        self._bridge.close()
