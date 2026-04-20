"""Tests for MinecraftEnv with mock bridge.

Tests the environment interface, energy delta computation, and death handling
without requiring a running Minecraft server.
"""

import pytest

from fpi.minecraft.env import MinecraftEnv, compute_energy_delta
from fpi.minecraft.actions import PHASE_1_ACTIONS, PHASE_2_ACTIONS


# ---------------------------------------------------------------------------
# Test compute_energy_delta
# ---------------------------------------------------------------------------

class TestEnergyDelta:
    def test_no_change(self):
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        delta = compute_energy_delta(prev, curr)
        # Only idle cost
        assert delta == pytest.approx(-0.003)

    def test_health_loss(self):
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {"health": 15.0, "food": 20.0, "xp_points": 0, "alive": True}
        delta = compute_energy_delta(prev, curr)
        # health_change = -5/20 = -0.25
        # delta = -0.25 * 0.5 + -0.25 * 0.3 - 0.003 = -0.125 - 0.075 - 0.003
        expected = -0.125 - 0.075 - 0.003
        assert delta == pytest.approx(expected)

    def test_health_gain(self):
        prev = {"health": 10.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {"health": 15.0, "food": 20.0, "xp_points": 0, "alive": True}
        delta = compute_energy_delta(prev, curr)
        # health_change = 5/20 = 0.25
        # No extra damage penalty (positive change)
        expected = 0.25 * 0.5 - 0.003
        assert delta == pytest.approx(expected)

    def test_food_loss(self):
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {"health": 20.0, "food": 15.0, "xp_points": 0, "alive": True}
        delta = compute_energy_delta(prev, curr)
        # food_change = -5/20 = -0.25
        expected = -0.25 * 0.1 - 0.003
        assert delta == pytest.approx(expected)

    def test_xp_gain(self):
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {"health": 20.0, "food": 20.0, "xp_points": 5, "alive": True}
        delta = compute_energy_delta(prev, curr)
        # xp_change = 5, reward = min(5 * 0.05, 0.3) = 0.25
        expected = 0.25 - 0.003
        assert delta == pytest.approx(expected)

    def test_xp_gain_capped(self):
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {"health": 20.0, "food": 20.0, "xp_points": 100, "alive": True}
        delta = compute_energy_delta(prev, curr)
        # xp_change = 100, reward = min(100 * 0.05, 0.3) = 0.3
        expected = 0.3 - 0.003
        assert delta == pytest.approx(expected)

    def test_death_is_catastrophic(self):
        prev = {"health": 5.0, "food": 10.0, "xp_points": 0, "alive": True}
        curr = {"health": 0.0, "food": 0.0, "xp_points": 0, "alive": False}
        delta = compute_energy_delta(prev, curr)
        assert delta == -1.0

    def test_damage_penalty_is_extra(self):
        """Damage should hurt MORE than health gain helps (asymmetric)."""
        prev_base = {"health": 15.0, "food": 20.0, "xp_points": 0, "alive": True}
        # Lose 5 health
        loss = compute_energy_delta(
            prev_base,
            {"health": 10.0, "food": 20.0, "xp_points": 0, "alive": True},
        )
        # Gain 5 health
        gain = compute_energy_delta(
            prev_base,
            {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True},
        )
        # Damage penalty makes loss magnitude > gain magnitude
        assert abs(loss) > abs(gain)


# ---------------------------------------------------------------------------
# Test MinecraftEnv interface
# ---------------------------------------------------------------------------

class TestMinecraftEnvInterface:
    def test_phase_1_action_space(self):
        env = MinecraftEnv(phase=1)
        assert env.action_space == PHASE_1_ACTIONS
        assert len(env.action_space) == 16  # 13 base + mine_block + fight + mine_ore

    def test_phase_2_action_space(self):
        env = MinecraftEnv(phase=2)
        assert env.action_space == PHASE_2_ACTIONS
        assert len(env.action_space) == 21  # 18 base + mine_block + fight + mine_ore

    def test_initial_death_count_is_zero(self):
        env = MinecraftEnv()
        assert env.death_count == 0

    def test_initial_step_count_is_zero(self):
        env = MinecraftEnv()
        assert env.step_count == 0


# ---------------------------------------------------------------------------
# Test reward shaping
# ---------------------------------------------------------------------------

class TestRewardShaping:
    def test_item_collected_bonus_initial(self):
        """First items collected get full bonus (no diminishing returns yet)."""
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {
            "health": 20.0, "food": 20.0, "xp_points": 0, "alive": True,
            "milestones": {"items_collected": 2, "blocks_broken": 0},
        }
        delta_off = compute_energy_delta(prev, curr, enable_reward_shaping=False)
        delta_on = compute_energy_delta(prev, curr, enable_reward_shaping=True,
                                         total_items=0)
        # Bonus: 2 items * 0.02 * 1.0 (no decay) = 0.04
        assert delta_on == pytest.approx(delta_off + 0.04)

    def test_item_bonus_diminishes(self):
        """After 20 lifetime items, bonus halves."""
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {
            "health": 20.0, "food": 20.0, "xp_points": 0, "alive": True,
            "milestones": {"items_collected": 1, "blocks_broken": 0},
        }
        delta_fresh = compute_energy_delta(prev, curr, enable_reward_shaping=True,
                                            total_items=0)
        delta_decayed = compute_energy_delta(prev, curr, enable_reward_shaping=True,
                                              total_items=20)
        # After 20 items, decay = 1/(1+20/20) = 0.5, so bonus is halved
        base = compute_energy_delta(prev, curr, enable_reward_shaping=False)
        assert delta_fresh == pytest.approx(base + 0.02)
        assert delta_decayed == pytest.approx(base + 0.01)

    def test_block_broken_bonus_initial(self):
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {
            "health": 20.0, "food": 20.0, "xp_points": 0, "alive": True,
            "milestones": {"items_collected": 0, "blocks_broken": 3},
        }
        delta_off = compute_energy_delta(prev, curr, enable_reward_shaping=False)
        delta_on = compute_energy_delta(prev, curr, enable_reward_shaping=True,
                                         total_blocks=0)
        # Bonus: 3 blocks * 0.03 * 1.0 = 0.09
        assert delta_on == pytest.approx(delta_off + 0.09)

    def test_block_bonus_diminishes(self):
        """After 15 lifetime blocks, bonus halves."""
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {
            "health": 20.0, "food": 20.0, "xp_points": 0, "alive": True,
            "milestones": {"items_collected": 0, "blocks_broken": 1},
        }
        delta_fresh = compute_energy_delta(prev, curr, enable_reward_shaping=True,
                                            total_blocks=0)
        delta_decayed = compute_energy_delta(prev, curr, enable_reward_shaping=True,
                                              total_blocks=15)
        base = compute_energy_delta(prev, curr, enable_reward_shaping=False)
        assert delta_fresh == pytest.approx(base + 0.03)
        assert delta_decayed == pytest.approx(base + 0.015)

    def test_no_milestones_no_bonus(self):
        prev = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {"health": 20.0, "food": 20.0, "xp_points": 0, "alive": True}
        delta_off = compute_energy_delta(prev, curr, enable_reward_shaping=False)
        delta_on = compute_energy_delta(prev, curr, enable_reward_shaping=True)
        assert delta_off == delta_on

    def test_death_overrides_milestones(self):
        prev = {"health": 5.0, "food": 20.0, "xp_points": 0, "alive": True}
        curr = {
            "health": 0.0, "food": 0.0, "xp_points": 0, "alive": False,
            "milestones": {"items_collected": 10, "blocks_broken": 10},
        }
        delta = compute_energy_delta(prev, curr, enable_reward_shaping=True)
        assert delta == -1.0


# ---------------------------------------------------------------------------
# Test mine_block action in action space
# ---------------------------------------------------------------------------

class TestMacroActions:
    def test_mine_block_in_phase_1(self):
        from fpi.minecraft.actions import MINE_BLOCK
        assert MINE_BLOCK in PHASE_1_ACTIONS

    def test_mine_block_in_phase_2(self):
        from fpi.minecraft.actions import MINE_BLOCK
        assert MINE_BLOCK in PHASE_2_ACTIONS

    def test_mine_block_id(self):
        from fpi.minecraft.actions import MINE_BLOCK
        assert MINE_BLOCK == 18

    def test_fight_mob_in_both_phases(self):
        from fpi.minecraft.actions import FIGHT_MOB
        assert FIGHT_MOB in PHASE_1_ACTIONS
        assert FIGHT_MOB in PHASE_2_ACTIONS
        assert FIGHT_MOB == 19

    def test_mine_ore_in_both_phases(self):
        from fpi.minecraft.actions import MINE_ORE
        assert MINE_ORE in PHASE_1_ACTIONS
        assert MINE_ORE in PHASE_2_ACTIONS
        assert MINE_ORE == 20

    def test_all_actions_have_names(self):
        from fpi.minecraft.actions import ACTION_NAMES
        for action_id in PHASE_2_ACTIONS:
            assert action_id in ACTION_NAMES, f"Action {action_id} has no name"


# ---------------------------------------------------------------------------
# Test hardcoded Minecraft knowledge
# ---------------------------------------------------------------------------

class TestMinecraftKnowledge:
    """Test that reward signals correctly encode Minecraft survival knowledge."""

    def _base(self, **overrides):
        state = {
            "health": 20.0, "food": 20.0, "xp_points": 0,
            "alive": True, "time_of_day": 6000, "light_level": 15,
            "is_in_water": False, "entities": {},
            "milestones": {"items_collected": 0, "blocks_broken": 0, "mobs_killed": {}},
        }
        state.update(overrides)
        return state

    def test_nighttime_is_penalized(self):
        prev = self._base()
        day = self._base(time_of_day=6000)
        night = self._base(time_of_day=18000)
        delta_day = compute_energy_delta(prev, day, enable_reward_shaping=True)
        delta_night = compute_energy_delta(prev, night, enable_reward_shaping=True)
        assert delta_night < delta_day

    def test_low_light_is_penalized(self):
        prev = self._base()
        bright = self._base(light_level=15)
        dark = self._base(light_level=3)
        delta_bright = compute_energy_delta(prev, bright, enable_reward_shaping=True)
        delta_dark = compute_energy_delta(prev, dark, enable_reward_shaping=True)
        assert delta_dark < delta_bright

    def test_water_is_penalized(self):
        prev = self._base()
        dry = self._base(is_in_water=False)
        wet = self._base(is_in_water=True)
        delta_dry = compute_energy_delta(prev, dry, enable_reward_shaping=True)
        delta_wet = compute_energy_delta(prev, wet, enable_reward_shaping=True)
        assert delta_wet < delta_dry

    def test_killing_cow_better_than_creeper(self):
        """Food animals are more worth killing than dangerous mobs."""
        prev = self._base()
        killed_cow = self._base(milestones={
            "items_collected": 0, "blocks_broken": 0,
            "mobs_killed": {"cow": 1},
        })
        killed_creeper = self._base(milestones={
            "items_collected": 0, "blocks_broken": 0,
            "mobs_killed": {"creeper": 1},
        })
        delta_cow = compute_energy_delta(prev, killed_cow, enable_reward_shaping=True)
        delta_creeper = compute_energy_delta(prev, killed_creeper, enable_reward_shaping=True)
        assert delta_cow > delta_creeper

    def test_killing_zombie_gives_reward(self):
        prev = self._base()
        killed = self._base(milestones={
            "items_collected": 0, "blocks_broken": 0,
            "mobs_killed": {"zombie": 1},
        })
        delta_base = compute_energy_delta(prev, self._base(), enable_reward_shaping=True)
        delta_kill = compute_energy_delta(prev, killed, enable_reward_shaping=True)
        assert delta_kill > delta_base

    def test_creeper_proximity_penalized(self):
        prev = self._base()
        no_mob = self._base()
        creeper_near = self._base(entities={
            "hostile": {"name": "creeper", "distance": 5.0},
        })
        delta_safe = compute_energy_delta(prev, no_mob, enable_reward_shaping=True)
        delta_danger = compute_energy_delta(prev, creeper_near, enable_reward_shaping=True)
        assert delta_danger < delta_safe

    def test_zombie_proximity_not_penalized(self):
        """Zombies are worth fighting, not fleeing from."""
        prev = self._base()
        no_mob = self._base()
        zombie_near = self._base(entities={
            "hostile": {"name": "zombie", "distance": 5.0},
        })
        delta_safe = compute_energy_delta(prev, no_mob, enable_reward_shaping=True)
        delta_zombie = compute_energy_delta(prev, zombie_near, enable_reward_shaping=True)
        # Zombie is NOT in DANGEROUS_MOB_PENALTIES, so no proximity penalty
        assert delta_zombie == delta_safe

    def test_eating_rewarded_more_than_hunger_hurts(self):
        """Food gain (eating) should be rewarded more than food loss hurts."""
        base = self._base(food=15.0)
        ate = self._base(food=20.0)
        hungry = self._base(food=10.0)
        delta_eat = compute_energy_delta(base, ate)
        delta_starve = compute_energy_delta(base, hungry)
        # Eating: food_change = 5/20 = 0.25, weight 0.2 → 0.05
        # Starving: food_change = -5/20 = -0.25, weight 0.1 → -0.025
        # So |eating reward| > |hunger penalty|
        eat_bonus = delta_eat - (-0.003)  # Remove idle cost
        starve_penalty = abs(delta_starve - (-0.003))
        assert eat_bonus > starve_penalty

    def test_dangerous_mob_penalty_scales_with_distance(self):
        """Closer dangerous mobs should be penalized more."""
        prev = self._base()
        far = self._base(entities={"hostile": {"name": "creeper", "distance": 14.0}})
        close = self._base(entities={"hostile": {"name": "creeper", "distance": 3.0}})
        delta_far = compute_energy_delta(prev, far, enable_reward_shaping=True)
        delta_close = compute_energy_delta(prev, close, enable_reward_shaping=True)
        assert delta_close < delta_far

    def test_no_knowledge_without_reward_shaping(self):
        """Environmental penalties only apply with reward_shaping enabled."""
        prev = self._base()
        night_water = self._base(time_of_day=18000, is_in_water=True, light_level=3)
        delta_off = compute_energy_delta(prev, night_water, enable_reward_shaping=False)
        delta_on = compute_energy_delta(prev, night_water, enable_reward_shaping=True)
        assert delta_on < delta_off
