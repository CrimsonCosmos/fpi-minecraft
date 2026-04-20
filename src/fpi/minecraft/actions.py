"""Discrete action space for Minecraft.

Each action maps to a Mineflayer control command. Actions are executed
for a fixed number of game ticks (default 4 = 200ms at 20 ticks/sec).

Phase 1 (13 actions): Movement, looking, attacking, idle.
Phase 2 (18 actions): Adds item use, hotbar cycling, basic crafting.
"""

# Phase 1: Movement + Look + Attack + Idle
MOVE_FORWARD = 0
MOVE_BACKWARD = 1
STRAFE_LEFT = 2
STRAFE_RIGHT = 3
JUMP = 4
FORWARD_JUMP = 5
SPRINT_FORWARD = 6
LOOK_LEFT = 7
LOOK_RIGHT = 8
LOOK_UP = 9
LOOK_DOWN = 10
ATTACK = 11
IDLE = 12

# Phase 2: Inventory + Crafting
USE_ITEM = 13
HOTBAR_NEXT = 14
HOTBAR_PREV = 15
CRAFT_PLANKS = 16
CRAFT_TOOL = 17

# Macro-actions: high-level behaviors the agent can invoke
MINE_BLOCK = 18   # Mine block directly in front
FIGHT_MOB = 19    # Approach + attack nearest mob (aimbot)
MINE_ORE = 20     # Find and mine nearest visible ore block

PHASE_1_ACTIONS: list[int] = list(range(13)) + [MINE_BLOCK, FIGHT_MOB, MINE_ORE]
PHASE_2_ACTIONS: list[int] = list(range(21))

ACTION_NAMES: dict[int, str] = {
    MOVE_FORWARD: "forward",
    MOVE_BACKWARD: "backward",
    STRAFE_LEFT: "strafe_left",
    STRAFE_RIGHT: "strafe_right",
    JUMP: "jump",
    FORWARD_JUMP: "forward_jump",
    SPRINT_FORWARD: "sprint_forward",
    LOOK_LEFT: "look_left",
    LOOK_RIGHT: "look_right",
    LOOK_UP: "look_up",
    LOOK_DOWN: "look_down",
    ATTACK: "attack",
    IDLE: "idle",
    USE_ITEM: "use_item",
    HOTBAR_NEXT: "hotbar_next",
    HOTBAR_PREV: "hotbar_prev",
    CRAFT_PLANKS: "craft_planks",
    CRAFT_TOOL: "craft_tool",
    MINE_BLOCK: "mine_block",
    FIGHT_MOB: "fight_mob",
    MINE_ORE: "mine_ore",
}
