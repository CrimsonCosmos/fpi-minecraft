"""Runner — main loop for FPI agent in Minecraft.

Connects to a Minecraft server via the Mineflayer bridge and runs
the FPI agent's sense-predict-act loop. Knowledge persists across
deaths. The agent learns from scratch to survive and earn XP.

Usage:
    python -m fpi.minecraft.runner [--host localhost] [--port 3001]
                                   [--steps 10000] [--phase 1]
"""

from __future__ import annotations

import argparse
import sys

from ..agent.core import Agent
from ..primitives.vitality import Vitality
from .encoder import MinecraftStateEncoder
from .env import MinecraftEnv


def run_minecraft(
    host: str = "localhost",
    port: int = 3001,
    max_steps: int = 10000,
    phase: int = 1,
    report_interval: int = 50,
    seed: int = 42,
    curriculum: bool = False,
    curiosity_scale: float = 0.0,
) -> None:
    """Run FPI agent in Minecraft.

    The agent loops: observe -> decide -> act, learning from experience.
    Knowledge (patterns, associations, valence) persists across deaths.
    Only vitality is reset on death.

    Args:
        host: Mineflayer bridge host.
        port: Mineflayer bridge port.
        max_steps: Total number of observe-act cycles to run.
        phase: Action space phase (1 = movement, 2 = full).
        report_interval: Print status every N steps.
        seed: Random seed for reproducibility.
        curriculum: If True, set up a training pen before starting.
        curiosity_scale: Scale for intrinsic curiosity reward (0 = disabled).
    """
    env = MinecraftEnv(
        host=host, port=port, phase=phase,
        enable_reward_shaping=True,
        curiosity_scale=curiosity_scale,
    )

    agent = Agent(
        similarity_threshold=0.92,
        seed=seed,
        exploration_base=0.15,
        max_patterns=50,
        max_associations=200,
        association_decay_rate=0.002,
        maintenance_cost_per_pattern=0.001,
        maintenance_cost_per_association=0.0003,
        enable_salience=True,
        modality_slices=MinecraftStateEncoder.MODALITY_SLICES,
        enable_options=True,
        enable_episodic_memory=True,
        episodic_surprise_threshold=0.6,
    )

    # Lower entropy rate for longer Minecraft episodes
    agent.vitality = Vitality(entropy_rate=0.002)

    print(f"[fpi-minecraft] Connecting to bridge at {host}:{port}...")
    obs = env.reset()
    print(f"[fpi-minecraft] Connected. Phase {phase}, {len(env.action_space)} actions.")

    if curriculum:
        print("[fpi-minecraft] Setting up curriculum environment...")
        env.setup_curriculum()
        obs = env.reset()
        print("[fpi-minecraft] Curriculum ready: flat pen, 1 tree, 1 zombie, starter items.")

    if curiosity_scale > 0:
        print(f"[fpi-minecraft] Intrinsic curiosity enabled (scale={curiosity_scale})")

    print("[fpi-minecraft] Reward shaping enabled (milestone bonuses).")
    print(f"[fpi-minecraft] Running for {max_steps} steps...")

    # First step: observe only, no action
    result = agent.step_with_action(obs, 0.0, None)

    for step in range(1, max_steps):
        # Respawn: reset vitality, keep all learned knowledge
        if not agent.vitality.alive:
            agent.vitality = Vitality(entropy_rate=0.002)

        # Decide
        action = agent.select_action(env.action_space)

        # Act and observe (with error recovery)
        try:
            obs, energy_delta, done = env.step(action)
        except Exception as exc:
            print(f"[step {step}] Bridge error: {exc}. Reconnecting...")
            import time
            for retry in range(5):
                try:
                    time.sleep(3)
                    obs = env.reset()
                    energy_delta = -0.1  # Mild penalty for disruption
                    print(f"[step {step}] Reconnected after {retry + 1} attempts.")
                    break
                except Exception:
                    pass
            else:
                print("[fpi-minecraft] Reconnect failed after 5 attempts. Exiting.")
                break
            continue

        # Learn
        result = agent.step_with_action(obs, energy_delta, action)

        # Feed surprise back to env for curiosity reward on next step
        env.report_surprise(result.surprise)

        # Periodic reporting
        if step % report_interval == 0:
            avg_surprise = agent.average_surprise
            pattern_count = len(agent.world_model.memory.distinction.patterns)
            assoc_count = agent.world_model.memory.association_count

            # Count valenced patterns
            positive_valence = sum(
                1 for pid in agent.valence._values
                if agent.valence.get(pid) > 0.01
            )
            negative_valence = sum(
                1 for pid in agent.valence._values
                if agent.valence.get(pid) < -0.01
            )

            print(
                f"[step {step:>6}] "
                f"vitality={result.vitality:.3f}  "
                f"surprise={result.surprise:.2f}  "
                f"avg_surprise={avg_surprise:.3f}  "
                f"patterns={pattern_count}  "
                f"assocs={assoc_count}  "
                f"valence=+{positive_valence}/-{negative_valence}  "
                f"deaths={env.death_count}  "
                f"urgency={agent.vitality.urgency:.2f}"
            )

    # Summary
    print("\n[fpi-minecraft] Session complete.")
    print(f"  Total steps: {env.step_count}")
    print(f"  Deaths: {env.death_count}")
    print(f"  Patterns learned: {len(agent.world_model.memory.distinction.patterns)}")
    print(f"  Average surprise: {agent.average_surprise:.4f}")

    env.close()


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run FPI agent in Minecraft via Mineflayer bridge",
    )
    parser.add_argument("--host", default="localhost", help="Bridge host")
    parser.add_argument("--port", type=int, default=3001, help="Bridge port")
    parser.add_argument("--steps", type=int, default=10000, help="Max steps")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2], help="Action phase")
    parser.add_argument("--report", type=int, default=50, help="Report interval")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--curriculum", action="store_true",
        help="Set up a training pen (flat area, 1 tree, 1 zombie, starter items)",
    )
    parser.add_argument(
        "--curiosity-scale", type=float, default=0.5,
        help="Intrinsic curiosity reward scale (0 = disabled, default 0.5)",
    )

    args = parser.parse_args()

    try:
        run_minecraft(
            host=args.host,
            port=args.port,
            max_steps=args.steps,
            phase=args.phase,
            report_interval=args.report,
            seed=args.seed,
            curriculum=args.curriculum,
            curiosity_scale=args.curiosity_scale,
        )
    except KeyboardInterrupt:
        print("\n[fpi-minecraft] Interrupted.")
        sys.exit(0)


if __name__ == "__main__":
    main()
