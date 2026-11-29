"""Training entrypoint for DQN and DDQN agents with Weights & Biases logging."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import math
import random
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import wandb

from agent import DQNAgent
from config import (
    TrainConfig,
    build_run_name,
    parse_eps_decay,
    parse_optional_float,
    resolve_checkpoint_path,
    resolve_episodes,
)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    """Parse CLI arguments into a ``TrainConfig`` instance."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Train a DQN or DDQN agent on a Gymnasium environment."
    )

    parser.add_argument("--env", type=str, default=defaults.env, help="Gymnasium environment ID.")
    parser.add_argument(
        "--algo",
        type=str.lower,
        choices=("dqn", "ddqn"),
        default=defaults.algo,
        help="Algorithm variant: dqn (1-network) or ddqn (2-network Double DQN).",
    )
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Random seed.")
    parser.add_argument(
        "--episodes",
        type=int,
        default=defaults.episodes,
        help="Number of training episodes (defaults to environment preset).",
    )

    # Core hyperparameters
    parser.add_argument("--gamma", type=float, default=defaults.gamma, help="Discount factor.")
    parser.add_argument(
        "--eps-decay",
        type=parse_eps_decay,
        default=defaults.eps_decay,
        help="Epsilon decay steps or preset ('fast', 'medium', 'slow').",
    )
    parser.add_argument("--lr", type=float, default=defaults.lr, help="Optimizer learning rate.")
    parser.add_argument(
        "--memory-size",
        type=int,
        default=defaults.memory_size,
        help="Replay buffer capacity.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.batch_size,
        help="Minibatch size for gradient updates.",
    )

    # Agent architecture & update flags
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--eps-start", type=float, default=defaults.eps_start)
    parser.add_argument("--eps-end", type=float, default=defaults.eps_end)
    parser.add_argument(
        "--tau",
        type=parse_optional_float,
        default=defaults.tau,
        help="Polyak averaging factor, or 'none' for periodic hard updates.",
    )
    parser.add_argument("--target-update-freq", type=int, default=defaults.target_update_freq)
    parser.add_argument(
        "--grad-clip",
        type=parse_optional_float,
        default=defaults.grad_clip,
        help="Max gradient L2 norm clipping threshold, or 'none' to disable.",
    )
    parser.add_argument("--device", type=str, default=defaults.device)

    # Checkpointing & console logging
    parser.add_argument("--checkpoint-dir", type=str, default=defaults.checkpoint_dir)
    parser.add_argument("--checkpoint-path", type=str, default=defaults.checkpoint_path)
    parser.add_argument("--best-window", type=int, default=defaults.best_window)
    parser.add_argument("--log-interval", type=int, default=defaults.log_interval)

    # Weights & Biases
    parser.add_argument("--wandb-project", type=str, default=defaults.wandb_project)
    parser.add_argument("--wandb-entity", type=str, default=defaults.wandb_entity)
    parser.add_argument("--run-name", type=str, default=defaults.run_name)
    parser.add_argument(
        "--wandb-mode",
        type=str,
        choices=("online", "offline", "disabled"),
        default=defaults.wandb_mode,
    )

    args = parser.parse_args(argv)
    return TrainConfig(**vars(args))


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Run the training loop, log per-episode metrics to W&B, and save best checkpoint."""
    if cfg.algo not in {"dqn", "ddqn"}:
        raise ValueError(f"Unsupported algo {cfg.algo!r}; expected 'dqn' or 'ddqn'.")

    set_seed(cfg.seed)
    num_episodes = resolve_episodes(cfg)
    checkpoint_path = resolve_checkpoint_path(cfg)
    run_name = build_run_name(cfg)

    env = gym.make(cfg.env)
    env.action_space.seed(cfg.seed)
    n_observations = int(env.observation_space.shape[0]) # type: ignore
    n_actions = int(env.action_space.n) # type: ignore

    agent = DQNAgent(
        n_observations=n_observations,
        n_actions=n_actions,
        double=(cfg.algo == "ddqn"),
        hidden_dim=cfg.hidden_dim,
        gamma=cfg.gamma,
        eps_start=cfg.eps_start,
        eps_end=cfg.eps_end,
        eps_decay=cfg.eps_decay,
        lr=cfg.lr,
        memory_size=cfg.memory_size,
        batch_size=cfg.batch_size,
        tau=cfg.tau,
        target_update_freq=cfg.target_update_freq,
        grad_clip=cfg.grad_clip,
        device=cfg.device,
    )

    run = wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=run_name,
        config={
            **asdict(cfg),
            "resolved_episodes": num_episodes,
            "checkpoint_path": str(checkpoint_path),
        },
        mode=cfg.wandb_mode, # type: ignore
    )

    recent_rewards: deque[float] = deque(maxlen=max(1, cfg.best_window))
    best_rolling_reward = -math.inf
    best_episode_reward = -math.inf
    start_time = time.perf_counter()

    try:
        for episode in range(1, num_episodes + 1):
            state, _ = env.reset(seed=cfg.seed) if episode == 1 else env.reset()
            ep_reward = 0.0
            ep_length = 0
            ep_losses: list[float] = []

            terminated = False
            truncated = False
            while not (terminated or truncated):
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                # Pass `terminated` (not `terminated or truncated`) so time-limit
                # truncations still bootstrap future value properly.
                agent.store_transition(state, action, next_state, float(reward), terminated)
                loss = agent.update()
                if loss is not None:
                    ep_losses.append(loss)

                ep_reward += float(reward)
                ep_length += 1
                state = next_state

            avg_loss = sum(ep_losses) / len(ep_losses) if ep_losses else 0.0
            recent_rewards.append(ep_reward)
            rolling_reward = sum(recent_rewards) / len(recent_rewards)
            elapsed_time_s = time.perf_counter() - start_time
            time_per_1k_steps_s = (
                (elapsed_time_s / agent.steps_done) * 1000.0
                if agent.steps_done > 0
                else 0.0
            )

            best_episode_reward = max(best_episode_reward, ep_reward)
            if rolling_reward >= best_rolling_reward:
                best_rolling_reward = rolling_reward
                agent.save(checkpoint_path)

            wandb.log(
                {
                    "episode": episode,
                    "reward": ep_reward,
                    "episode_length": ep_length,
                    "epsilon": agent.epsilon,
                    "avg_loss": avg_loss,
                    "rolling_reward": rolling_reward,
                    "steps_done": agent.steps_done,
                    "update_steps": agent.update_steps,
                    "elapsed_time_s": elapsed_time_s,
                    "time_per_1k_steps_s": time_per_1k_steps_s,
                },
                step=episode,
            )

            if (
                episode == 1
                or episode == num_episodes
                or (cfg.log_interval > 0 and episode % cfg.log_interval == 0)
            ):
                print(
                    f"[{cfg.env} | {cfg.algo.upper()}] "
                    f"Ep {episode:4d}/{num_episodes} | "
                    f"Reward: {ep_reward:7.2f} | "
                    f"Rolling({len(recent_rewards)}): {rolling_reward:7.2f} | "
                    f"Len: {ep_length:4d} | "
                    f"Eps: {agent.epsilon:.3f} | "
                    f"Loss: {avg_loss:.4f}"
                )

        total_time_s = time.perf_counter() - start_time
        final_time_per_1k_steps_s = (
            (total_time_s / agent.steps_done) * 1000.0
            if agent.steps_done > 0
            else 0.0
        )
        if run is not None:
            run.summary["best_rolling_reward"] = best_rolling_reward
            run.summary["best_episode_reward"] = best_episode_reward
            run.summary["total_training_time_s"] = total_time_s
            run.summary["total_steps"] = agent.steps_done
            run.summary["total_update_steps"] = agent.update_steps
            run.summary["time_per_1k_steps_s"] = final_time_per_1k_steps_s
            run.summary["checkpoint_path"] = str(checkpoint_path)

        print(
            f"Training finished in {total_time_s:.2f}s | "
            f"Steps: {agent.steps_done} | "
            f"Time/1k steps: {final_time_per_1k_steps_s:.3f}s | "
            f"Best rolling reward: {best_rolling_reward:.2f} | "
            f"Best episode reward: {best_episode_reward:.2f} | "
            f"Checkpoint: {checkpoint_path}"
        )

        return {
            "best_rolling_reward": best_rolling_reward,
            "best_episode_reward": best_episode_reward,
            "total_training_time_s": total_time_s,
            "total_steps": agent.steps_done,
            "total_update_steps": agent.update_steps,
            "time_per_1k_steps_s": final_time_per_1k_steps_s,
            "checkpoint_path": str(checkpoint_path),
        }
    finally:
        env.close()
        wandb.finish()


if __name__ == "__main__":
    train(parse_args())
