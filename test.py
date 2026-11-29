"""Evaluate a trained DQN or DDQN checkpoint over greedy episodes and plot durations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

from agent import DQNAgent
from config import TrainConfig


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for checkpoint evaluation."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DQN/DDQN checkpoint with epsilon=0."
    )
    parser.add_argument("--env", type=str, default="CartPole-v1", help="Gymnasium environment ID.")
    parser.add_argument(
        "--algo",
        type=str.lower,
        choices=("dqn", "ddqn"),
        default="dqn",
        help="Algorithm label used to locate default checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint .pt file (default: checkpoints/{env}_{algo}.pt).",
    )
    parser.add_argument("--episodes", type=int, default=100, help="Number of test episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--output-dir", type=str, default="results", help="Folder for CSV and plots.")
    parser.add_argument("--wandb-project", type=str, default=defaults.wandb_project)
    parser.add_argument("--wandb-entity", type=str, default=defaults.wandb_entity)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--wandb-mode",
        type=str,
        choices=("online", "offline", "disabled"),
        default="online",
    )
    return parser.parse_args()


def run_evaluation(
    env_id: str, agent: DQNAgent, episodes: int, seed: int
) -> tuple[list[int], list[float]]:
    """Run greedy (epsilon=0) episodes and return durations and rewards."""
    durations: list[int] = []
    rewards: list[float] = []

    env = gym.make(env_id)
    try:
        for ep in range(episodes):
            state, _ = env.reset(seed=seed + ep)
            done = False
            steps = 0
            total_reward = 0.0

            while not done:
                action = agent.select_action(state, eval_mode=True)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated

            durations.append(steps)
            rewards.append(total_reward)
    finally:
        env.close()

    return durations, rewards


def save_csv(path: Path, durations: list[int], rewards: list[float]) -> None:
    """Write per-episode test durations and rewards to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "duration", "reward"])
        for ep, (dur, rew) in enumerate(zip(durations, rewards), start=1):
            writer.writerow([ep, dur, rew])


def save_plots(
    durations: list[int],
    env_id: str,
    algo: str,
    boxplot_path: Path,
    hist_path: Path,
) -> None:
    """Create and save box plot and histogram of test episode durations."""
    arr = np.asarray(durations, dtype=float)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    title_prefix = f"{env_id} ({algo.upper()}) - Test Episode Durations ({len(durations)} eps)"

    # Box plot
    plt.figure(figsize=(6, 5))
    plt.boxplot(arr, showmeans=True, tick_labels=[algo.upper()])
    plt.title(title_prefix)
    plt.ylabel("Episode Duration (steps)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(boxplot_path, dpi=150)
    plt.close()

    # Histogram (handle constant-duration runs cleanly)
    plt.figure(figsize=(7, 5))
    if np.min(arr) == np.max(arr):
        plt.hist(arr, bins=10, range=(mean_val - 5, mean_val + 5), edgecolor="black", alpha=0.75)
    else:
        plt.hist(arr, bins="auto", edgecolor="black", alpha=0.75)
    plt.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
    plt.axvline(
        median_val, color="green", linestyle=":", linewidth=1.5, label=f"Median: {median_val:.2f}"
    )
    plt.title(title_prefix)
    plt.xlabel("Episode Duration (steps)")
    plt.ylabel("Number of Episodes")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(hist_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    defaults = TrainConfig()
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else Path(defaults.checkpoint_dir) / f"{args.env}_{args.algo}.pt"
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    agent = DQNAgent.from_checkpoint(checkpoint_path)
    agent.policy_net.eval()
    algo = "ddqn" if agent.double else "dqn"

    durations, rewards = run_evaluation(args.env, agent, args.episodes, args.seed)

    dur_arr = np.asarray(durations, dtype=float)
    rew_arr = np.asarray(rewards, dtype=float)
    stats = {
        "mean_duration": float(np.mean(dur_arr)),
        "std_duration": float(np.std(dur_arr)),
        "median_duration": float(np.median(dur_arr)),
        "min_duration": int(np.min(dur_arr)),
        "max_duration": int(np.max(dur_arr)),
        "mean_reward": float(np.mean(rew_arr)),
        "std_reward": float(np.std(rew_arr)),
    }

    output_dir = Path(args.output_dir)
    tag = f"{args.env}_{algo}"
    csv_path = output_dir / f"{tag}_durations.csv"
    boxplot_path = output_dir / f"{tag}_boxplot.png"
    hist_path = output_dir / f"{tag}_histogram.png"

    save_csv(csv_path, durations, rewards)
    save_plots(durations, args.env, algo, boxplot_path, hist_path)

    print(
        f"[{args.env} | {algo.upper()}] Evaluated {args.episodes} episodes (epsilon=0)\n"
        f"  Duration -> Mean: {stats['mean_duration']:.2f} +/- {stats['std_duration']:.2f} | "
        f"Median: {stats['median_duration']:.2f} | "
        f"Min: {stats['min_duration']} | Max: {stats['max_duration']}\n"
        f"  Reward   -> Mean: {stats['mean_reward']:.2f} +/- {stats['std_reward']:.2f}\n"
        f"  Saved CSV: {csv_path}\n"
        f"  Saved Box Plot: {boxplot_path}\n"
        f"  Saved Histogram: {hist_path}"
    )

    run_name = args.run_name or f"{args.env.lower()}_{algo}_test"
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=run_name,
        job_type="eval",
        config={
            "env": args.env,
            "algo": algo,
            "checkpoint": str(checkpoint_path),
            "episodes": args.episodes,
            "seed": args.seed,
        },
        mode=args.wandb_mode,
    )
    try:
        for ep, (dur, rew) in enumerate(zip(durations, rewards), start=1):
            wandb.log(
                {"test/episode": ep, "test/duration": dur, "test/reward": rew},
                step=ep,
            )

        wandb.log(
            {
                "test/duration_boxplot": wandb.Image(str(boxplot_path)),
                "test/duration_histogram": wandb.Image(str(hist_path)),
                "test/duration_dist": wandb.Histogram(durations),
            }
        )
        if run is not None:
            for k, v in stats.items():
                run.summary[k] = v
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
