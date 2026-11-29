"""Record short, low-resolution videos of a trained DQN or DDQN agent."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np
from PIL import Image
import wandb

from agent import DQNAgent
from config import TrainConfig


class ResizeRenderWrapper(gym.Wrapper):
    """Downscale rgb_array frames so recorded videos use minimal storage."""

    def __init__(self, env: gym.Env, scale: float = 0.5) -> None:
        super().__init__(env)
        if not (0.0 < scale <= 1.0):
            raise ValueError(f"scale must be in (0, 1], got {scale}")
        self.scale = scale

    def render(self) -> np.ndarray | list[np.ndarray] | None:
        frame = self.env.render()
        if isinstance(frame, np.ndarray) and self.scale < 1.0:
            # Keep dimensions even for H.264 video encoding compatibility.
            width = max(2, (int(round(frame.shape[1] * self.scale)) // 2) * 2)
            height = max(2, (int(round(frame.shape[0] * self.scale)) // 2) * 2)
            resized = Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR)
            return np.asarray(resized, dtype=np.uint8)
        return frame


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for recording agent rollouts."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Record 1-2 short, low-resolution episodes of a trained agent."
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
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to record.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=250,
        help="Max steps per recorded episode (0 for full episode).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Frame resize factor in (0, 1] to save storage.",
    )
    parser.add_argument("--fps", type=int, default=None, help="Output video FPS (default: env FPS).")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--video-dir", type=str, default="videos", help="Output video directory.")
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

    out_dir = Path(args.video_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.env}_{algo}"

    base_env = gym.make(args.env, render_mode="rgb_array")
    if args.scale < 1.0:
        base_env = ResizeRenderWrapper(base_env, scale=args.scale)

    env = RecordVideo(
        base_env,
        video_folder=str(out_dir),
        episode_trigger=lambda ep: ep < args.episodes,
        video_length=0,
        name_prefix=prefix,
        fps=args.fps,
        disable_logger=True,
    )

    try:
        for ep in range(args.episodes):
            state, _ = env.reset(seed=args.seed + ep)
            done = False
            steps = 0
            total_reward = 0.0

            while not done:
                action = agent.select_action(state, eval_mode=True)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated or (args.max_steps > 0 and steps >= args.max_steps)

            print(
                f"[{args.env} | {algo.upper()}] Recorded episode {ep + 1}/{args.episodes} | "
                f"Steps: {steps} | Reward: {total_reward:.2f}"
            )
    finally:
        env.close()

    videos = sorted(out_dir.glob(f"{prefix}-episode-*.mp4"))
    for video_path in videos:
        size_kb = video_path.stat().st_size / 1024.0
        print(f"  Saved video: {video_path} ({size_kb:.1f} KB)")

    if args.wandb_mode != "disabled" and videos:
        run_name = args.run_name or f"{args.env.lower()}_{algo}_video"
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            job_type="record",
            config={
                "env": args.env,
                "algo": algo,
                "checkpoint": str(checkpoint_path),
                "episodes": args.episodes,
                "max_steps": args.max_steps,
                "scale": args.scale,
            },
            mode=args.wandb_mode,
        )
        try:
            wandb.log(
                {
                    f"video/episode_{i}": wandb.Video(str(path), format="mp4")
                    for i, path in enumerate(videos, start=1)
                }
            )
        finally:
            wandb.finish()


if __name__ == "__main__":
    main()
