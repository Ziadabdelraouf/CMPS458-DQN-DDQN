"""Configuration defaults, sweep presets, and path/name helpers for training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_EPISODES: dict[str, int] = {
    "CartPole-v1": 500,
    "Acrobot-v1": 500,
    "MountainCar-v0": 1000,
}

EPS_DECAY_PRESETS: dict[str, float] = {
    "fast": 500.0,
    "medium": 1000.0,
    "slow": 3000.0,
}

HYPERPARAM_SWEEP: dict[str, list[float | int | str]] = {
    "gamma": [0.9, 0.95, 0.99],
    "eps_decay": ["fast", "medium", "slow"],
    "lr": [1e-2, 1e-3, 1e-4],
    "memory_size": [1_000, 10_000, 100_000],
    "batch_size": [32, 64, 128],
}


@dataclass
class TrainConfig:
    """Configuration for DQN/DDQN training and Weights & Biases logging."""

    env: str = "CartPole-v1"
    algo: str = "dqn"
    seed: int = 42
    episodes: int | None = None

    # Five core assignment hyperparameters
    gamma: float = 0.99
    eps_decay: float = 1000.0
    lr: float = 5e-4
    memory_size: int = 50_000
    batch_size: int = 128

    # Agent architecture & update settings
    hidden_dim: int = 128
    eps_start: float = 0.9
    eps_end: float = 0.05
    tau: float | None = 0.005
    target_update_freq: int = 100
    grad_clip: float | None = 10.0
    device: str | None = None

    # Checkpointing & console logging
    checkpoint_dir: str = "checkpoints"
    checkpoint_path: str | None = None
    best_window: int = 20
    log_interval: int = 25

    # Weights & Biases
    wandb_project: str = "wandb_agent_default_project"
    wandb_entity: str | None = "karimtarek2762005-cairo-university"
    run_name: str | None = None
    wandb_mode: str = "online"


def parse_eps_decay(value: str) -> float:
    """Parse epsilon decay from a numeric string or named preset (fast/medium/slow)."""
    normalized = value.strip().lower()
    if normalized in EPS_DECAY_PRESETS:
        return EPS_DECAY_PRESETS[normalized]
    parsed = float(value)
    if parsed <= 0.0:
        raise ValueError(f"eps_decay must be positive, got {value!r}")
    return parsed


def parse_optional_float(value: str) -> float | None:
    """Parse a float or the string 'none' into float | None."""
    if value.strip().lower() == "none":
        return None
    return float(value)


def resolve_episodes(cfg: TrainConfig) -> int:
    """Return explicit episode count or the default for the target environment."""
    if cfg.episodes is not None:
        return cfg.episodes
    return DEFAULT_EPISODES.get(cfg.env, 500)


def resolve_checkpoint_path(cfg: TrainConfig) -> Path:
    """Return explicit checkpoint path or default checkpoints/{env}_{algo}.pt."""
    if cfg.checkpoint_path is not None:
        return Path(cfg.checkpoint_path)
    return Path(cfg.checkpoint_dir) / f"{cfg.env}_{cfg.algo}.pt"


def build_run_name(cfg: TrainConfig) -> str:
    """Return explicit W&B run name or a clean default based on env, algo, and seed."""
    if cfg.run_name is not None:
        return cfg.run_name
    return f"{cfg.env.lower()}_{cfg.algo}_s{cfg.seed}"
