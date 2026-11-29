"""Deep Q-Network (DQN) and Double DQN (DDQN) agent implementation."""

from __future__ import annotations

from collections import deque, namedtuple
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn


Transition = namedtuple(
    "Transition", ("state", "action", "next_state", "reward", "done")
)

#check if cuda is available
def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DQN(nn.Module):
    """Multi-layer perceptron approximating action-value function Q(s, a)."""

    def __init__(
        self, n_observations: int, n_actions: int, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, hidden_dim),
            #put here instead of forward like the lec
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for all discrete actions given state tensor ``x``."""
        return self.net(x)


class ReplayMemory:
    """Fixed-capacity FIFO experience replay buffer backed by ``collections.deque``."""

    def __init__(self, capacity: int) -> None:
        #auto discard oldest 
        self.memory: deque[Transition] = deque(maxlen=capacity)

    def push(
        self,
        state: Any,
        action: int,
        next_state: Any,
        reward: float,
        done: bool | float,
    ) -> None:
        """Store a single transition ``(state, action, next_state, reward, done)``.

        Note:
            With Gymnasium v1.x, pass ``terminated`` (rather than
            ``terminated or truncated``) as ``done`` so time-limit truncations
            still bootstrap future value properly.
        """
        self.memory.append(
            Transition(
                np.asarray(state, dtype=np.float32),
                int(action),
                np.asarray(next_state, dtype=np.float32),
                float(reward),
                float(done),
            )
        )

    def sample(
        self, batch_size: int, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, ...]:
        """Sample a uniform minibatch of transitions as tensors on ``device``."""
        batch = Transition(*zip(*random.sample(self.memory, batch_size)))
        return (
            torch.as_tensor(np.asarray(batch.state, dtype=np.float32), device=device),
            torch.as_tensor(np.asarray(batch.action, dtype=np.int64), device=device),
            torch.as_tensor(
                np.asarray(batch.next_state, dtype=np.float32), device=device
            ),
            torch.as_tensor(np.asarray(batch.reward, dtype=np.float32), device=device),
            torch.as_tensor(np.asarray(batch.done, dtype=np.float32), device=device),
        )

    def __len__(self) -> int:
        return len(self.memory)


class DQNAgent:
    """Agent supporting 1-network DQN (``double=False``) and 2-network DDQN (``double=True``)."""

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        double: bool = False,
        hidden_dim: int = 128,
        gamma: float = 0.99,
        eps_start: float = 0.9,
        eps_end: float = 0.05,
        eps_decay: float = 1000.0,
        lr: float = 5e-4,
        memory_size: int = 50_000,
        batch_size: int = 128,
        tau: float | None = 0.005,
        target_update_freq: int = 100,
        grad_clip: float | None = 10.0,
        device: str | torch.device | None = None,
    ) -> None:
        self.config: dict[str, Any] = {
            "n_observations": n_observations,
            "n_actions": n_actions,
            "double": double,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "eps_start": eps_start,
            "eps_end": eps_end,
            "eps_decay": eps_decay,
            "lr": lr,
            "memory_size": memory_size,
            "batch_size": batch_size,
            "tau": tau,
            "target_update_freq": target_update_freq,
            "grad_clip": grad_clip,
        }
        self.n_actions = n_actions
        self.double = double
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.tau = tau
        self.target_update_freq = target_update_freq
        self.grad_clip = grad_clip
        self.device = _resolve_device(device)

        self.policy_net = DQN(n_observations, n_actions, hidden_dim).to(self.device)
        self.target_net: DQN | None = None
        if self.double:
            self.target_net = DQN(n_observations, n_actions, hidden_dim).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            self.target_net.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.policy_net.parameters(), lr=lr, amsgrad=True
        )
        self.criterion = nn.SmoothL1Loss()
        self.memory = ReplayMemory(memory_size)

        self.steps_done = 0
        self.update_steps = 0

    @property
    def epsilon(self) -> float:
        """Current epsilon threshold from exponential step-based decay."""
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -self.steps_done / self.eps_decay
        )

    def select_action(self, state: Any, eval_mode: bool = False) -> int:
        """Choose an action using an epsilon-greedy policy (greedy if ``eval_mode``)."""
        if not eval_mode:
            eps_threshold = self.epsilon
            self.steps_done += 1
            if random.random() < eps_threshold:
                return random.randrange(self.n_actions)

        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            return int(self.policy_net(state_t).argmax().item())

    def store_transition(
        self,
        state: Any,
        action: int,
        next_state: Any,
        reward: float,
        done: bool | float,
    ) -> None:
        """Add a transition to the replay memory."""
        self.memory.push(state, action, next_state, reward, done)

    def _update_target_network(self) -> None:
        """Synchronize target network via soft Polyak update or periodic hard copy."""
        if self.target_net is None:
            return
        if self.tau is not None:
            with torch.no_grad():
                for target_param, policy_param in zip(
                    self.target_net.parameters(), self.policy_net.parameters()
                ):
                    target_param.lerp_(policy_param, self.tau)
        elif self.update_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def update(self) -> float | None:
        """Perform one gradient step on a sampled minibatch; return loss or ``None``."""
        if len(self.memory) < self.batch_size:
            return None

        states, actions, next_states, rewards, dones = self.memory.sample(
            self.batch_size, self.device
        )
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        if self.double:
            assert self.target_net is not None
            with torch.no_grad():
                # DDQN (lec.md slides 44-48): Q_target(s', argmax_a Q_policy(s', a))
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
                target_q = rewards + next_q * self.gamma * (1.0 - dones)
        else:
            # 1-network DQN (lec.md slide 31): no target_net and no torch.no_grad()
            # (residual-gradient update prevents SmoothL1 Q-value explosion without a target net)
            next_q = self.policy_net(next_states).max(dim=1).values
            target_q = rewards + next_q * self.gamma * (1.0 - dones)

        loss = self.criterion(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.update_steps += 1
        self._update_target_network()

        return float(loss.item())

    def _load_state(self, checkpoint: dict[str, Any]) -> None:
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        if self.target_net is not None and checkpoint.get("target_net") is not None:
            self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = checkpoint["steps_done"]
        self.update_steps = checkpoint["update_steps"]

    def save(self, path: str | Path) -> None:
        """Save model weights, optimizer state, training progress, and config."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": (
                    self.target_net.state_dict()
                    if self.target_net is not None
                    else None
                ),
                "optimizer": self.optimizer.state_dict(),
                "steps_done": self.steps_done,
                "update_steps": self.update_steps,
                "config": self.config,
            },
            file_path,
        )

    def load(self, path: str | Path) -> None:
        """Load checkpoint state into the current agent instance."""
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=True)
        self._load_state(checkpoint)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
    ) -> DQNAgent:
        """Instantiate a ``DQNAgent`` directly from a saved checkpoint file."""
        resolved_device = _resolve_device(device)
        checkpoint = torch.load(
            Path(path), map_location=resolved_device, weights_only=True
        )
        agent = cls(**checkpoint["config"], device=resolved_device)
        agent._load_state(checkpoint)
        return agent
