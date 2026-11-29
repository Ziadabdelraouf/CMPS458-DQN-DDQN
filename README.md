# CMPS458 – Reinforcement Learning | Assignment 3

## DQN and DDQN

Cairo University – Computer Engineering Department  
Fall 2026

## Project Overview

Implementation and experimental comparison of Deep Q-Network (DQN) and Double Deep Q-Network (DDQN) using PyTorch and Gymnasium.

## Environments

- CartPole-v1
- Acrobot-v1
- MountainCar-v0

Each trained agent was evaluated over 100 test episodes. Hyperparameter experiments were conducted to investigate the effects of discount factor, epsilon decay, learning rate, replay memory capacity, and batch size.

## Experimental Results

| Environment | DQN Mean Reward | DDQN Mean Reward |
|---|---:|---:|
| CartPole-v1 | 500.00 | 491.41 |
| Acrobot-v1 | -82.17 | -83.02 |
| MountainCar-v0 | -200.00 | -131.54 |

## Weights & Biases

Training metrics, evaluation results, and hyperparameter experiments are available in the W&B project:

[Weights & Biases Experiment Dashboard](https://forge.coreweave.com/wandb/karimtarek2762005-cairo-university/wandb_agent_default_project)

## Repository Contents

- `agent.py` – DQN and DDQN implementation.
- `config.py` – Experiment configurations.
- `train.py` – Agent training.
- `test.py` – Agent evaluation.
- `record.py` – Video recording.
- `checkpoints/` – Trained models.
- `results/` – Evaluation results and figures.
- `mountaincar_final/` – Final MountainCar evaluation results.
- `videos/` – Recorded agent rollouts.
- `Assignment3_Completed_Report.docx` – Experimental analysis and answers.

## Dependencies

- Python
- PyTorch
- Gymnasium
- NumPy
- Matplotlib
- Weights & Biases