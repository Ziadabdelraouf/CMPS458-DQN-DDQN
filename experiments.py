
from dataclasses import replace
from pathlib import Path
import csv

from config import TrainConfig, HYPERPARAM_SWEEP, parse_eps_decay
from train import train

ENVIRONMENTS = [
    "CartPole-v1",
    "Acrobot-v1",
    "MountainCar-v0"
]

ALGORITHMS = ["dqn", "ddqn"]


def run_experiments():

    output_dir = Path("experiments")
    output_dir.mkdir(exist_ok=True)

    results = []

    for env in ENVIRONMENTS:
        for algo in ALGORITHMS:

            baseline = TrainConfig(
                env=env,
                algo=algo,
                seed=42
            )

            for param, values in HYPERPARAM_SWEEP.items():
                for value in values:

                    actual_value = value

                    if param == "eps_decay":
                        actual_value = parse_eps_decay(
                            str(value)
                        )

                    name = f"{env}_{algo}_{param}_{value}"

                    cfg = replace(
                        baseline,
                        **{param: actual_value},
                        run_name=name,
                        checkpoint_path=str(
                            output_dir / f"{name}.pt"
                        )
                    )

                    print(f"\nRunning {name}")

                    metrics = train(cfg)

                    row = {
                        "environment": env,
                        "algorithm": algo,
                        "parameter": param,
                        "value": value,
                        **metrics
                    }

                    results.append(row)

                    with open(
                        output_dir / "summary.csv",
                        "w",
                        newline=""
                    ) as f:

                        writer = csv.DictWriter(
                            f,
                            fieldnames=results[0].keys()
                        )

                        writer.writeheader()
                        writer.writerows(results)


if __name__ == "__main__":
    run_experiments()
