import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

ENVIRONMENTS = ['CartPole-v1', 'Acrobot-v1', 'MountainCar-v0']
VARIANTS = {'baseline': {}, 'gamma_095': {'gamma': .95},
            'epsilon_slow': {}, 'lr_alt': {'lr': .0001},
            'memory_10000': {'memory-size': 10000}, 'batch_32': {'batch-size': 32}}
ROOT = Path(__file__).resolve().parent


def run(script, **kwargs):
    cmd = [sys.executable, str(ROOT / script)]
    for key, value in kwargs.items():
        cmd.extend(['--' + key.replace('_', '-'), str(value)])
    subprocess.run(cmd, cwd=ROOT, check=True)


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiments():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='online')
    p.add_argument('--algo', choices=['dqn', 'ddqn', 'both'], default='ddqn')
    p.add_argument('--output-dir', default='assignment_quick_sweep')
    p.add_argument('--record', action='store_true', help='Record baseline videos')
    args = p.parse_args()
    root = ROOT / args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    algorithms = ['dqn', 'ddqn'] if args.algo == 'both' else [args.algo]
    results = []
    for env in ENVIRONMENTS:
        mountain = env == 'MountainCar-v0'
        for algo in algorithms:
            for variant, changes in VARIANTS.items():
                cfg = {'episodes': 100 if mountain else 50, 'gamma': .99,
                       'eps-decay': 10000 if mountain else 1000,
                       'lr': .001 if mountain else .0005,
                       'memory-size': 100000 if mountain else 50000,
                       'batch-size': 64 if mountain else 128,
                       'tau': .01 if mountain else .005}
                cfg.update(changes)
                if variant == 'epsilon_slow':
                    cfg['eps-decay'] = 30000 if mountain else 3000
                name = f'{env}_{algo}_{variant}_s42_{args.device}'
                folder = root / name
                folder.mkdir(exist_ok=True)
                checkpoint = folder / 'model.pt'
                trained, tested, recorded = [folder / f'{s}.done' for s in ('training', 'testing', 'recording')]
                print(f'Running {name}', flush=True)
                if not trained.exists() or not checkpoint.exists():
                    for marker in (trained, tested, recorded):
                        marker.unlink(missing_ok=True)
                    for old in folder.glob('*_durations.csv'):
                        old.unlink()
                    run('train.py', env=env, algo=algo, seed=42, device=args.device,
                        wandb_mode=args.wandb_mode, run_name=name, checkpoint_path=checkpoint, **cfg)
                    if not checkpoint.is_file():
                        raise RuntimeError(f'Missing checkpoint: {checkpoint}')
                    trained.write_text('completed')
                if not tested.exists():
                    for old in folder.glob('*_durations.csv'):
                        old.unlink()
                    run('test.py', env=env, algo=algo, checkpoint=checkpoint, episodes=100,
                        seed=1042, output_dir=folder, wandb_mode=args.wandb_mode, run_name=name+'_test')
                files = list(folder.glob('*_durations.csv'))
                if len(files) != 1:
                    raise RuntimeError(f'Expected one durations CSV in {folder}')
                with files[0].open(newline='', encoding='utf-8-sig') as f:
                    rewards = [float(row['reward']) for row in csv.DictReader(f)]
                if len(rewards) != 100 or not all(map(math.isfinite, rewards)):
                    raise RuntimeError(f'Invalid evaluation results: {folder}')
                tested.write_text('completed')
                mean = sum(rewards)/len(rewards)
                std = math.sqrt(sum((r-mean)**2 for r in rewards)/len(rewards))
                results.append(dict(Run=name, Environment=env, Algorithm=algo, Device=args.device,
                                    Episodes=len(rewards), MeanReward=mean, StdReward=std, Checkpoint=str(checkpoint)))
                write_csv(root / f'summary_{args.algo}_{args.device}.csv', results)
                if args.record and variant == 'baseline' and not recorded.exists():
                    run('record.py', env=env, algo=algo, checkpoint=checkpoint, episodes=1,
                        max_steps=0, seed=1042, video_dir=folder/'videos',
                        wandb_mode=args.wandb_mode, run_name=name+'_video')
                    recorded.write_text('completed')
    best = {}
    for row in results:
        key = (row['Environment'], row['Algorithm'])
        if key not in best or row['MeanReward'] > best[key]['MeanReward']:
            best[key] = row
    write_csv(root / f'best_configs_{args.algo}_{args.device}.csv', list(best.values()))


if __name__ == '__main__':
    run_experiments()
