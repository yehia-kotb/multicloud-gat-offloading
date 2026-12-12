"""Train the GAT-PPO offloading agent.

Examples:
    python scripts/train.py                                  # real data, default config
    python scripts/train.py --config configs/default.json --steps 300000
    python scripts/train.py --encoder mlp --out runs/ablation_mlp
    python scripts/train.py --synthetic --steps 5000         # quick check, no downloads
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcoffload.agents import PPOAgent  # noqa: E402
from mcoffload.config import ExperimentConfig  # noqa: E402
from mcoffload.env import MultiCloudOffloadingEnv  # noqa: E402
from mcoffload.experiments import Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", help="JSON config file (default: built-in defaults)")
    ap.add_argument("--synthetic", action="store_true", help="use the synthetic workload")
    ap.add_argument("--steps", type=int, help="total environment steps")
    ap.add_argument("--encoder", choices=["gat", "mlp"], help="override model.encoder")
    ap.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--seed", type=int, help="override config seed")
    ap.add_argument("--out", default="runs/gat_ppo", help="output folder")
    args = ap.parse_args()

    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    if args.synthetic:
        base = cfg
        cfg = ExperimentConfig.synthetic(seed=base.seed, reward=base.reward,
                                         model=base.model, ppo=base.ppo)
    if args.encoder:
        cfg.model.encoder = args.encoder
    if args.seed is not None:
        cfg.seed = args.seed
    os.makedirs(args.out, exist_ok=True)
    cfg.save(os.path.join(args.out, "config.json"))

    env = MultiCloudOffloadingEnv(cfg)
    eval_env = MultiCloudOffloadingEnv(cfg, system=env.system, workload=env.workload)
    print(env.system.describe())
    agent = PPOAgent(env.encoder.dims, cfg.model, cfg.ppo, device=args.device, seed=cfg.seed)
    print(f"device: {agent.device} | parameters: "
          f"{sum(p.numel() for p in agent.network.parameters()):,}")
    Trainer(env, agent, args.out, eval_env=eval_env, seed=cfg.seed).train(args.steps)
    print(f"Saved checkpoints and logs to {args.out}")


if __name__ == "__main__":
    main()
