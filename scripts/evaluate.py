"""Compare a trained agent with the heuristic baselines on the same test episodes.

Example:
    python scripts/evaluate.py --run runs/gat_ppo --episodes 20
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from mcoffload.agents import GATPolicy, PPOAgent, default_baselines  # noqa: E402
from mcoffload.config import ExperimentConfig  # noqa: E402
from mcoffload.env import MultiCloudOffloadingEnv  # noqa: E402
from mcoffload.experiments import Evaluator  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="training output folder")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--extra-run", action="append", default=[],
                    help="another run folder to include (e.g. the MLP ablation)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = ExperimentConfig.load(os.path.join(args.run, "config.json"))
    env = MultiCloudOffloadingEnv(cfg)
    policies = default_baselines(cfg.seed)
    for run in [args.run] + args.extra_run:
        agent = PPOAgent.load(os.path.join(run, args.checkpoint), device=args.device)
        policies.append(GATPolicy(agent, name=f"{os.path.basename(run.rstrip('/'))}"))

    evaluator = Evaluator(env)
    results = evaluator.compare(policies, episodes=args.episodes)
    results.to_csv(os.path.join(args.run, "evaluation_episodes.csv"), index=False)
    summary = Evaluator.summarize(results)
    summary.to_csv(os.path.join(args.run, "evaluation_summary.csv"))
    pd.set_option("display.width", 200)
    cols = ["return", "deadline_miss_rate", "miss_rate_p2", "avg_response_time", "total_cost",
            "rejection_rate", "offload_rate"]
    means = summary.xs("mean", axis=1, level=1)
    print(means[[c for c in cols if c in means.columns]].round(4).to_string())


if __name__ == "__main__":
    main()
