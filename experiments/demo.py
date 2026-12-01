"""Live demo for the presentation: NB2 vs SW-NB2 side by side on the same drifting stream.

python experiments/demo.py                                   # synthetic data, ~1 minute
python experiments/demo.py --data covtype --drift 50000 --horizon 150000 --window 1000

Prints a rolling-reward table every --report steps and marks drifts.
"""

import _common  # noqa: F401

import argparse
import time

import numpy as np

from swnb.data import load_dataset
from swnb.environment import BanditStream
from swnb.neuralbandit import NeuralBandit2
from swnb.runner import agent_seed

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["synthetic", "covtype"], default="synthetic")
    p.add_argument("--horizon", type=int, default=30000)
    p.add_argument("--drift", type=int, default=10000)
    p.add_argument("--window", type=int, default=1000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--report", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    X, y = load_dataset(a.data, str(_common.ROOT / "data/processed/covtype_94.npz"), 20000)
    agents = {
        "NB2": NeuralBandit2(X.shape[1], 7, seed=agent_seed(a.seed)),
        f"SW-NB2 W={a.window}": NeuralBandit2(X.shape[1], 7, seed=agent_seed(a.seed),
                                               replay={"capacity": a.window, "batch": a.batch}),
    }
    envs = {k: BanditStream(X, y, 7, seed=a.seed, drift_period=a.drift) for k in agents}
    rewards = {k: np.zeros(a.horizon) for k in agents}
    print(f"{'step':>8} | " + " | ".join(f"{k:>16}" for k in agents))
    t0 = time.time()
    for t in range(a.horizon):
        for k, ag in agents.items():
            x = envs[k].next_context()
            act, info = ag.act(x)
            r = envs[k].reward(act)
            ag.update(x, act, r, info)
            rewards[k][t] = r
        if t > 0 and t % a.drift == 0:
            print(f"{'-' * 8}-+- DRIFT at t={t:,}: class->action mapping shifted by one")
        if (t + 1) % a.report == 0:
            row = " | ".join(f"{rewards[k][t + 1 - a.report: t + 1].mean():16.3f}" for k in agents)
            print(f"{t + 1:8,} | {row}", flush=True)
    print(f"done in {time.time() - t0:.1f}s; average reward: "
          + ", ".join(f"{k}={v.mean():.3f}" for k, v in rewards.items()))
