"""Ablations: window size, replay update budget, importance weighting / propensity rule.

python experiments/ablation.py --which window --scale fast --workers 4
python experiments/ablation.py --which budget propensity --scale fast --setting nonstationary
"""

import _common  # noqa: F401

import argparse
import sys

from swnb import config as C
from swnb.runner import build_parser, run_experiments

GROUPS = {"window": "ablation_window", "budget": "ablation_budget", "iw": "ablation_iw",
          "propensity": "ablation_propensity", "nb3": "ablation_nb3"}

if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--which", nargs="+", default=["window"], choices=list(GROUPS))
    known, rest = pre.parse_known_args()
    args = build_parser().parse_args(rest)
    mcfg = C.load_methods()
    methods = []
    for w in known.which:
        for m in C.group_methods(GROUPS[w], mcfg):
            if m not in methods:
                methods.append(m)
    if args.methods:
        methods = args.methods
    for setting in args.setting:
        run_experiments(setting, args.scale, methods, args.seeds, args.workers, args.results_dir,
                        args.force, args.horizon)
    sys.exit(0)
