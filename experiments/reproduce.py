"""Evaluate NB1, NB2, and NB3 alongside the original baselines and a uniform random policy.

python experiments/reproduce.py --scale fast --workers 4        # both settings
python experiments/reproduce.py --scale full --setting nonstationary
"""

import _common  # noqa: F401

from swnb.runner import main

if __name__ == "__main__":
    main(default_group="reproduce")
