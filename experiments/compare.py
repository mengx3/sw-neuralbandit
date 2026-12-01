"""Compare NB2, sliding-window replay, and full-history replay.

python experiments/compare.py --scale fast --workers 4          # both settings
"""

import _common  # noqa: F401

from swnb.runner import main

if __name__ == "__main__":
    main(default_group="compare")
