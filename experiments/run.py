"""Generic entry point: run any methods/group on any setting and scale.

Examples
--------
python experiments/run.py --setting nonstationary --scale fast --group compare --workers 4
python experiments/run.py --setting stationary --scale smoke --methods nb2 sw_nb2_w1000 --workers 1
"""

import _common  # noqa: F401

from swnb.runner import main

if __name__ == "__main__":
    main(default_group="reproduce")
