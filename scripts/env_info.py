"""Record hardware/software versions for the paper's reproducibility statement.

python scripts/env_info.py   ->  results/env_info.json
"""

import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

info = {
    "python": platform.python_version(),
    "implementation": platform.python_implementation(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "cpu_count": os.cpu_count(),
    "packages": {},
}
for pkg in ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "PyYAML", "pytest"):
    try:
        info["packages"][pkg] = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        info["packages"][pkg] = None
try:
    import numpy as np

    info["numpy_blas"] = str(np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {}))
except Exception:
    pass
try:
    info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
except Exception:
    info["git_commit"] = None
try:
    with open("/proc/meminfo") as f:
        info["mem_total"] = f.readline().split(":")[1].strip()
except Exception:
    pass

out = ROOT / "results" / "env_info.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
