"""End-to-end: tiny runs through the real runner + config machinery (synthetic data)."""

import json

import numpy as np

from swnb import config as C
from swnb.runner import run_experiments


def test_smoke_run_and_resume(tmp_path):
    res = run_experiments("nonstationary", "smoke", ["nb2", "sw_nb2_w500", "linucb"], seeds=[0], workers=1,
                          results_dir=tmp_path, horizon=1500)
    assert all("error" not in r for r in res)
    d = tmp_path / "runs" / "nonstationary_smoke"
    meta = json.load(open(d / "sw_nb2_w500" / "seed0.json"))
    z = np.load(d / "sw_nb2_w500" / "seed0.npz")
    assert z["rewards"].shape == (1500,) and set(np.unique(z["rewards"])) <= {0, 1}
    assert meta["drift_points"] == []
    assert meta["counters"]["replay_updates"] == 2 * 1500
    assert meta["memory"]["buffer_bytes"] > 0
    assert run_experiments("nonstationary", "smoke", ["nb2"], seeds=[0], workers=1,
                           results_dir=tmp_path, horizon=1500) == []


def test_common_random_numbers_across_methods(tmp_path):
    """Same seed -> same stream; identical agents -> identical rewards."""
    run_experiments("stationary", "smoke", ["nb2", "nb2_paper"], seeds=[1], workers=1,
                    results_dir=tmp_path, horizon=400)
    d = tmp_path / "runs" / "stationary_smoke"
    m1 = json.load(open(d / "nb2" / "seed1.json"))
    m2 = json.load(open(d / "nb2_paper" / "seed1.json"))
    assert m1["stream_start"] == m2["stream_start"]


def test_all_configured_methods_build():
    mcfg = C.load_methods()
    for name in mcfg["methods"]:
        spec = C.method_spec(name, mcfg)
        ag = C.build_agent(spec, 94, 7, seed=0, horizon=100)
        x = np.zeros(94, dtype=np.uint8)
        x[[0, 7, 60]] = 1
        a, info = ag.act(x)
        ag.update(x, a, 1.0, info)
    for setting in ("stationary", "nonstationary"):
        for scale in ("full", "fast", "smoke"):
            cfg = C.load_setting(setting, scale)
            assert cfg["horizon"] > 0 and cfg["seeds"]
