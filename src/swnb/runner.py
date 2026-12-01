"""Experiment runner: (setting, scale, methods, seeds) -> saved per-run traces.

Output layout (one file pair per run, resumable):

    results/runs/<setting>_<scale>/<method>/seed<k>.npz   rewards, actions, traces
    results/runs/<setting>_<scale>/<method>/seed<k>.json  config, timing, memory, summary
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import config as C
from .data import load_dataset
from .environment import BanditStream
from .metrics import summarize_run

_DATA_CACHE: dict = {}


def _peak_rss_mb() -> float:
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024
    except Exception:  # pragma: no cover
        return float("nan")


def _get_data(dcfg: dict):
    key = (dcfg["source"], dcfg.get("path"), dcfg.get("synthetic_n"), dcfg.get("synthetic_seed", 0))
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = load_dataset(dcfg["source"], dcfg.get("path", ""), dcfg.get("synthetic_n", 20000),
                                        dcfg.get("synthetic_seed", 0))
    return _DATA_CACHE[key]


def agent_seed(seed: int):
    """Agent RNG seed: identical across methods for a given run seed (common random numbers)."""
    return np.random.SeedSequence(entropy=int(seed), spawn_key=(1,))


def run_single(setting_cfg: dict, method: str, spec: dict, seed: int, out_dir: Path | None = None,
               verbose: bool = True, reference_accuracy: float | None = None) -> dict:
    X, y = _get_data(setting_cfg["data"])
    env_cfg = setting_cfg["environment"]
    T = int(setting_cfg["horizon"])
    env = BanditStream(X, y, n_actions=env_cfg.get("n_actions", 7), seed=seed,
                       drift_period=env_cfg.get("drift_period"),
                       shuffle=env_cfg.get("shuffle", True), random_start=env_cfg.get("random_start", True))
    agent = C.build_agent(spec, env.n_features, env.K, agent_seed(seed), horizon=T)

    trace_every = int(setting_cfg.get("trace_every", 1000))
    rewards = np.zeros(T, dtype=np.uint8)
    actions = np.zeros(T, dtype=np.uint8)
    traces: dict[str, list] = {}
    trace_t = []
    report = max(1, T // 10)
    t0 = time.perf_counter()
    for t in range(T):
        x = env.next_context()
        a, info = agent.act(x)
        r = env.reward(a)
        agent.update(x, a, r, info)
        rewards[t] = r
        actions[t] = a
        if t % trace_every == 0:
            trace_t.append(t)
            for k, v in agent.diagnostics().items():
                traces.setdefault(k, []).append(v)
        if verbose and (t + 1) % report == 0:
            el = time.perf_counter() - t0
            print(f"[{setting_cfg['setting']}/{method}/seed{seed}] {t + 1}/{T} "
                  f"avg_reward={rewards[: t + 1].mean():.4f} {(t + 1) / el:,.0f} steps/s", flush=True)
    elapsed = time.perf_counter() - t0

    drift_points = env.drift_points(T)
    summary = summarize_run(rewards, drift_points, setting_cfg.get("metrics", {}), reference_accuracy)
    meta = {
        "setting": setting_cfg["setting"], "scale": setting_cfg["scale"], "method": method, "seed": int(seed),
        "spec": spec, "horizon": T, "drift_points": drift_points, "environment": env_cfg,
        "data": setting_cfg["data"], "stream_start": env.start,
        "runtime_sec": elapsed, "steps_per_sec": T / elapsed, "peak_rss_mb": _peak_rss_mb(),
        "memory": agent.memory_bytes(), "counters": agent.counters(), "summary": summary,
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays = {"rewards": rewards, "actions": actions, "trace_t": np.asarray(trace_t)}
        for k, v in traces.items():
            arrays[f"trace_{k}"] = np.asarray(v)
        np.savez_compressed(out_dir / f"seed{seed}.npz", **arrays)
        with open(out_dir / f"seed{seed}.json", "w") as f:
            json.dump(meta, f, indent=2, default=_json_default)
    return meta


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _task(args):
    setting_cfg, method, spec, seed, out_dir, ref = args
    try:
        return run_single(setting_cfg, method, spec, seed, Path(out_dir), verbose=True, reference_accuracy=ref)
    except Exception as e:
        import traceback

        traceback.print_exc()
        return {"method": method, "seed": seed, "error": repr(e)}


def run_dir(results_dir, setting: str, scale: str) -> Path:
    return Path(results_dir) / "runs" / f"{setting}_{scale}"


def reference_accuracy_from(cfg: dict, results_dir) -> float | None:
    ref = cfg.get("metrics", {}).get("reference_accuracy")
    p = Path(results_dir) / "offline_reference.json"
    if ref == "auto" and p.exists():
        return float(json.load(open(p))["test_accuracy"])
    if isinstance(ref, (int, float)):
        return float(ref)
    return None


def run_experiments(setting: str, scale: str, methods: list[str], seeds=None, workers: int = 1,
                    results_dir="results", force: bool = False, horizon: int | None = None,
                    config_dir=C.CONFIG_DIR):
    cfg = C.load_setting(setting, scale, config_dir)
    if horizon:
        cfg["horizon"] = int(horizon)
    seeds = list(seeds) if seeds is not None else list(cfg["seeds"])
    mcfg = C.load_methods(config_dir)
    base = run_dir(results_dir, setting, scale)
    ref = reference_accuracy_from(cfg, results_dir)
    tasks = []
    for m in methods:
        spec = C.method_spec(m, mcfg)
        for s in seeds:
            out = base / m
            if not force and (out / f"seed{s}.json").exists():
                print(f"skip existing {out}/seed{s}", flush=True)
                continue
            tasks.append((cfg, m, spec, s, str(out), ref))
    print(f"{len(tasks)} runs to do: setting={setting} scale={scale} horizon={cfg['horizon']} "
          f"methods={methods} seeds={seeds} workers={workers}", flush=True)
    results = []
    if workers <= 1:
        for tk in tasks:
            results.append(_task(tk))
    else:
        ctx = mp.get_context("spawn" if sys.platform == "darwin" else None)
        with ctx.Pool(processes=workers, maxtasksperchild=1) as pool:
            for res in pool.imap_unordered(_task, tasks):
                results.append(res)
    errors = [r for r in results if "error" in r]
    for e in errors:
        print(f"ERROR {e['method']} seed{e['seed']}: {e['error']}", flush=True)
    return results


def build_parser(default_group: str | None = None, default_settings=("stationary", "nonstationary")):
    p = argparse.ArgumentParser(description="Run SW-NeuralBandit experiments")
    p.add_argument("--setting", nargs="+", default=list(default_settings),
                   choices=["stationary", "nonstationary"], help="environment setting(s)")
    p.add_argument("--scale", default="fast", help="full | fast | smoke (see configs/<setting>.yaml)")
    p.add_argument("--group", default=default_group, help="method group from configs/methods.yaml")
    p.add_argument("--methods", nargs="+", default=None, help="explicit method names (overrides --group)")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="override seeds")
    p.add_argument("--horizon", type=int, default=None, help="override horizon")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--results-dir", default="results")
    p.add_argument("--force", action="store_true", help="re-run even if outputs exist")
    return p


def main(argv=None, default_group: str | None = None, default_settings=("stationary", "nonstationary")):
    args = build_parser(default_group, default_settings).parse_args(argv)
    mcfg = C.load_methods()
    methods = args.methods or C.group_methods(args.group or "reproduce", mcfg)
    for setting in args.setting:
        run_experiments(setting, args.scale, methods, args.seeds, args.workers, args.results_dir,
                        args.force, args.horizon)


if __name__ == "__main__":
    main()
