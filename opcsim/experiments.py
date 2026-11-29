"""Run every experiment and write the results to results/.

    python -m opcsim.experiments            # full run (30 evaluation seeds)
    python -m opcsim.experiments --quick    # smoke run (3 seeds, short RL training)

Seed discipline (no peeking):
    0-29        evaluation (every number in the README comes from these)
    500-509     development (MILP settings were chosen here)
    700-709     RL validation (picks the RL checkpoint)
    1000-1999   RL training
    101 / 202   runtime-model history / test set
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from .capacity import lookahead, recommend, snapshot
from .config import DEFAULT, PredictionNoise
from .demand import generate_jobs, history
from .runtime_model import RuntimeModel
from .schedulers.edf import EDFScheduler, FIFOScheduler
from .schedulers.milp import MILPScheduler
from .schedulers.rl import RLScheduler, episode_rewards, save_policy, train_rl
from .simulator import metrics, simulate

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EVAL_SEEDS = list(range(30))
VALID_SEEDS = list(range(700, 710))
METHODS = ["FIFO", "EDF", "MILP", "MILP-rescue24", "RL"]

_MODEL: RuntimeModel | None = None
_THETA: np.ndarray | None = None


def make_scheduler(name: str):
    if name == "FIFO":
        return FIFOScheduler()
    if name == "EDF":
        return EDFScheduler()
    if name == "MILP":
        return MILPScheduler()
    if name == "MILP-rescue24":
        s = MILPScheduler(rescue_h=24.0)
        s.name = "MILP-rescue24"
        return s
    if name == "RL":
        return RLScheduler(_THETA)
    raise ValueError(name)


def _init(model_path: str, policy_path: str | None):
    global _MODEL, _THETA
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with open(model_path, "rb") as f:
        _MODEL = pickle.load(f)
    if policy_path and os.path.exists(policy_path):
        with open(policy_path) as f:
            _THETA = np.array(json.load(f)["theta"])


def _run(task: dict) -> dict:
    """One simulation: (method, licenses, prediction mode, seed) -> metrics row."""
    noise = PredictionNoise(task["mode"], task.get("level", 0.0))
    jobs = _MODEL.annotate(generate_jobs(task["seed"]), noise, seed=task["seed"])
    sched = make_scheduler(task["method"])
    res = simulate(jobs, sched, task["licenses"])
    row = metrics(res)
    row.update(method=task["method"], seed=task["seed"], mode=task["mode"], level=task.get("level", 0.0),
               experiment=task["experiment"])
    if hasattr(sched, "solve_seconds") and sched.solve_seconds:
        row["solve_s_mean"] = float(np.mean(sched.solve_seconds))
        row["solve_s_max"] = float(np.max(sched.solve_seconds))
        row["n_solves"] = len(sched.solve_seconds)
        row["solve_not_optimal"] = int(sum(st != 0 for st in sched.solve_status))
    return row


def _pool_map(tasks, model_path, policy_path, procs):
    # "spawn", not fork: forking after scikit-learn has started OpenMP threads can deadlock
    ctx = mp.get_context("spawn")
    with ctx.Pool(procs, initializer=_init, initargs=(model_path, policy_path)) as pool:
        return pool.map(_run, tasks, chunksize=1)


# ------------------------------------------------------------------ steps

def step_runtime_model() -> RuntimeModel:
    hist = history(3000, seed=101)
    test = history(1000, seed=202)
    model = RuntimeModel.fit(hist)
    ev = model.evaluate(test)
    pred = model.predict_frame(test)
    sample = pd.concat([test.reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
    sample.to_csv(RESULTS / "runtime_predictions.csv", index=False)
    (RESULTS / "runtime_model.json").write_text(json.dumps(ev, indent=1))
    with open(RESULTS / "runtime_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("runtime model:", {k: v for k, v in ev.items() if k != "feature_importance"})
    return model


def step_train_rl(model: RuntimeModel, quick: bool) -> None:
    valid_jobs = [model.annotate(generate_jobs(s)) for s in VALID_SEEDS[: 3 if quick else 10]]

    def validate(theta):
        score = 0.0
        for jobs in valid_jobs:
            res = simulate(jobs, RLScheduler(theta), DEFAULT.licenses)
            score += sum(episode_rewards(res.jobs, res.end_h).values())
        return score / len(valid_jobs)

    log = train_rl(lambda js, s: model.annotate(js), iterations=40 if quick else 400,
                   batch=8, lr=0.02, validate=validate, eval_every=10 if quick else 25)
    save_policy(log, str(RESULTS / "rl_policy.json"))
    print(f"RL trained in {log.seconds:.0f}s, theta={np.round(log.theta, 2).tolist()}")


def step_simulations(seeds: list[int], procs: int) -> pd.DataFrame:
    L0 = DEFAULT.licenses
    tasks = []
    # 1. method comparison at the base license level, model predictions
    for m in METHODS:
        for s in seeds:
            tasks.append(dict(experiment="comparison", method=m, licenses=L0, mode="model", seed=s))
    # 2. robustness to prediction error
    for m in ["EDF", "MILP", "RL"]:
        for mode, level in [("oracle", 0.0), ("uniform", 0.1), ("uniform", 0.2), ("uniform", 0.3),
                            ("rule_of_thumb", 0.0)]:
            for s in seeds:
                tasks.append(dict(experiment="robustness", method=m, licenses=L0, mode=mode, level=level, seed=s))
    # 3. license sweep (capacity curve)
    for m in ["EDF", "MILP", "RL"]:
        for L in range(3200, 4801, 200):
            if L == L0:
                continue           # reuse the comparison runs
            for s in seeds:
                tasks.append(dict(experiment="capacity", method=m, licenses=L, mode="model", seed=s))
    t0 = time.time()
    rows = _pool_map(tasks, str(RESULTS / "runtime_model.pkl"), str(RESULTS / "rl_policy.json"), procs)
    print(f"{len(tasks)} simulations in {time.time() - t0:.0f}s")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "simulation_runs.csv", index=False)
    return df


def step_lookahead(model: RuntimeModel, quick: bool) -> None:
    """Demo of the 30-day decision: queue on day 20 of evaluation seed 0, +30% demand in days 8-17."""
    jobs = model.annotate(generate_jobs(0))
    now = 20 * 24 + 8
    queue = snapshot(jobs, EDFScheduler(), DEFAULT.licenses, at_h=now)
    surge = np.ones(30)
    surge[7:17] = 1.3
    rows = []
    for name, factory in [("EDF", EDFScheduler), ("MILP", MILPScheduler)]:
        tab = lookahead(queue, now, model, list(range(3400, 5001, 200)), factory,
                        n_scenarios=4 if quick else 20, rate_multiplier=surge, seed=7)
        tab.insert(0, "scheduler", name)
        rows.append(tab)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(RESULTS / "lookahead_demo.csv", index=False)
    recs = {name: recommend(out[out.scheduler == name], 0.95) for name in ["EDF", "MILP"]}
    (RESULTS / "lookahead_recommendation.json").write_text(json.dumps(
        {"now_h": now, "queue_size": len(queue), "surge": "x1.3 arrivals on days 8-17 of the next 30",
         "recommendation": recs}, indent=1))
    print("look-ahead:", recs)


# ------------------------------------------------------------------ summary

def _ci(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return float(np.mean(x)), 0.0
    return float(np.mean(x)), float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x)))


def summarize(df: pd.DataFrame) -> dict:
    out: dict = {}
    cmp_ = df[df.experiment == "comparison"]
    cols = ["on_time_rate", "weighted_on_time_rate", "hot_on_time_rate", "n_late", "total_tardiness_h",
            "utilization", "decision_ms_mean", "total_cost"]
    table = cmp_.groupby("method")[cols].mean().reindex(METHODS)
    out["comparison"] = table.reset_index().to_dict(orient="records")
    # paired difference vs EDF (same seeds)
    edf = cmp_[cmp_.method == "EDF"].set_index("seed")
    paired = {}
    for m in METHODS:
        if m == "EDF":
            continue
        other = cmp_[cmp_.method == m].set_index("seed")
        d_on = (other["on_time_rate"] - edf["on_time_rate"]).dropna().to_numpy()
        d_tard = (other["total_tardiness_h"] - edf["total_tardiness_h"]).dropna().to_numpy()
        mo, co = _ci(d_on)
        mt, ct = _ci(d_tard)
        paired[m] = {"on_time_diff_pp": 100 * mo, "on_time_ci95_pp": 100 * co,
                     "tardiness_diff_h": mt, "tardiness_ci95_h": ct,
                     "seeds_better": int((d_on > 1e-12).sum()), "seeds_worse": int((d_on < -1e-12).sum()),
                     "n": int(len(d_on))}
    out["paired_vs_edf"] = paired
    milp = cmp_[cmp_.method == "MILP"]
    if "solve_s_mean" in milp:
        out["milp_solver"] = {"solve_s_mean": float(milp["solve_s_mean"].mean()),
                              "solve_s_max": float(milp["solve_s_max"].max()),
                              "solves_per_month": float(milp["n_solves"].mean()),
                              "not_optimal_solves": int(milp["solve_not_optimal"].sum())}
    # robustness
    rob = pd.concat([df[df.experiment == "robustness"],
                     cmp_[cmp_.method.isin(["EDF", "MILP", "RL"])]])
    rob = rob.assign(prediction=rob["mode"] + rob["level"].map(lambda v: f" ±{int(v * 100)}%" if v else ""))
    out["robustness"] = rob.groupby(["prediction", "method"])["on_time_rate"].mean().unstack().reset_index() \
        .to_dict(orient="records")
    # capacity curve
    cap = pd.concat([df[df.experiment == "capacity"], cmp_[cmp_.method.isin(["EDF", "MILP", "RL"])]])
    curve = cap.groupby(["method", "licenses"])[["on_time_rate", "total_tardiness_h", "total_cost",
                                                  "utilization"]].mean().reset_index()
    out["capacity_curve"] = curve.to_dict(orient="records")
    best = curve.loc[curve.groupby("method")["total_cost"].idxmin()]
    out["min_cost_licenses"] = {r.method: {"licenses": int(r.licenses), "on_time_rate": float(r.on_time_rate),
                                           "total_cost": float(r.total_cost)} for r in best.itertuples()}
    # development cost
    import inspect
    from .schedulers import milp as milp_mod, rl as rl_mod

    def loc(obj):
        src = inspect.getsource(obj)
        if '"""' in src:   # drop the docstring
            head, _, rest = src.partition('"""')
            src = head + rest.partition('"""')[2]
        return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))

    pol = json.loads((RESULTS / "rl_policy.json").read_text())
    out["dev_cost"] = {"EDF": {"lines_of_code": loc(EDFScheduler), "train_s": 0},
                       "MILP": {"lines_of_code": loc(milp_mod), "train_s": 0},
                       "RL": {"lines_of_code": loc(rl_mod), "train_s": round(pol["train_seconds"])}}
    out["n_eval_seeds"] = int(cmp_["seed"].nunique())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-train", action="store_true", help="reuse results/rl_policy.json")
    args = ap.parse_args(argv)
    RESULTS.mkdir(exist_ok=True)
    seeds = EVAL_SEEDS[:3] if args.quick else EVAL_SEEDS
    model = step_runtime_model()
    if not (args.skip_train and (RESULTS / "rl_policy.json").exists()):
        step_train_rl(model, args.quick)
    df = step_simulations(seeds, args.procs)
    step_lookahead(model, args.quick)
    summary = summarize(df)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["paired_vs_edf"], indent=1))


if __name__ == "__main__":
    main()
