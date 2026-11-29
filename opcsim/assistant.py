"""Scheduling assistant: answers questions such as
"明天 L28 的 T/O 會不會 delay？" or "How many licenses do we need next month?"

Three tools do the actual work (they call the simulator, nothing is made up):
    queue_status        what is waiting now
    delay_risk          Monte Carlo: chance each queued T/O due in a window ends up late
    recommend_licenses  30-day look-ahead over license levels

Two front ends pick the tool:
    * a keyword router (default, works offline, Chinese or English);
    * an LLM with tool use (--llm), via the Anthropic API, when the `anthropic`
      package and an ANTHROPIC_API_KEY are available.

    python -m opcsim.assistant "明天 L28 的 T/O 會不會 delay？"
    python -m opcsim.assistant --llm "Do we need more licenses for the next 30 days?"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .capacity import lookahead, recommend, sample_true_remaining, snapshot
from .config import DEFAULT, ScenarioConfig
from .demand import Job, generate_jobs
from .runtime_model import RuntimeModel
from .schedulers.edf import EDFScheduler
from .schedulers.milp import MILPScheduler
from .simulator import simulate

ROOT = Path(__file__).resolve().parent.parent
SCHEDULERS = {"EDF": EDFScheduler, "MILP": MILPScheduler}


@dataclass
class FarmState:
    queue: list[Job]
    now_h: float
    licenses: int
    model: RuntimeModel
    scheduler: str = "MILP"
    cfg: ScenarioConfig = DEFAULT


def demo_state(model: RuntimeModel | None = None, scheduler: str = "MILP") -> FarmState:
    """The queue on day 20, 08:00 of evaluation month 0 (synthetic)."""
    if model is None:
        with open(ROOT / "results" / "runtime_model.pkl", "rb") as f:
            model = pickle.load(f)
    jobs = model.annotate(generate_jobs(0))
    now = 20 * 24 + 8
    return FarmState(snapshot(jobs, EDFScheduler(), DEFAULT.licenses, now), now, DEFAULT.licenses, model, scheduler)


def _clock(h: float) -> str:
    return f"day {int(h // 24)} {int(h % 24):02d}:00"


# ------------------------------------------------------------------ tools

def queue_status(state: FarmState) -> dict:
    rows = []
    for j in sorted(state.queue, key=lambda j: j.deadline_h):
        rem = max(j.pred_work - j.done_work, 0.0)
        rows.append({"job_id": j.job_id, "node": j.node, "hot": j.hot, "due": _clock(j.deadline_h),
                     "hours_to_due": round(j.deadline_h - state.now_h, 1),
                     "predicted_remaining_cpu_h": round(rem),
                     "min_hours_at_full_width": round(rem / j.max_cpus, 1)})
    return {"now": _clock(state.now_h), "licenses": state.licenses, "waiting": len(rows), "tapeouts": rows}


def delay_risk(state: FarmState, node: str | None = None, day_offset: int | None = 1,
               n_scenarios: int = 20, seed: int = 0) -> dict:
    """Chance that each queued T/O (optionally one node, optionally due on a given day) finishes late.

    day_offset: 0 = due today, 1 = due tomorrow, None = any due date.
    """
    today = int(state.now_h // 24)
    lo, hi = -np.inf, np.inf
    if day_offset is not None:
        lo, hi = (today + day_offset) * 24.0, (today + day_offset + 1) * 24.0
    targets = [j for j in state.queue if (node is None or j.node == node) and lo <= j.deadline_h < hi]
    if not targets:
        return {"now": _clock(state.now_h), "node": node, "day_offset": day_offset, "tapeouts": [],
                "message": "no queued T/O matches"}
    first_day = int(math.ceil(state.now_h / 24.0))
    # simulate only until a day after the last target is due (later arrivals cannot matter much)
    stop_h = max(j.deadline_h for j in targets) + 24.0
    n_days = max(1, int(math.ceil((stop_h - first_day * 24.0) / 24.0)))
    late = {j.job_id: 0 for j in targets}
    finish = {j.job_id: [] for j in targets}
    for s in range(n_scenarios):
        rng = np.random.default_rng(seed * 7919 + s)
        cur = sample_true_remaining(state.queue, state.model, rng)
        new = state.model.annotate(generate_jobs(seed * 7919 + s + 1, state.cfg.with_(days=n_days),
                                                 start_id=10 ** 6, start_day=first_day))
        res = simulate(cur + new, SCHEDULERS[state.scheduler](), state.licenses, state.cfg,
                       start_h=state.now_h, horizon_h=stop_h)
        by_id = {j.job_id: j for j in res.jobs}
        for j in targets:
            r = by_id[j.job_id]
            f = r.finish_h if r.finished else res.end_h
            finish[j.job_id].append(f)
            late[j.job_id] += int(f > r.deadline_h + 1e-9)
    rows = [{"job_id": j.job_id, "node": j.node, "hot": j.hot, "due": _clock(j.deadline_h),
             "p_late": late[j.job_id] / n_scenarios,
             "median_finish": _clock(float(np.median(finish[j.job_id])))} for j in targets]
    rows.sort(key=lambda r: -r["p_late"])
    return {"now": _clock(state.now_h), "licenses": state.licenses, "scheduler": state.scheduler,
            "node": node, "day_offset": day_offset, "scenarios": n_scenarios, "tapeouts": rows}


def recommend_licenses(state: FarmState, horizon_days: int = 30, target_on_time: float = 0.95,
                       surge_factor: float = 1.0, surge_start_day: int = 0, surge_days: int = 0,
                       options: list[int] | None = None, n_scenarios: int = 12) -> dict:
    mult = np.ones(horizon_days)
    mult[surge_start_day:surge_start_day + surge_days] = surge_factor
    options = options or list(range(3400, 5001, 200))
    tab = lookahead(state.queue, state.now_h, state.model, options, SCHEDULERS[state.scheduler],
                    horizon_days=horizon_days, n_scenarios=n_scenarios, rate_multiplier=mult, cfg=state.cfg)
    rec = recommend(tab, target_on_time)
    return {"now": _clock(state.now_h), "current_licenses": state.licenses, "scheduler": state.scheduler,
            "horizon_days": horizon_days, **rec,
            "table": tab[["licenses", "on_time_rate", "late_tapeouts_mean", "p_any_hot_late",
                          "total_cost_mean"]].round(3).to_dict(orient="records")}


TOOLS = {"queue_status": queue_status, "delay_risk": delay_risk, "recommend_licenses": recommend_licenses}

TOOL_SCHEMAS = [
    {"name": "queue_status", "description": "List the tape-outs (T/Os) waiting for OPC right now.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "delay_risk",
     "description": "Monte Carlo chance that each queued T/O finishes after its due date. "
                    "Filter by node (L22/L28) and due day (0=today, 1=tomorrow, omit for all).",
     "input_schema": {"type": "object", "properties": {
         "node": {"type": "string", "enum": ["L22", "L28"]},
         "day_offset": {"type": "integer", "minimum": 0}}}},
    {"name": "recommend_licenses",
     "description": "30-day look-ahead: on-time rate and cost for each license level, the cheapest level "
                    "and the smallest level that meets the on-time target. Optional demand surge.",
     "input_schema": {"type": "object", "properties": {
         "horizon_days": {"type": "integer"}, "target_on_time": {"type": "number"},
         "surge_factor": {"type": "number"}, "surge_start_day": {"type": "integer"},
         "surge_days": {"type": "integer"}}}},
]


# ------------------------------------------------------------------ keyword router

def route(question: str) -> tuple[str, dict]:
    q = question.lower()
    args: dict = {}
    node = re.search(r"l\s?(22|28)", q)
    if any(k in q for k in ["license", "licence", "水位", "幾顆", "多少顆", "要加", "capacity", "容量"]):
        m = re.search(r"(\d+)\s*(天|days?)", q)
        if m:
            args["horizon_days"] = int(m.group(1))
        m = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
        if m and float(m.group(1)) > 50:
            args["target_on_time"] = float(m.group(1)) / 100
        surge = re.search(r"(增加|多|up|\+)\s*(\d+)\s*%", q)
        if surge:
            args.update(surge_factor=1 + int(surge.group(2)) / 100, surge_days=args.get("horizon_days", 30))
        return "recommend_licenses", args
    if any(k in q for k in ["delay", "延遲", "延誤", "趕不上", "會不會", "來得及", "late", "準時", "on time"]):
        if node:
            args["node"] = f"L{node.group(1)}"
        if "今天" in q or "today" in q:
            args["day_offset"] = 0
        elif "後天" in q:
            args["day_offset"] = 2
        elif "明天" in q or "tomorrow" in q:
            args["day_offset"] = 1
        else:
            args["day_offset"] = None
        return "delay_risk", args
    return "queue_status", args


def _zh(text: str) -> bool:
    return bool(re.search(r"[一-鿿]", text))


def render(tool: str, out: dict, zh: bool) -> str:
    if tool == "queue_status":
        head = (f"{out['now']}，License {out['licenses']} 顆，排隊中 {out['waiting']} 個 T/O："
                if zh else f"{out['now']}, {out['licenses']} licenses, {out['waiting']} T/Os waiting:")
        lines = [f"  #{r['job_id']} {r['node']}{' HOT' if r['hot'] else ''}  due {r['due']}  "
                 f"({r['hours_to_due']} h)  ~{r['predicted_remaining_cpu_h']:,} CPU-h left" for r in out["tapeouts"]]
        return "\n".join([head] + lines)
    if tool == "delay_risk":
        if not out["tapeouts"]:
            return "沒有符合條件的 T/O 在排隊。" if zh else "No queued T/O matches."
        risky = [r for r in out["tapeouts"] if r["p_late"] >= 0.2]
        if zh:
            head = (f"{out['now']}，用 {out['scheduler']} 排程、License {out['licenses']} 顆，"
                    f"模擬 {out['scenarios']} 種情境：")
            verdict = (f"{len(risky)} 個 T/O 延遲機率 ≥ 20%。" if risky else "沒有 T/O 的延遲機率達到 20%，應該來得及。")
        else:
            head = f"{out['now']}, {out['scheduler']} with {out['licenses']} licenses, {out['scenarios']} scenarios:"
            verdict = (f"{len(risky)} T/O(s) have ≥20% chance of being late." if risky
                       else "No T/O has a 20% or higher chance of being late.")
        lines = [f"  #{r['job_id']} {r['node']}{' HOT' if r['hot'] else ''}  due {r['due']}  "
                 f"P(late) {r['p_late']:.0%}  median finish {r['median_finish']}" for r in out["tapeouts"]]
        return "\n".join([head, verdict] + lines)
    if tool == "recommend_licenses":
        tgt = out.get("licenses_for_target")
        if zh:
            head = (f"未來 {out['horizon_days']} 天（{out['scheduler']} 排程）：成本最低是 {out['min_cost_licenses']:,} 顆"
                    f"（準時率 {out['on_time_at_min_cost']:.0%}）；"
                    + (f"要達到 {out['target_on_time']:.0%} 準時率需要 {tgt:,} 顆。" if tgt else
                       f"候選水位都達不到 {out['target_on_time']:.0%} 準時率。")
                    + f" 目前是 {out['current_licenses']:,} 顆。")
        else:
            head = (f"Next {out['horizon_days']} days ({out['scheduler']}): cheapest at {out['min_cost_licenses']:,} "
                    f"licenses ({out['on_time_at_min_cost']:.0%} on time); "
                    + (f"{tgt:,} licenses for {out['target_on_time']:.0%} on time." if tgt else
                       f"no level reaches {out['target_on_time']:.0%}.")
                    + f" Current: {out['current_licenses']:,}.")
        lines = [f"  {r['licenses']:>5,}  on-time {r['on_time_rate']:.1%}  late {r['late_tapeouts_mean']:.1f}  "
                 f"P(hot late) {r['p_any_hot_late']:.0%}  cost {r['total_cost_mean']:,.0f}" for r in out["table"]]
        return "\n".join([head] + lines)
    return json.dumps(out, ensure_ascii=False, indent=1)


def ask(question: str, state: FarmState) -> str:
    tool, args = route(question)
    return render(tool, TOOLS[tool](state, **args), _zh(question))


# ------------------------------------------------------------------ LLM front end

SYSTEM = ("You are an OPC compute scheduling assistant for a mask shop. Answer only from tool results; "
          "never invent numbers. Reply in the user's language, briefly, and name the tool figures you used.")


def ask_llm(question: str, state: FarmState, client=None, model: str | None = None, max_turns: int = 4) -> str:
    """Tool-use loop. `client` is an anthropic.Anthropic() (or a stand-in with the same messages.create)."""
    if client is None:
        import anthropic  # optional dependency
        client = anthropic.Anthropic()
    model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    messages = [{"role": "user", "content": question}]
    for _ in range(max_turns):
        resp = client.messages.create(model=model, max_tokens=800, system=SYSTEM,
                                      tools=TOOL_SCHEMAS, messages=messages)
        uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if not uses:
            return "".join(getattr(b, "text", "") for b in resp.content).strip()
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for u in uses:
            out = TOOLS[u.name](state, **(u.input or {}))
            results.append({"type": "tool_result", "tool_use_id": u.id,
                            "content": json.dumps(out, ensure_ascii=False)})
        messages.append({"role": "user", "content": results})
    return "(stopped after too many tool calls)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--llm", action="store_true", help="use Claude with tool use instead of the keyword router")
    ap.add_argument("--scheduler", default="MILP", choices=list(SCHEDULERS))
    args = ap.parse_args(argv)
    state = demo_state(scheduler=args.scheduler)
    print(ask_llm(args.question, state) if args.llm else ask(args.question, state))


if __name__ == "__main__":
    main()
