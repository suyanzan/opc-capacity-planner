"""Build the figures (results/figures/*.png) and a self-contained HTML dashboard
(results/report.html) from the files written by experiments.py.

    python -m opcsim.report
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

# Fixed categorical order (validated reference palette); colour follows the method, never its rank.
COLORS = {"EDF": "#257de0", "MILP": "#f47230", "RL": "#00b894", "MILP-rescue24": "#f2a600", "FIFO": "#8c8c8c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "legend.frameon": False,
    "figure.dpi": 110, "savefig.bbox": "tight",
})


def _save(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / f"{name}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_runtime(pred: pd.DataFrame, ev: dict) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(pred["true_work"], pred["p50"], s=10, alpha=0.45, color=COLORS["EDF"], linewidths=0)
    lo, hi = pred["true_work"].min() * 0.8, pred["true_work"].max() * 1.2
    ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Actual CPU-hours"); ax.set_ylabel("Predicted CPU-hours (P50)")
    ax.set_title(f"Runtime model: MAPE {ev['mape_model']:.0%} "
                 f"(rule of thumb {ev['mape_rule_of_thumb']:.0%})", loc="left")
    return _save(fig, "runtime_model")


def fig_comparison(table: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    order = list(table["method"])
    for ax, col, title, fmt in [
        (axes[0], "on_time_rate", "On-time T/Os (higher is better)", "{:.1%}"),
        (axes[1], "total_tardiness_h", "Total lateness, hours per month (lower is better)", "{:,.0f}"),
    ]:
        vals = table[col].to_numpy()
        labels = [m.replace("MILP-rescue24", "MILP\n(rescue 24h)") for m in order]
        bars = ax.bar(labels, vals, color=[COLORS[m] for m in order], width=0.6, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                        fontsize=9, color=TEXT, xytext=(0, 2), textcoords="offset points")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if col == "on_time_rate":
            ax.set_ylim(max(0, vals.min() - 0.08), 1.0)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    return _save(fig, "method_comparison")


def fig_robustness(rob: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    levels = [("oracle", 0), ("uniform ±10%", 10), ("uniform ±20%", 20), ("uniform ±30%", 30)]
    for m in ["EDF", "MILP", "RL"]:
        ys = [float(rob.loc[rob.prediction == p, m].iloc[0]) for p, _ in levels]
        xs = [x for _, x in levels]
        ax.plot(xs, ys, marker="o", ms=6, lw=2, color=COLORS[m], label=m)
        ax.annotate(m, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    color=TEXT, fontsize=9)
    ax.set_xticks([0, 10, 20, 30]); ax.set_xticklabels(["exact", "±10%", "±20%", "±30%"])
    ax.set_xlabel("Error on CPU-hour prediction")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_xlim(-2, 36)
    ax.set_title("On-time rate vs. prediction error", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    return _save(fig, "robustness")


def fig_capacity(curve: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in ["EDF", "MILP", "RL"]:
        c = curve[curve.method == m].sort_values("licenses")
        axes[0].plot(c.licenses, c.on_time_rate, marker="o", ms=5, lw=2, color=COLORS[m], label=m)
        axes[1].plot(c.licenses, c.total_cost / 1000, marker="o", ms=5, lw=2, color=COLORS[m], label=m)
        k = c.total_cost.idxmin()
        axes[1].scatter([c.loc[k, "licenses"]], [c.loc[k, "total_cost"] / 1000], s=90, facecolors="none",
                        edgecolors=COLORS[m], linewidths=2, zorder=5)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_title("On-time rate by license level", loc="left")
    axes[1].set_title("Monthly cost (licenses + lateness penalties), k units", loc="left")
    for ax in axes:
        ax.set_xlabel("Licenses (CPUs)")
        ax.legend()
    axes[1].annotate("circle = cheapest level", xy=(0.98, 0.95), xycoords="axes fraction", ha="right",
                     fontsize=8, color=TEXT2)
    return _save(fig, "capacity_curve")


def fig_lookahead(la: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for m in ["EDF", "MILP"]:
        c = la[la.scheduler == m]
        axes[0].plot(c.licenses, c.on_time_rate, marker="o", ms=5, lw=2, color=COLORS[m], label=m)
        axes[1].plot(c.licenses, c.total_cost_mean / 1000, marker="o", ms=5, lw=2, color=COLORS[m], label=m)
    axes[0].axhline(0.95, color=TEXT2, lw=1, ls="--")
    axes[0].annotate("95% target", xy=(la.licenses.max(), 0.95), xytext=(0, -12), textcoords="offset points",
                     fontsize=8, color=TEXT2, ha="right")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_title("Next 30 days: expected on-time rate", loc="left")
    axes[1].set_title("Next 30 days: expected cost, k units", loc="left")
    for ax in axes:
        ax.set_xlabel("Licenses (CPUs)")
        ax.legend()
    return _save(fig, "lookahead")


def fig_rl(policy: dict) -> Path:
    h = [e for e in policy["history"] if "validation_score" in e]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot([e["iteration"] for e in h], [e["validation_score"] for e in h], marker="o", ms=4, lw=2,
            color=COLORS["RL"])
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Validation reward (higher is better)")
    ax.set_title("RL training: validation reward", loc="left")
    return _save(fig, "rl_training")


# ------------------------------------------------------------------ html

def _img(p: Path, alt: str) -> str:
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">'


def _table(df: pd.DataFrame, fmt: dict) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        cells = ""
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            cells += f"<td>{f.format(v) if f and isinstance(v, (int, float, np.number)) else html.escape(str(v))}</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#191919;max-width:1080px;
margin:32px auto;padding:0 20px;line-height:1.5;background:#fff}
h1{font-size:24px;margin-bottom:4px} h2{font-size:18px;margin-top:36px;border-bottom:1px solid #e6e6e6;
padding-bottom:6px} .sub{color:#666} img{max-width:100%;height:auto;display:block;margin:12px 0}
table{border-collapse:collapse;font-size:13px;margin:8px 0 4px} th,td{padding:5px 10px;border-bottom:1px solid
#eee;text-align:right} th:first-child,td:first-child{text-align:left} th{color:#666;font-weight:600}
.kpis{display:flex;gap:16px;flex-wrap:wrap;margin:18px 0} .kpi{border:1px solid #e6e6e6;border-radius:8px;
padding:12px 16px;min-width:190px} .kpi b{display:block;font-size:22px} .kpi span{color:#666;font-size:12px}
.note{color:#666;font-size:13px}
"""


def build() -> Path:
    s = json.loads((RESULTS / "summary.json").read_text())
    ev = json.loads((RESULTS / "runtime_model.json").read_text())
    pred = pd.read_csv(RESULTS / "runtime_predictions.csv")
    pol = json.loads((RESULTS / "rl_policy.json").read_text())
    la = pd.read_csv(RESULTS / "lookahead_demo.csv")
    rec = json.loads((RESULTS / "lookahead_recommendation.json").read_text())
    table = pd.DataFrame(s["comparison"])
    rob = pd.DataFrame(s["robustness"])
    curve = pd.DataFrame(s["capacity_curve"])

    figs = {
        "runtime": fig_runtime(pred, ev), "comparison": fig_comparison(table), "robustness": fig_robustness(rob),
        "capacity": fig_capacity(curve), "lookahead": fig_lookahead(la), "rl": fig_rl(pol),
    }
    p = s["paired_vs_edf"]
    best = max(["MILP", "MILP-rescue24", "RL"], key=lambda m: p[m]["on_time_diff_pp"])
    cheapest = table.loc[table["total_cost"].idxmin(), "method"]
    la_rec = rec["recommendation"]["EDF"]
    kpis = [
        (f"{ev['mape_model']:.0%}", f"runtime MAPE (rule of thumb {ev['mape_rule_of_thumb']:.0%})"),
        (f"{p[best]['on_time_diff_pp']:+.1f} pp", f"on-time vs EDF, best method ({best})"),
        (cheapest, "lowest monthly cost incl. lateness, at 3,800 licenses"),
        (f"{la_rec['licenses_for_target']:,} / {la_rec['min_cost_licenses']:,}",
         "next 30 days (EDF): licenses for 95% on-time / cheapest level"),
    ]
    kpi_html = "".join(f'<div class="kpi"><b>{html.escape(str(a))}</b><span>{html.escape(b)}</span></div>'
                       for a, b in kpis)
    pct, h0, n0 = "{:.1%}", "{:,.0f}", "{:,.1f}"
    paired_df = pd.DataFrame([{"method": m, "on-time Δ vs EDF (pp)": v["on_time_diff_pp"],
                               "± 95% CI": v["on_time_ci95_pp"], "lateness Δ (h)": v["tardiness_diff_h"],
                               "seeds better / worse": f"{v['seeds_better']} / {v['seeds_worse']}"}
                              for m, v in p.items()])
    cmp_df = table.rename(columns={"on_time_rate": "on-time", "weighted_on_time_rate": "weighted on-time",
                                   "hot_on_time_rate": "hot on-time", "n_late": "late T/Os",
                                   "total_tardiness_h": "lateness (h)", "utilization": "utilization",
                                   "decision_ms_mean": "ms / decision", "total_cost": "cost"})
    cmp_fmt = {"on-time": pct, "weighted on-time": pct, "hot on-time": pct, "late T/Os": n0,
               "lateness (h)": h0, "utilization": pct, "ms / decision": "{:.2f}", "cost": h0}
    rob_fmt = {c: pct for c in rob.columns if c != "prediction"}
    la_show = la[["scheduler", "licenses", "on_time_rate", "late_tapeouts_mean", "p_any_hot_late",
                  "total_cost_mean"]]
    dev = pd.DataFrame([{"method": k, **v} for k, v in s["dev_cost"].items()])
    solver = s.get("milp_solver", {})

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OPC compute capacity planner — results</title><style>{CSS}</style></head><body>
<h1>OPC compute capacity planner — results</h1>
<p class="sub">Synthetic data · {s['n_eval_seeds']} evaluation months per configuration · L22/L28 new tape-outs,
license pool = CPUs</p>
<div class="kpis">{kpi_html}</div>

<h2>1 · Which scheduler delivers more tape-outs on time?</h2>
{_img(figs['comparison'], 'Bar charts of on-time rate and lateness per scheduler')}
{_table(cmp_df, cmp_fmt)}
<p>Paired against EDF on the same months:</p>
{_table(paired_df, {"on-time Δ vs EDF (pp)": "{:+.2f}", "± 95% CI": "{:.2f}", "lateness Δ (h)": "{:+,.0f}"})}
<p class="note">MILP solves per month: {solver.get('solves_per_month', 0):.0f};
mean solve {solver.get('solve_s_mean', 0) * 1000:.0f} ms, worst {solver.get('solve_s_max', 0):.2f} s;
non-optimal solves: {solver.get('not_optimal_solves', 0)}.</p>

<h2>2 · How much does prediction error hurt?</h2>
{_img(figs['robustness'], 'Line chart of on-time rate against prediction error for EDF, MILP and RL')}
{_table(rob, rob_fmt)}

<h2>3 · How many licenses should we run?</h2>
{_img(figs['capacity'], 'On-time rate and monthly cost by license level for each scheduler')}
{_table(pd.DataFrame([{'method': k, **v} for k, v in s['min_cost_licenses'].items()]),
        {'on_time_rate': pct, 'total_cost': h0, 'licenses': '{:,.0f}'})}

<h2>4 · 30-day look-ahead (decision tool demo)</h2>
<p>Queue on day 20 of evaluation month 0 ({rec['queue_size']} T/Os waiting), forecast {html.escape(rec['surge'])}.</p>
{_img(figs['lookahead'], 'Expected on-time rate and cost by license level over the next 30 days')}
{_table(la_show, {'on_time_rate': pct, 'late_tapeouts_mean': n0, 'p_any_hot_late': pct,
                  'total_cost_mean': h0, 'licenses': '{:,.0f}'})}

<h2>5 · Runtime (CPU-hour) model</h2>
{_img(figs['runtime'], 'Scatter of predicted against actual CPU-hours')}
<p>P10–P90 band coverage on the test set: {ev['p10_p90_coverage']:.0%} (target 80%).</p>

<h2>6 · RL training and development cost</h2>
{_img(figs['rl'], 'RL validation reward over training iterations')}
{_table(dev, {})}
<p class="note">All numbers come from synthetic data; the cost model (1 unit per license-day; 1,500 per late
normal T/O plus 30 per hour late; ×3 for a hot lot) is a placeholder to be replaced with real figures.</p>
</body></html>"""
    out = RESULTS / "report.html"
    out.write_text(doc)
    return out


if __name__ == "__main__":
    print(build())
