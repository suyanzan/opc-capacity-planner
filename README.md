# OPC Compute Capacity Planner

**Predict how many CPU-hours each new tape-out needs, schedule OPC jobs against their due dates, and decide how many EDA licenses to run over the next 30 days.**

This project is based on my day-to-day work scheduling OPC (optical proximity correction) compute in a mask shop. Every day a few new L22 and L28 tape-outs (T/Os) arrive. Each one becomes a large OPC job that has to finish before its mask due date. The jobs share a fixed pool of EDA licenses (one license = one CPU). When the queue cannot make its dates, I have to look 30 days ahead and decide whether to raise the license level.

**All data in this repository is synthetic.** The generator reproduces the *shape* of the problem: tight due dates, about 90% load, a minority of hot lots, and job sizes driven by design features. It contains no real fab data, recipes or numbers.

![Method comparison](results/figures/method_comparison.png)

## Results at a glance

Evaluated on 30 independent synthetic months (about 240 T/Os each) at 3,800 licenses. The seeds are disjoint from everything used for tuning or training.

| Scheduler | On-time T/Os | Hot lots on time | Late T/Os / month | Lateness (h / month) | Cost / month* | ms per decision |
|---|---|---|---|---|---|---|
| FIFO (reference) | 91.3% | 65.0% | 21.3 | 262 | 208k | <0.01 |
| EDF (earliest deadline first) | 95.8% | 92.3% | 10.2 | 91 | 149k | <0.01 |
| **MILP** (rolling-horizon optimisation) | **98.2%** | 93.7% | **4.5** | 491 | 165k | 2.0 |
| MILP + 24 h rescue rule | 97.4% | 92.9% | 6.4 | 244 | 152k | 2.1 |
| **RL** (policy gradient) | 96.9% | **95.1%** | 7.5 | 155 | **144k** | 0.02 |

\*Synthetic cost model: 1 unit per license-day, plus 1,500 per late normal T/O and 30 per hour late. A hot lot counts 3×. Replace these with real figures before using them for a decision.

**What the numbers say**

1. **The best scheduler depends on the objective.**
   - If you count on-time T/Os, MILP wins: +2.3 pp vs EDF (95% CI ±1.7 pp), less than half the late T/Os.
   - If lateness hours also cost money, RL is cheapest: +1.1 pp on-time (±1.0 pp), the best hot-lot rate, and only +64 h/month of lateness.
   - EDF still has the lowest total lateness.
2. **The MILP achieves its on-time count by triage.** It knowingly gives up on T/Os that would drag several others late. That is exactly why its lateness is 5× EDF's: the given-up T/Os wait. A "rescue after 24 h past due" rule halves that lateness and keeps two-thirds of the gain.
3. **Under overload the difference is dramatic.** At 3,200 licenses (about 106% load), EDF delivers 59.6% on time, RL 71.6% and MILP 95.2%. EDF cascades: every T/O is a little late. The MILP sacrifices a few to save the rest.
4. **Prediction error hardly moves daily scheduling.** Going from exact CPU-hours to ±30% error costs at most 0.6 pp for any method, because every method re-plans every hour and runs jobs at full width. The runtime model matters far more for *capacity* decisions, where its 16% error (vs 61% for a per-layer rule of thumb) sets the error bars.
5. **Some hot lots are lost before scheduling starts.** 4.7% of hot lots need more hours at full parallel width than their due window allows. No scheduler and no license level can save them. That is a turnaround-rule question, not a capacity one.

## How it fits together

```mermaid
flowchart LR
    A[New T/Os<br/>L22 / L28 + design features] --> B[Runtime model<br/>CPU-hours P10 / P50 / P90]
    B --> C{Scheduler<br/>every hour}
    C -->|EDF| D[Simulator<br/>license pool = CPUs]
    C -->|MILP| D
    C -->|RL| D
    D --> E[On-time, lateness,<br/>utilisation, cost]
    B --> F[30-day look-ahead<br/>Monte Carlo per license level]
    F --> G[License recommendation]
    E --> H[Dashboard + assistant]
    G --> H
```

## The pieces

### 1. Demand generator (`opcsim/demand.py`)
- T/Os arrive during working hours: Poisson, 5/day for L28 and 3/day for L22.
- Each T/O carries a layer count, die area, pattern density and OPC recipe.
- Its *true* CPU-hours follow from those features plus 18% irreducible lognormal noise.
- Due dates are 48 h (L28) or 72 h (L22) after arrival; hot lots (15%) get 24 h / 30 h and weight 3.
- One job can use at most 800 (L28) or 1,000 (L22) CPUs at once.

### 2. Runtime model (`opcsim/runtime_model.py`)
Gradient-boosted trees on log(CPU-hours), with a P10–P90 band from split-conformal calibration.

| | Value |
|---|---|
| MAPE on 1,000 held-out T/Os | **16.3%** (median 14.0%) |
| Rule of thumb (mean CPU-hours per layer × layers) | 61.5% |
| P10–P90 coverage (target 80%) | 79.2% |
| Most important feature | die area, then recipe |

The noise built into the data alone gives about 12% median error, so the model (14%) is close to the best achievable.

![Runtime model](results/figures/runtime_model.png)

### 3. Schedulers (`opcsim/schedulers/`)
All schedulers make the same decision every hour: how many licenses each waiting job gets. They see only the *predicted* CPU-hours, never the truth.

- **FIFO / EDF.** Sort the queue, then give licenses in order, each job up to its parallel width.
- **MILP** (`milp.py`), solved with HiGHS through `scipy.optimize.milp`.
  - It re-plans whenever a T/O arrives and at least every 4 h, over a 96 h horizon in 2 h slots.
  - Variables: CPU-hours per job per slot, plus a binary "on time" flag per job.
  - Objective: maximise weighted on-time T/Os, with a small tie-break that favours doing work early. The tie-break is stronger for T/Os that can no longer make their date.
  - Execution: the T/Os the plan can deliver run first, earliest deadline first, at full width.
  - About 280 solves per month: 4.7 ms on average, 0.34 s at worst, all proven optimal.
- **RL** (`rl.py`), REINFORCE in plain numpy.
  - A linear score over 7 job features (slack, time to due, remaining run time, hot, node, "cannot make it any more", waiting time) ranks the queue each hour.
  - Training samples rankings from a Plackett–Luce policy, with a per-hour batch baseline over shared demand seeds.
  - Training takes 80 s. The checkpoint is chosen on separate validation seeds; validation reward peaked at iteration 75 of 400.
  - The learned weights read like a rule a planner could write down: earliest deadline first, prefer jobs that finish soon, boost hot lots, de-prioritise T/Os that can no longer make it.

Settings were chosen on development seeds 500–509, never on the evaluation seeds. For example, the MILP plans on P50 rather than P90 and runs jobs at full width rather than following the plan's exact CPU-hours.

### 4. Capacity planning
**License sweep.** 30 months for each license level from 3,200 to 4,800:

![Capacity curve](results/figures/capacity_curve.png)

| Scheduler | Cheapest license level | On-time there |
|---|---|---|
| EDF | 4,000 | 98.1% |
| RL | 4,000 | 98.1% |
| MILP | 4,200 | 98.8% |

**30-day look-ahead** (`opcsim/capacity.py`). This is the decision I actually make. It starts from today's queue and the forecast for the next 30 days.
- Queued jobs get their true CPU-hours drawn from the model's error band.
- Future T/Os are drawn from the demand model, optionally with a surge.
- Every license level is simulated on the same scenarios, so the differences between levels are not sampling noise.

In the demo, the queue is taken on day 20 and arrivals rise by 30% on days 8–17 of the next 30.
- **With EDF, 4,200 licenses reach 95% on time, and 4,400 is the cheapest level.** The current level is 3,800.
- The MILP reaches 95% with only 3,600 licenses, but its given-up T/Os then accumulate about 3,000 h of lateness, so it is not the cheaper option.

![Look-ahead](results/figures/lookahead.png)

### 5. Scheduling assistant (`opcsim/assistant.py`)
Questions in Chinese or English are answered by tools that run the simulator. Nothing is generated from thin air.

```text
$ python -m opcsim.assistant "明天 L28 的 T/O 會不會 delay？"
day 20 08:00，用 MILP 排程、License 3800 顆，模擬 20 種情境：
沒有 T/O 的延遲機率達到 20%，應該來得及。
  #161 L28  due day 21 15:00  P(late) 0%  median finish day 20 21:00
  ...
```

Tools: `queue_status`, `delay_risk` (Monte Carlo), `recommend_licenses` (30-day look-ahead).
- The default front end is an offline keyword router.
- `--llm` switches to Claude with tool use. This needs the `anthropic` package and an API key. The tool loop is unit-tested with a stand-in client.

### 6. Dashboard and web app
`python -m opcsim.report` writes `results/report.html`, a self-contained page with every chart and table above.

`python -m opcsim.webapp` serves the dashboard at `/` and the assistant at `/assistant` (JSON at `/api/ask?q=...`). It uses only the standard library and is deployed on Render from the `Dockerfile`. Set `APP_PASSWORD` to put every page except `/api/health` behind a password. The web assistant schedules with EDF by default (`ASSISTANT_SCHEDULER=MILP` to change), because the MILP look-ahead takes minutes on a small instance.

## Reproduce

```bash
git clone https://github.com/suyanzan/opc-capacity-planner && cd opc-capacity-planner
pip install -r requirements.txt
python -m pytest                      # 17 tests, ~3 s
python -m opcsim.experiments          # full run: ~15 min on 2 cores (add --quick for a 3-minute smoke run)
python -m opcsim.report               # figures + results/report.html
```

Seed discipline:

| Seeds | Used for |
|---|---|
| 0–29 | Evaluation; every number above comes from these |
| 500–509 | Development; MILP settings were chosen here |
| 700–709 | RL validation; picks the checkpoint |
| 1000–1999 | RL training |
| 101 / 202 | Runtime model: training history / test set |

## Modelling choices and limits

- **Malleable jobs.** A job can use any number of licenses up to its width, and that number can change every hour. Real OPC jobs split into many sub-jobs on LSF, so this is close but not exact. Licenses freed mid-hour wait until the next hour.
- **One license = one CPU, no queue overhead, no failures or re-runs.**
- **The cost model is a placeholder.** The ranking between MILP and RL flips depending on how much an hour of lateness costs relative to a late T/O.
- **Tool substitutions.** The environment this was built in had no package installs, so:

  | Built with | Swap-in planned | How easy |
  |---|---|---|
  | scipy/HiGHS MILP | OR-Tools CP-SAT | same model, drop-in `_solve` |
  | scikit-learn HistGradientBoosting | LightGBM | same algorithm family |
  | numpy REINFORCE | Stable-Baselines3 PPO with a neural policy | new policy class |
  | static HTML | Streamlit | new front end |

## Next steps
- Calibrate the generator and cost model against real (anonymised) history.
- Train RL with a cost-aware reward and a richer policy, then compare it with MILP-rescue across the license sweep.
- Model LSF fair-share and job splitting explicitly.
- Add hot-lot feasibility alerts at T/O intake, so a T/O that cannot make its date is flagged before scheduling starts.

## Repository layout

```
opcsim/
  config.py          scenario + cost parameters (synthetic)
  demand.py          T/O generator, history for training
  runtime_model.py   CPU-hour prediction + conformal band
  simulator.py       hour-by-hour license-pool simulator + metrics
  schedulers/        edf.py (EDF, FIFO), milp.py, rl.py
  capacity.py        30-day Monte Carlo look-ahead
  experiments.py     every experiment -> results/
  report.py          figures + HTML dashboard
  assistant.py       natural-language assistant (router or Claude tool use)
  webapp.py          dashboard + assistant over HTTP (standard library)
tests/               17 unit tests
results/             outputs (CSV, JSON, figures, report.html)
```
