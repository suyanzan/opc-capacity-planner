import math
from types import SimpleNamespace

import numpy as np
import pytest

from opcsim.assistant import FarmState, ask, ask_llm, route
from opcsim.capacity import lookahead
from opcsim.config import DEFAULT, PredictionNoise
from opcsim.demand import Job, generate_jobs, history
from opcsim.runtime_model import RuntimeModel
from opcsim.schedulers.edf import EDFScheduler, FIFOScheduler
from opcsim.schedulers.milp import MILPScheduler
from opcsim.schedulers.rl import RLScheduler, train_rl
from opcsim.simulator import Scheduler, metrics, simulate


def job(jid, arrival, deadline, work, cap=100, hot=False, node="L28"):
    return Job(job_id=jid, node=node, arrival_h=arrival, deadline_h=deadline, hot=hot,
               weight=3.0 if hot else 1.0, max_cpus=cap, true_work=work, pred_work=work, pred_p90=work * 1.2,
               features={"node": node, "layers": 30, "die_area_mm2": 100.0, "pattern_density": 0.5,
                         "recipe": "standard"})


@pytest.fixture(scope="module")
def model():
    return RuntimeModel.fit(history(1500, seed=101))


# ---------------------------------------------------------------- demand
def test_demand_is_reproducible_and_sane():
    a, b = generate_jobs(3), generate_jobs(3)
    assert [j.true_work for j in a] == [j.true_work for j in b]
    assert all(j.deadline_h > j.arrival_h for j in a)
    assert all(j.true_work > 0 for j in a)
    share_hot = np.mean([j.hot for s in range(5) for j in generate_jobs(s)])
    assert 0.08 < share_hot < 0.25


# ---------------------------------------------------------------- simulator
def test_single_job_finishes_exactly_when_its_work_is_done():
    res = simulate([job(0, 0, 50, 1000, cap=100)], EDFScheduler(), licenses=1000)
    assert res.jobs[0].finish_h == pytest.approx(10.0)


def test_simulator_rejects_over_allocation():
    class Greedy(Scheduler):
        def allocate(self, t, active):
            return {j.job_id: j.max_cpus for j in active}

    with pytest.raises(ValueError):
        simulate([job(0, 0, 50, 1000), job(1, 0, 50, 1000)], Greedy(), licenses=150)


def test_schedulers_never_see_true_work():
    # the job is twice as big as predicted: it still finishes, just later
    j = job(0, 0, 100, 2000, cap=100)
    j.pred_work = 1000
    res = simulate([j], EDFScheduler(), licenses=100)
    assert res.jobs[0].finish_h == pytest.approx(20.0)


def test_edf_beats_fifo_on_deadlines():
    jobs = [job(0, 0, 40, 1000), job(1, 1, 12, 1000)]
    edf = metrics(simulate(jobs, EDFScheduler(), licenses=100))
    fifo = metrics(simulate(jobs, FIFOScheduler(), licenses=100))
    assert edf["n_late"] < fifo["n_late"]


# ---------------------------------------------------------------- MILP
def test_milp_gives_up_one_tapeout_to_save_two():
    # A needs the whole pool until hour 10; B and C each need 5 hours and are due at hour 11.
    # EDF serves A first and makes B and C late; the MILP drops A and delivers B and C.
    jobs = [job(0, 0, 10, 1000), job(1, 0, 11, 500), job(2, 0, 11, 500)]
    edf = metrics(simulate(jobs, EDFScheduler(), licenses=100))
    mip = metrics(simulate(jobs, MILPScheduler(), licenses=100))
    assert edf["n_late"] == 2
    assert mip["n_late"] == 1


def test_milp_respects_weights():
    # same as above but A is a hot lot (weight 3 > 1 + 1): now A should be protected
    jobs = [job(0, 0, 10, 1000, hot=True), job(1, 0, 11, 500), job(2, 0, 11, 500)]
    res = simulate(jobs, MILPScheduler(), licenses=100)
    a = next(j for j in res.jobs if j.job_id == 0)
    assert a.finish_h <= a.deadline_h + 1e-9


# ---------------------------------------------------------------- RL
def test_rl_greedy_policy_follows_scores():
    # weight only on "due_in_days" with a negative sign = earliest deadline first
    theta = np.array([0, -1.0, 0, 0, 0, 0, 0])
    jobs = [job(0, 0, 40, 1000), job(1, 1, 12, 1000)]
    rl = metrics(simulate(jobs, RLScheduler(theta), licenses=100))
    edf = metrics(simulate(jobs, EDFScheduler(), licenses=100))
    assert rl["n_late"] == edf["n_late"]


def test_rl_training_runs(model):
    log = train_rl(lambda js, s: model.annotate(js), iterations=2, batch=2, episode_days=3)
    assert len(log.theta) == 7 and len(log.history) == 2


# ---------------------------------------------------------------- runtime model
def test_runtime_model_accuracy_and_calibration(model):
    ev = model.evaluate(history(500, seed=202))
    assert ev["mape_model"] < 0.25
    assert ev["mape_model"] < ev["mape_rule_of_thumb"]
    assert 0.7 < ev["p10_p90_coverage"] < 0.9


def test_prediction_noise_modes(model):
    jobs = generate_jobs(1)
    oracle = model.annotate(generate_jobs(1), PredictionNoise("oracle"))
    assert all(j.pred_work == j.true_work for j in oracle)
    noisy = model.annotate(jobs, PredictionNoise("uniform", 0.2), seed=1)
    ratio = np.array([j.pred_work / j.true_work for j in noisy])
    assert ratio.min() >= 0.8 - 1e-9 and ratio.max() <= 1.2 + 1e-9


# ---------------------------------------------------------------- capacity
def test_more_licenses_never_hurt_on_average(model):
    queue = model.annotate(generate_jobs(0, DEFAULT.with_(days=1)))
    tab = lookahead(queue, 20.0, model, [3000, 3800, 4600], EDFScheduler, horizon_days=5, n_scenarios=3)
    on_time = tab["on_time_rate"].to_numpy()
    assert on_time[0] <= on_time[1] + 1e-9 <= on_time[2] + 2e-9
    assert (np.diff(tab["license_cost"]) > 0).all()


# ---------------------------------------------------------------- assistant
def test_router():
    assert route("明天 L28 的 T/O 會不會 delay？") == ("delay_risk", {"node": "L28", "day_offset": 1})
    assert route("未來 30 天 License 要加幾顆？")[0] == "recommend_licenses"
    assert route("目前排程狀態")[0] == "queue_status"


def test_assistant_answers_from_tools(model):
    state = FarmState([job(0, 0, 30, 2000)], now_h=8.0, licenses=1000, model=model, scheduler="EDF")
    out = ask("明天會不會 delay", state)
    assert "#0" in out and "P(late)" in out


def test_llm_tool_loop_with_fake_client(model):
    state = FarmState([job(0, 0, 30, 2000)], now_h=8.0, licenses=1000, model=model, scheduler="EDF")
    calls = []

    class FakeMessages:
        def create(self, **kw):
            calls.append(kw)
            if len(calls) == 1:
                return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t1", name="queue_status",
                                                                input={})])
            tool_result = kw["messages"][-1]["content"][0]["content"]
            assert '"waiting": 1' in tool_result
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="1 T/O waiting.")])

    answer = ask_llm("what is waiting?", state, client=SimpleNamespace(messages=FakeMessages()))
    assert answer == "1 T/O waiting." and len(calls) == 2
