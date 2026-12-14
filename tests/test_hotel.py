"""Smoke tests on the real data shipped in data/hotels.csv.gz."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel import analytics as A  # noqa: E402
from hotel.agent import Context, decision_brief, rule_based, run_agent  # noqa: E402
from hotel.data import load_bookings  # noqa: E402


@pytest.fixture(scope="module")
def ctx():
    return Context(load_bookings())


def test_data_window(ctx):
    assert ctx.m["month"].min() == pd.Timestamp("2015-07-01")
    assert ctx.m["month"].max() == pd.Timestamp("2017-08-01")
    assert len(ctx.df) > 119_000


def test_cancellation_model_direction(ctx):
    t = ctx.cancel.table.set_index("key")["odds_ratio"]
    assert t["ota"] > 1 and t["lead_30"] > 1 and t["repeat"] < 1 and t["special_req"] < 1


def test_forecast_beats_naive(ctx):
    s = ctx.scores
    assert s.iloc[0]["MAPE omzet"] < s.loc["naive", "MAPE omzet"]


def test_scenario_logic(ctx):
    f = A.forecast_hotel(ctx.mh, A.HOTELS[0], ctx.next_month, ctx.best)
    sd = ctx.late_cancel_sd(A.HOTELS[0])
    base = A.scenario(f, 0, -0.6, 0.5, 15, 0, sd)
    assert A.scenario(f, 0, -0.6, 0.3, 15, 0, sd)["net"] > base["net"]          # less OTA, less commission
    assert A.scenario(f, 0, -0.6, 0.5, 15, 6, sd)["walk_risk"] > A.scenario(f, 0, -0.6, 0.5, 15, 1, sd)["walk_risk"]


def test_brief_and_rule_based(ctx):
    for h in A.HOTELS:
        b = decision_brief(ctx, h)
        assert len(b["cards"]) == 3 and b["memo"]
    assert "Keputusan" in rule_based(ctx).text


def test_logit_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    from hotel.stats import logit
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"c": 1.0, "a": rng.normal(size=500), "b": rng.normal(size=500)})
    y = (rng.uniform(size=500) < 1 / (1 + np.exp(-(0.3 + X["a"] - 0.5 * X["b"])))).astype(int)
    ref = sm.Logit(y, X).fit(disp=0)
    ours = logit(y, X)
    assert np.allclose(ref.params, ours.params, atol=1e-6) and np.allclose(ref.bse, ours.bse, atol=1e-6)


def test_agent_tool_loop_with_fake_client(ctx):
    class FakeMessages:
        calls = 0

        def create(self, **kw):
            FakeMessages.calls += 1
            if FakeMessages.calls == 1:
                b = SimpleNamespace(type="tool_use", id="t1", name="simulate_scenario",
                                    input={"hotel": "Resort (Algarve)", "price_change_pct": 3})
                return SimpleNamespace(stop_reason="tool_use", content=[b])
            assert "scenario_net" in kw["messages"][-1]["content"][0]["content"]
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="OK")])

    res = run_agent(ctx, "test", client=SimpleNamespace(messages=FakeMessages()))
    assert res.text == "OK" and res.trace[0]["tool"] == "simulate_scenario"
