"""Hospitalization spread is learned from weekly refits over the last four seasons."""
import json

import numpy as np
import pandas as pd
import pytest

from mighte import core, models
from mighte.contract import HOSP

ANCHOR = pd.Timestamp("2026-10-03")


@pytest.fixture
def runtime(root):
    settings = json.loads((root / "tests/fixtures/settings.json").read_text())
    return core.RuntimeConfig.from_dict(settings["runtime"])


def examples(start="2018-01-06", noise=lambda dates: .1):
    """One row per location, week and horizon, with a predictable change plus noise."""
    dates = pd.date_range(start, ANCHOR, freq="W-SAT")
    frame = pd.DataFrame([(name, date, h) for name in ["Alabama", "Alaska", "US"] for date in dates for h in [1, 2]],
                         columns=["location_name", "date", "horizon_weeks"])
    frame["target_date"] = frame.date + pd.to_timedelta(7 * frame.horizon_weeks, unit="D")
    frame["season"] = (frame.date.dt.year - frame.date.dt.month.lt(10)).astype(str)
    frame["predictor"] = np.sin(frame.date.dt.dayofyear / 58)
    frame["y"] = .3 * frame.predictor + np.random.default_rng(1).normal(size=len(frame)) * noise(frame.date)
    return frame


def observed(frame):
    return frame[frame.target_date.le(ANCHOR)].reset_index(drop=True)


def test_a_week_is_forecast_only_from_targets_observed_by_then(runtime):
    train = observed(examples())
    rows, before = core.weekly_refit_centers(train, ["predictor"], train.y.to_numpy(), runtime, 7, ANCHOR)
    week = pd.Timestamp("2025-01-04")
    changed = train.y.where(train.target_date.le(week), train.y + 50).to_numpy()
    same_rows, after = core.weekly_refit_centers(train, ["predictor"], changed, runtime, 7, ANCHOR)
    np.testing.assert_array_equal(rows, same_rows)
    known = train.date.iloc[rows].le(week).to_numpy()
    np.testing.assert_array_equal(before[known], after[known])
    # The very next week already learns from the changed targets: refits are weekly.
    following = train.date.iloc[rows].eq(week + pd.Timedelta(weeks=1)).to_numpy()
    assert following.any() and not np.allclose(before[following], after[following])


def test_every_week_since_october_four_seasons_back_is_forecast(runtime):
    train = observed(examples())
    rows, _ = core.weekly_refit_centers(train, ["predictor"], train.y.to_numpy(), runtime, 7, ANCHOR)
    assert sorted(rows) == train.index[train.date.ge("2022-10-01")].tolist()


def test_weekly_refits_never_fall_back_to_in_sample_errors(runtime):
    train = observed(examples(start="2026-08-01"))
    with pytest.raises(ValueError, match="Too few weekly refits"):
        core.weekly_refit_centers(train, ["predictor"], train.y.to_numpy(), runtime, 7, ANCHOR)


def hospital_forecast(root, tmp_path, monkeypatch, frame):
    settings = json.loads((root / "tests/fixtures/settings.json").read_text())
    pooled = frame.assign(total_hosp=100., target=np.where(frame.target_date.le(ANCHOR), 101 * np.exp(frame.y) - 1, np.nan))
    monkeypatch.setattr(models, "pooled_features", lambda *args, **kwargs: (pooled, ["predictor"]))
    return models.distributional(pd.DataFrame(), tmp_path, "2026-10-10", settings, (), HOSP, "base-hospitalizations",
                                 tmp_path / "checkpoints", {"Alabama": "01", "Alaska": "02", "US": "US"})


def log_sd(forecast):
    wide = np.log1p(forecast.pivot_table(index=["location", "horizon"], columns="output_type_id", values="value"))
    return (wide[.975] - wide[.025]) / 3.92


def test_hospital_spread_reflects_recent_seasons_not_older_volatile_ones(root, tmp_path, monkeypatch):
    frame = examples(start="2000-01-01", noise=lambda dates: np.where(dates < "2022-06-01", 1., .1))
    assert log_sd(hospital_forecast(root, tmp_path, monkeypatch, frame)).max() < .3


def test_resuming_reuses_the_weekly_refits(root, tmp_path, monkeypatch):
    frame = examples()
    first = hospital_forecast(root, tmp_path, monkeypatch, frame)
    (tmp_path / "checkpoints/bag-001.npy").unlink()
    monkeypatch.setattr(core, "weekly_refit_centers", lambda *args: pytest.fail("refitted"))
    pd.testing.assert_frame_equal(first, hospital_forecast(root, tmp_path, monkeypatch, frame))
    audit = json.loads((tmp_path / "checkpoints/fit.json").read_text())["spread_training"]
    assert audit["design"] == "weekly refits" and audit["first_week"] == "2022-10-01"
