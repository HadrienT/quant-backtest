"""Work package B15: multiple testing and forecast evaluation, from Python."""

import numpy as np
import pytest

import quantbacktest as qb

BOOT = dict(bootstrap_replications=500, mean_block_length=1.0, seed=3)


def trials(rows=250, columns=20, planted=None, shift=0.0, seed=1):
    rng = np.random.default_rng(seed)
    out = rng.standard_normal((rows, columns))
    if planted is not None:
        out[:, planted] += shift
    return out


def test_adjusted_p_values_reproduce_harvey_and_liu():
    p = np.array([0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06])
    assert qb.adjusted_p_values(p, method="bonferroni") == pytest.approx(
        [0.03, 0.054, 0.0768, 0.081, 0.27, 0.36]
    )
    assert qb.adjusted_p_values(p, method="holm") == pytest.approx(
        [0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09]
    )
    by = qb.adjusted_p_values(p, method="benjamini_yekutieli")
    assert by[:4] == pytest.approx([0.0496] * 4, abs=5e-5)
    bh = qb.adjusted_p_values(p, method="benjamini_hochberg")
    assert np.all(bh <= by)
    with pytest.raises(qb.Error):
        qb.adjusted_p_values(p, method="sidak")


def test_haircut_sharpe_reproduces_exhibit_5():
    h = qb.haircut_sharpe(
        1.0,
        observations=120,
        periods_per_year=12,
        autocorrelation=0.1,
        tests=100,
        correlation=0.4,
        seed=7,
    )
    assert h["corrected_sharpe"] == pytest.approx(0.912, abs=5e-4)
    assert h["bonferroni"]["p_value"] == pytest.approx(0.465, abs=5e-4)
    assert h["bonferroni"]["sharpe"] == pytest.approx(0.232, abs=5e-4)
    assert h["holm"]["p_value"] == pytest.approx(0.409, abs=0.015)
    assert h["bhy"]["p_value"] == pytest.approx(0.169, abs=0.015)
    given = qb.haircut_sharpe(1.0, observations=120, other_p_values=np.full(99, 0.5))
    wider = qb.haircut_sharpe(
        1.0, observations=120, other_p_values=np.full(99, 0.5), other_trials=20
    )
    assert (given["tests"], wider["tests"]) == (100, 120)
    assert wider["bonferroni"]["sharpe"] <= given["bonferroni"]["sharpe"]
    with pytest.raises(qb.Error, match="already counts every test"):
        qb.haircut_sharpe(1.0, observations=120, tests=100, other_trials=20)
    assert given["tests"] == 100
    with pytest.raises(qb.Error):
        qb.haircut_sharpe(1.0, observations=120)


def test_minimum_backtest_length():
    assert qb.minimum_backtest_length(45, 1.0) == pytest.approx(4.998, abs=1e-3)
    assert qb.minimum_backtest_length(1, 1.0) == 0.0


def test_data_snooping_finds_the_planted_trial_and_is_deterministic():
    table = trials(planted=4, shift=0.35)
    one = qb.data_snooping(table, **BOOT)
    four = qb.data_snooping(table, threads=4, **BOOT)
    assert one["reality_check"]["best"] == 4
    assert one["reality_check"]["p_value"] < 0.01
    spa = one["superior_predictive_ability"]
    assert spa["p_lower"] <= spa["p_consistent"] <= spa["p_upper"]
    assert list(one["stepm"]["rejected"]) == [4]
    assert one["reality_check"]["p_value"] == four["reality_check"]["p_value"]
    assert spa["p_consistent"] == four["superior_predictive_ability"]["p_consistent"]
    # Against a benchmark that the planted trial does not beat.
    beaten = qb.data_snooping(table, np.full(250, 1.0), **BOOT)
    assert len(beaten["stepm"]["rejected"]) == 0


def test_model_confidence_set_keeps_the_best_model():
    table = trials(planted=2, shift=0.5)
    out = qb.model_confidence_set(-table, level=0.1, **BOOT)
    assert 2 in out["included"]
    assert out["elimination_order"][-1] == 2
    assert out["p_values"][2] == 1.0
    ranged = qb.model_confidence_set(-table[:, :6], statistic="range", **BOOT)
    assert 2 in ranged["included"]
    with pytest.raises(qb.Error):
        qb.model_confidence_set(-table, statistic="sum", **BOOT)


def test_effective_trials_counts_the_blocks():
    rng = np.random.default_rng(5)
    common = rng.standard_normal((500, 3))
    table = np.repeat(common, 4, axis=1) + 0.5 * rng.standard_normal((500, 12))
    out = qb.effective_trials(table * 0.01, seed=1)
    assert out["clusters"] == 3
    assert len(set(out["labels"][0:4])) == 1
    assert out["sharpe_deviation"] > 0


def test_forecast_evaluation():
    rng = np.random.default_rng(9)
    signal = rng.standard_normal(600)
    actual = 0.3 * signal + rng.standard_normal(600)
    r2 = qb.out_of_sample_r2(actual, 0.3 * signal, **BOOT)
    assert r2["observations"] == 599
    assert r2["r_squared"]["value"] > 0
    assert (
        r2["r_squared"]["lower"] < r2["r_squared"]["value"] < r2["r_squared"]["upper"]
    )
    mean = np.concatenate([[0.0], np.cumsum(actual)[:-1] / np.arange(1, 600)])
    cw = qb.clark_west(actual[1:], mean[1:], 0.3 * signal[1:])
    assert cw["p_value"] < 0.01
    noise = actual + 2.0 * rng.standard_normal(600)
    dm = qb.diebold_mariano(actual, noise, 0.3 * signal, loss="absolute")
    assert dm["mean_differential"] > 0 and dm["p_value"] < 0.05
    gw = qb.giacomini_white(actual, noise, 0.3 * signal)
    assert gw["degrees_of_freedom"] == 2
    assert gw["second_preferred_share"] > 0.5
    with pytest.raises(qb.Error):
        qb.diebold_mariano(actual, noise, signal[:-1])
