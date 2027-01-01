from decimal import Decimal

import numpy as np
import pytest

import quantbacktest as qb

BLACK_SCHOLES = {
    "model": "black_scholes",
    "spot": 100.0,
    "rate": 0.02,
    "dividend_yield": 0.0,
    "volatility": 0.2,
}
HESTON = {
    "model": "heston",
    "spot": 100.0,
    "rate": 0.01,
    "dividend_yield": 0.0,
    "v0": 0.04,
    "kappa": 2.0,
    "theta": 0.04,
    "xi": 0.5,
    "rho": -0.7,
    "substeps": 4,
}
ESTIMATE_KEYS = {
    "value",
    "standard_error",
    "lower",
    "upper",
    "confidence",
    "method",
    "convention",
}


def test_the_wheel_was_built_against_a_pinned_pricing_library():
    assert len(qb.build_info()["quantmodeling_sha"]) == 40


def test_mean_pnl_is_the_gamma_weighted_variance_gap():
    result = qb.hedging_backtest(
        BLACK_SCHOLES,
        strike=100.0,
        maturity=0.25,
        hedge="black_scholes_fixed",
        hedge_volatility=0.15,
        rebalances=126,
        paths=2000,
        seed=1,
        threads=2,
    )
    assert set(result["mean"]) == ESTIMATE_KEYS
    assert result["pnl"].shape == (2000,)
    mean, integral = result["mean"], result["gamma_integral"]
    # Bought below the realised volatility: the buyer earns the gap.
    assert mean["value"] > 10 * mean["standard_error"]
    assert abs(mean["value"] - integral["value"]) < 0.05 * integral["value"]
    assert result["pnl"].mean() == pytest.approx(mean["value"])
    assert result["standard_deviation"]["value"] == pytest.approx(
        result["pnl"].std(ddof=1)
    )
    assert "Black-Scholes world" in result["convention"]


def test_corrected_deltas_hedge_better_than_black_scholes_under_heston():
    common = dict(strike=100.0, maturity=0.25, rebalances=21, paths=600, threads=2)
    coefficients = qb.fit_minimum_variance_delta(HESTON, seed=99, **common)
    assert set(coefficients) == {"a", "b", "c", "is_call"}
    assert coefficients["is_call"] is True
    deviation = {}
    for hedge in ("black_scholes_implied", "minimum_variance", "true_model"):
        result = qb.hedging_backtest(
            HESTON, hedge=hedge, seed=7, coefficients=coefficients, **common
        )
        deviation[hedge] = result["standard_deviation"]["value"]
        assert result["gamma_integral"] is None
        assert result["explanation"]["vega"]["standard_error"] > 0
    assert deviation["true_model"] < deviation["black_scholes_implied"]
    assert deviation["minimum_variance"] < deviation["black_scholes_implied"]


def test_same_seed_same_paths_whatever_the_threads():
    kwargs = dict(
        strike=100.0, maturity=0.25, hedge="true_model", rebalances=10, paths=50, seed=3
    )
    one = qb.hedging_backtest(HESTON, threads=1, **kwargs)
    four = qb.hedging_backtest(HESTON, threads=4, **kwargs)
    assert (one["pnl"] == four["pnl"]).all()


def test_missing_parameters_are_refused():
    kwargs = dict(strike=100.0, maturity=0.25, rebalances=10, paths=50, seed=3)
    with pytest.raises(qb.Error, match="hedge_volatility"):
        qb.hedging_backtest(BLACK_SCHOLES, hedge="black_scholes_fixed", **kwargs)
    with pytest.raises(qb.Error, match="coefficients"):
        qb.hedging_backtest(HESTON, hedge="minimum_variance", **kwargs)
    with pytest.raises(qb.Error, match="unknown hedge"):
        qb.hedging_backtest(HESTON, hedge="delta", **kwargs)
    with pytest.raises(qb.Error, match="'rho'"):
        incomplete = {k: v for k, v in HESTON.items() if k != "rho"}
        qb.hedging_backtest(incomplete, hedge="true_model", **kwargs)
    with pytest.raises(qb.Error, match="unknown model"):
        qb.hedging_backtest({"model": "sabr"}, hedge="true_model", **kwargs)
    with pytest.raises(TypeError):
        qb.hedging_backtest(HESTON, hedge="true_model")
    assert np.isfinite(
        qb.hedging_backtest(HESTON, hedge="true_model", **kwargs)["pnl"]
    ).all()


SMALL = dict(strike=100.0, maturity=0.25, rebalances=10, paths=20, seed=3)
CALL_COEFFICIENTS = {"a": -0.2, "b": 0.1, "c": 0.05, "is_call": True}


@pytest.mark.parametrize("paths", [0, 1, 2, 3])
def test_fewer_than_four_paths_are_refused_by_name(paths):
    kwargs = {**SMALL, "paths": paths}
    with pytest.raises(qb.Error, match="4 paths.*'paths' is"):
        qb.hedging_backtest(BLACK_SCHOLES, hedge="true_model", **kwargs)
    with pytest.raises(qb.Error, match="4 paths.*'paths' is"):
        qb.fit_minimum_variance_delta(BLACK_SCHOLES, **kwargs)


@pytest.mark.parametrize("is_call", [True, False])
def test_coefficients_hedge_only_the_type_they_were_estimated_on(is_call):
    fitted = qb.fit_minimum_variance_delta(HESTON, is_call=is_call, **SMALL)
    assert fitted["is_call"] is is_call
    kwargs = dict(hedge="minimum_variance", **SMALL)
    qb.hedging_backtest(HESTON, is_call=is_call, coefficients=fitted, **kwargs)
    kind, other = ("calls", "put") if is_call else ("puts", "call")
    with pytest.raises(qb.Error, match=f"estimated on {kind}.*is a {other}"):
        qb.hedging_backtest(HESTON, is_call=not is_call, coefficients=fitted, **kwargs)
    by_hand = {k: v for k, v in fitted.items() if k != "is_call"}
    with pytest.raises(qb.Error, match="'coefficients' needs the key 'is_call'"):
        qb.hedging_backtest(HESTON, is_call=is_call, coefficients=by_hand, **kwargs)


@pytest.mark.parametrize(
    "world, change, message",
    [
        *[
            (BLACK_SCHOLES, {"spot": x}, "'spot' of 'world' must be a number")
            for x in (None, "100", True, np.True_, [100.0])
        ],
        (BLACK_SCHOLES, {"volatility": "x"}, "'volatility' of 'world' must be a"),
        (HESTON, {"rho": None}, "'rho' of 'world' must be a number"),
        *[
            (HESTON, {"model": x}, "'model' of 'world' must be a string")
            for x in (None, 1, "\ud800")
        ],
        *[
            (HESTON, {"substeps": x}, "'substeps' of 'world' must be a non-negative")
            for x in (
                None,
                "4",
                4.0,
                np.float32(2.7),
                Decimal("2.7"),
                np.array(2.7),
                -1,
                2**70,
                True,
            )
        ],
    ],
)
def test_a_wrong_type_in_the_world_is_refused_by_name(world, change, message):
    wrong = {**world, **change}
    with pytest.raises(qb.Error, match=message):
        qb.hedging_backtest(wrong, hedge="true_model", **SMALL)
    with pytest.raises(qb.Error, match=message):
        qb.fit_minimum_variance_delta(wrong, **SMALL)


@pytest.mark.parametrize(
    "coefficients, message",
    [
        (3, "'coefficients' must be a dict"),
        ("abc", "'coefficients' must be a dict"),
        *[
            (
                {**CALL_COEFFICIENTS, key: "x"},
                f"'{key}' of 'coefficients' must be a num",
            )
            for key in ("a", "b", "c")
        ],
        *[
            (
                {**CALL_COEFFICIENTS, "is_call": x},
                "'is_call' of 'coefficients' must be T",
            )
            for x in (None, "call", 1)
        ],
    ],
)
def test_a_wrong_type_in_the_coefficients_is_refused_by_name(coefficients, message):
    with pytest.raises(qb.Error, match=message):
        qb.hedging_backtest(
            HESTON, hedge="minimum_variance", coefficients=coefficients, **SMALL
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("key", ["a", "b", "c"])
def test_coefficients_that_are_not_finite_are_refused_by_name(key, value):
    coefficients = {**CALL_COEFFICIENTS, key: value}
    with pytest.raises(qb.Error, match="coefficients 'a', 'b' and 'c'.*finite"):
        qb.hedging_backtest(
            HESTON, hedge="minimum_variance", coefficients=coefficients, **SMALL
        )


# None was read as False: the call hedged a put, or fitted one, without a word.
@pytest.mark.parametrize("is_call", [None, "call", 1, 0.0])
def test_a_type_of_option_that_is_not_a_bool_is_refused_by_name(is_call):
    with pytest.raises(qb.Error, match="'is_call' must be True or False"):
        qb.hedging_backtest(HESTON, hedge="true_model", is_call=is_call, **SMALL)
    with pytest.raises(qb.Error, match="'is_call' must be True or False"):
        qb.fit_minimum_variance_delta(HESTON, is_call=is_call, **SMALL)


@pytest.mark.parametrize("volatility", ["x", True, [0.2]])
def test_a_wrong_type_of_hedge_volatility_is_refused_by_name(volatility):
    with pytest.raises(qb.Error, match="'hedge_volatility' must be a number"):
        qb.hedging_backtest(
            HESTON, hedge="black_scholes_fixed", hedge_volatility=volatility, **SMALL
        )


def test_numpy_values_describe_a_world_too():
    world = {k: v if k == "model" else np.float64(v) for k, v in HESTON.items()}
    world["substeps"] = np.int64(4)
    coefficients = {**CALL_COEFFICIENTS, "is_call": np.True_, "a": np.float64(-0.2)}
    kwargs = dict(hedge="minimum_variance", **SMALL)
    plain = qb.hedging_backtest(HESTON, coefficients=CALL_COEFFICIENTS, **kwargs)
    same = qb.hedging_backtest(
        world, coefficients=coefficients, is_call=np.True_, **kwargs
    )
    assert np.array_equal(plain["pnl"], same["pnl"])


OPTION_HEDGE = dict(
    hedging_options=[{"strike": 100.0, "maturity": 0.5, "is_call": True}],
    neutralize=["vega"],
    max_option_position=10.0,
    option_cost_rate=0.01,
)
OPTION_HEDGE_KEYS = {
    "initial_quantities",
    "initial_prices",
    "largest_quantity",
    "largest_net_gamma",
    "largest_net_vega",
    "singular_steps",
    "limited_steps",
    "kept_fraction",
    "share_costs",
    "option_costs",
    "explanation",
    "step_error_deviation",
}


def test_an_option_in_the_hedge_removes_the_risk_of_volatility():
    kwargs = dict(
        strike=100.0, maturity=0.25, hedge="true_model", rebalances=42, paths=200
    )
    alone = qb.hedging_backtest(HESTON, seed=5, threads=2, **kwargs)
    assert alone["option_hedge"] is None
    free = qb.hedging_backtest(
        HESTON, seed=5, threads=2, **kwargs, **{**OPTION_HEDGE, "option_cost_rate": 0}
    )
    # Measured on these 200 paths: 0.99 without the option, 0.33 with it (0.96 and
    # 0.31 on 1000 paths and 64 dates). Over 12 seeds the ratio runs from 0.30 to
    # 0.46, with a standard deviation of 0.045: the bound holds for this seed.
    assert free["standard_deviation"]["value"] < (
        0.45 * alone["standard_deviation"]["value"]
    )
    paid = qb.hedging_backtest(HESTON, seed=5, threads=2, **kwargs, **OPTION_HEDGE)
    hedge = paid["option_hedge"]
    assert set(hedge) == OPTION_HEDGE_KEYS
    assert set(hedge["option_costs"]) == ESTIMATE_KEYS
    assert set(hedge["explanation"]) == set(paid["explanation"])
    assert hedge["initial_quantities"].shape == (1,)
    assert hedge["initial_quantities"][0] < 0  # sold against the option bought
    assert hedge["initial_prices"][0] > paid["premium"]
    assert hedge["largest_quantity"] <= 10.0
    assert hedge["largest_net_gamma"] is None  # only the vega is neutralised
    assert hedge["largest_net_vega"] < 1e-9
    assert hedge["kept_fraction"] == 0
    assert hedge["option_costs"]["value"] > 0
    assert paid["mean"]["value"] < free["mean"]["value"]
    assert "price of the simulated world" in paid["convention"]
    assert "maturity 0.5" in paid["convention"]


def test_two_options_neutralise_gamma_and_vega():
    result = qb.hedging_backtest(
        BLACK_SCHOLES,
        strike=100.0,
        maturity=0.25,
        hedge="black_scholes_implied",
        rebalances=10,
        paths=20,
        seed=3,
        hedging_options=(
            {"strike": 95.0, "maturity": 0.5, "is_call": False},
            {"strike": 105.0, "maturity": 1.0, "is_call": True},
        ),
        neutralize=("vega", "gamma"),
        max_option_position=20,
        option_cost_rate=0,
    )
    hedge = result["option_hedge"]
    assert hedge["initial_quantities"].shape == (2,)
    assert hedge["largest_net_gamma"] < 1e-12
    assert hedge["largest_net_vega"] < 1e-10


@pytest.mark.parametrize(
    "change, message",
    [
        ({"neutralize": None}, "'hedging_options' need"),
        ({"max_option_position": None}, "'hedging_options' need"),
        ({"option_cost_rate": None}, "'hedging_options' need"),
        ({"hedging_options": None}, "which are not given"),
        ({"hedging_options": []}, "which are not given"),
        ({"neutralize": "vega"}, "is a list"),
        ({"neutralize": ["theta"]}, "unknown greek"),
        ({"neutralize": ["vega", "vega"]}, "twice"),
        ({"neutralize": []}, "takes 0 hedging option"),
        ({"neutralize": ["gamma", "vega"]}, "takes 2 hedging option"),
        ({"hedging_options": [{"strike": 100.0, "maturity": 0.5}]}, "'is_call'"),
        ({"hedging_options": [{"strike": 100.0, "is_call": True}]}, "'maturity'"),
        (
            {
                "hedging_options": [
                    {"strike": 100.0, "maturity": 0.5, "is_call": True, "expiry": 1}
                ]
            },
            "unknown key 'expiry'",
        ),
        (
            {"hedging_options": [{"strike": 100.0, "maturity": 0.1, "is_call": True}]},
            "must not expire before",
        ),
        # Wrong types: None is not a put, and the message names the argument.
        *[
            (
                {"hedging_options": [{"strike": 100.0, "maturity": 0.5, "is_call": x}]},
                "'is_call' of 'hedging_options' must be True or False",
            )
            for x in (None, "call", 1, 0.0)
        ],
        *[
            (
                {"hedging_options": [{"strike": x, "maturity": 0.5, "is_call": True}]},
                "'strike' of 'hedging_options' must be a number",
            )
            for x in (None, "100", True)
        ],
        (
            {"hedging_options": [{"strike": 100.0, "maturity": "6M", "is_call": True}]},
            "'maturity' of 'hedging_options' must be a number",
        ),
        ({"max_option_position": "10"}, "'max_option_position' must be a number"),
        ({"option_cost_rate": [0.01]}, "'option_cost_rate' must be a number"),
        ({"hedging_options": 3}, "'hedging_options' must be a list of dicts"),
        (
            {"hedging_options": {"strike": 100.0, "maturity": 0.5, "is_call": True}},
            "'hedging_options' must be a list of dicts",
        ),
        ({"hedging_options": [100.0]}, "each of 'hedging_options' must be a dict"),
        ({"hedging_options": [{1: 2}]}, "unknown key '1'"),
        ({"neutralize": 1}, "is a list"),
        ({"neutralize": [None]}, "is a list"),
    ],
)
def test_an_incomplete_option_hedge_is_refused(change, message):
    kwargs = dict(
        strike=100.0, maturity=0.25, hedge="true_model", rebalances=10, paths=20, seed=3
    )
    with pytest.raises(qb.Error, match=message):
        qb.hedging_backtest(BLACK_SCHOLES, **kwargs, **{**OPTION_HEDGE, **change})


def test_numpy_values_describe_a_hedging_option_too():
    kwargs = dict(
        strike=100.0, maturity=0.25, hedge="true_model", rebalances=5, paths=20, seed=3
    )
    plain = qb.hedging_backtest(BLACK_SCHOLES, **kwargs, **OPTION_HEDGE)
    option = {
        "strike": np.float64(100.0),
        "maturity": np.float64(0.5),
        "is_call": np.bool_(True),
    }
    same = qb.hedging_backtest(
        BLACK_SCHOLES,
        **kwargs,
        **{
            **OPTION_HEDGE,
            "hedging_options": [option],
            "max_option_position": np.int64(10),
        },
    )
    assert np.array_equal(plain["pnl"], same["pnl"])


JUMPS = {"jump_intensity": 1.0, "jump_mean": -0.1, "jump_deviation": 0.1}
MERTON = {**BLACK_SCHOLES, "model": "merton", **JUMPS}
BATES = {**HESTON, "model": "bates", **JUMPS}
SHORT = dict(strike=100.0, maturity=0.25, rebalances=13, paths=40, seed=3, threads=2)


@pytest.mark.parametrize("world", [MERTON, BATES])
def test_a_world_with_jumps_is_named_and_costs_more(world):
    quiet = {**world, "jump_intensity": 0.0}
    jumpy = qb.hedging_backtest(world, hedge="true_model", **SHORT)
    calm = qb.hedging_backtest(quiet, hedge="true_model", **SHORT)
    assert jumpy["premium"] > calm["premium"]
    assert "jumps" in jumpy["convention"]
    assert "jumps" not in calm["convention"]


def test_jumps_are_given_whole_and_only_to_the_worlds_that_have_them():
    with pytest.raises(qb.Error, match="jump_mean"):
        incomplete = {k: v for k, v in MERTON.items() if k != "jump_mean"}
        qb.hedging_backtest(incomplete, hedge="true_model", **SHORT)
    with pytest.raises(qb.Error, match="has no jumps"):
        qb.hedging_backtest({**HESTON, **JUMPS}, hedge="true_model", **SHORT)


def test_local_volatility_says_how_well_it_is_calibrated():
    local = qb.hedging_backtest(HESTON, hedge="local_volatility", **SHORT)
    assert 0 < local["repricing_error"] < 0.01
    assert local["largest_repricing_error"] >= local["repricing_error"]
    other = qb.hedging_backtest(HESTON, hedge="black_scholes_implied", **SHORT)
    assert other["repricing_error"] is None
    with pytest.raises(qb.Error, match="shortest_quoted_maturity"):
        qb.hedging_backtest(BATES, hedge="local_volatility", **SHORT)
    jumpy = qb.hedging_backtest(
        BATES, hedge="local_volatility", shortest_quoted_maturity=0.02, **SHORT
    )
    assert jumpy["repricing_error"] < 0.02


BUCKETS = dict(
    options=[
        {"strike": 95.0, "maturity": 0.25, "is_call": True},
        {"strike": 105.0, "maturity": 0.25, "is_call": False},
    ],
    hedge="black_scholes_implied",
    dates_per_year=252.0,
    paths=100,
    seed=3,
    moneyness_edges=np.array([0.9, 1.0, 1.1, 9.0]),
    maturity_edges=[0.0, 0.125, 0.25],
)


def test_hedging_buckets_share_the_intervals_out():
    table = qb.hedging_buckets(HESTON, threads=2, **BUCKETS)
    buckets = table["buckets"]
    assert len(buckets) == 6
    assert sum(b["observations"] for b in buckets) + table["outside"] == 2 * 100 * 63
    assert buckets[0]["moneyness"] == (0.9, 1.0)
    assert buckets[0]["maturity"] == (0.0, 0.125)
    measured = buckets[0]
    assert set(measured["standard_deviation"]) == ESTIMATE_KEYS
    assert measured["discretisation_noise"] > 0
    assert measured["quantiles"]["0.01"] < measured["quantiles"]["0.99"]
    again = qb.hedging_buckets(HESTON, threads=1, **BUCKETS)
    assert repr(again) == repr(table)


def test_a_bucket_without_paths_has_no_figure():
    table = qb.hedging_buckets(HESTON, **{**BUCKETS, "moneyness_edges": [5.0, 6.0]})
    assert table["buckets"][0]["paths"] == 0
    assert table["buckets"][0]["standard_deviation"] is None
    assert table["buckets"][0]["kurtosis"] is None


@pytest.mark.parametrize(
    "change, message",
    [
        ({"options": []}, "at least one option"),
        ({"options": [{"strike": 95.0, "maturity": 0.25}]}, "is_call"),
        ({"options": None}, "'options' must be a list"),
        ({"dates_per_year": 250.0}, "whole number of intervals"),
        ({"moneyness_edges": [1.0, 0.9]}, "moneyness_edges"),
        ({"maturity_edges": "all"}, "maturity_edges"),
    ],
)
def test_hedging_buckets_refuses_by_name(change, message):
    with pytest.raises(qb.Error, match=message):
        qb.hedging_buckets(HESTON, **{**BUCKETS, **change})


def test_the_seller_reads_the_margin_to_ask():
    common = dict(
        strike=100.0,
        maturity=0.25,
        hedge="black_scholes_implied",
        rebalances=10,
        paths=500,
        seed=3,
        cost_rate=0.001,
        path_steps=20,
        loss_probability=0.1,
    )
    buyer = qb.hedging_backtest(MERTON, **common)
    seller = qb.hedging_backtest(MERTON, side="seller", **common)
    costs = seller["costs"]["value"]
    np.testing.assert_allclose(
        np.mean(buyer["pnl"]) + np.mean(seller["pnl"]), -2 * costs
    )
    assert seller["inception_vega"] > 0 and seller["inception_volatility"] > 0
    margins = seller["margins"]
    assert set(margins) == {"break_even", "loss_probability", "expected_shortfall"}
    for margin in margins.values():
        assert margin["lower"] < margin["value"] < margin["upper"]
        assert "sold" in margin["convention"]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"side": "dealer"}, "side"),
        ({"path_steps": 15}, "path_steps"),
        ({"path_steps": 0}, "path_steps"),
        ({"loss_probability": 1.0}, "loss probability"),
    ],
)
def test_a_wrong_side_grid_or_tail_is_refused_by_name(change, message):
    with pytest.raises(qb.Error, match=message):
        qb.hedging_backtest(
            MERTON,
            strike=100.0,
            maturity=0.25,
            hedge="black_scholes_implied",
            rebalances=10,
            paths=10,
            seed=3,
            **change,
        )


BATCH = dict(
    strike=100.0, maturity=0.5, paths=300, seed=7, side="seller", cost_rate=5e-4
)


def assert_same_run(together, alone, tolerance=1e-6):
    assert set(together) == set(alone)
    np.testing.assert_allclose(together["pnl"], alone["pnl"], rtol=0, atol=tolerance)
    for key in ("mean", "standard_deviation", "costs"):
        assert together[key]["value"] == pytest.approx(
            alone[key]["value"], abs=tolerance
        )
        assert together[key]["convention"] == alone[key]["convention"]


def test_hedges_run_together_are_those_run_alone():
    option = {
        "hedging_options": [{"strike": 100.0, "maturity": 1.0, "is_call": True}],
        "neutralize": ["vega"],
        "max_option_position": 5.0,
        "option_cost_rate": 0.005,
    }
    runs = [
        {"hedge": "black_scholes_fixed", "hedge_volatility": 0.2, "rebalances": 20},
        {"hedge": "true_model", "rebalances": 20},
        {"hedge": "black_scholes_implied", "rebalances": 20, **option},
        {"hedge": "black_scholes_implied", "rebalances": 5},
        {"hedge": "black_scholes_implied", "rebalances": 40},
    ]
    together = qb.hedging_backtests(HESTON, runs=runs, path_steps=40, **BATCH)
    assert set(together) == {"results", "coefficients"}
    assert together["coefficients"] is None
    for run, result in zip(runs, together["results"], strict=True):
        assert_same_run(
            result, qb.hedging_backtest(HESTON, path_steps=40, **BATCH, **run)
        )


def test_a_batch_estimates_the_minimum_variance_delta():
    run = {"hedge": "minimum_variance", "rebalances": 20}
    together = qb.hedging_backtests(
        HESTON, runs=[run], fit={"seed": 1000, "rebalances": 20}, **BATCH
    )
    alone = qb.fit_minimum_variance_delta(
        HESTON, strike=100.0, maturity=0.5, rebalances=20, paths=300, seed=1000
    )
    assert together["coefficients"] == pytest.approx(alone, abs=1e-7)
    assert_same_run(
        together["results"][0],
        qb.hedging_backtest(HESTON, coefficients=alone, **BATCH, **run),
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"runs": []}, "run"),
        ({"runs": [{"rebalances": 20}]}, "hedge"),
        ({"runs": [{"hedge": "true_model"}]}, "rebalances"),
        ({"runs": [{"hedge": "true_model", "rebalances": 20, "sed": 1}]}, "sed"),
        ({"runs": [{"hedge": "minimum_variance", "rebalances": 20}]}, "coefficients"),
        ({"fit": {"seed": 1}}, "rebalances"),
        ({"fit": {"seed": 7, "rebalances": 20}}, "seed"),
    ],
)
def test_an_incomplete_batch_is_refused_by_name(change, message):
    arguments = {"runs": [{"hedge": "true_model", "rebalances": 20}], **BATCH, **change}
    with pytest.raises((ValueError, TypeError), match=message):
        qb.hedging_backtests(HESTON, **arguments)
