"""option_strategy (B18, lot 1) on a synthetic chain whose mids are Black-76 prices."""

import math

import numpy as np
import pytest

import quantbacktest as qb

START = np.datetime64("2024-01-01", "D")
VOL = 0.2
RATE = 0.03


def _call(forward, strike, ttm, discount):
    d1 = (math.log(forward / strike) + 0.5 * VOL**2 * ttm) / (VOL * math.sqrt(ttm))
    d2 = d1 - VOL * math.sqrt(ttm)
    n = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))  # noqa: E731
    return discount * (forward * n(d1) - strike * n(d2))


def _market(days=70):
    dates = START + np.arange(days).astype("timedelta64[D]")
    close = 100.0 * (1.0 + 0.08 * np.sin(np.arange(days) / 9.0))
    expiries = [START + np.timedelta64(n, "D") for n in (30, 60, 90)]
    chain = {k: [] for k in ("date", "expiry", "is_call", "strike", "bid", "ask")}
    terms = {k: [] for k in ("date", "expiry", "forward", "discount")}
    for t, day in enumerate(dates):
        for expiry in expiries:
            if expiry <= day:
                continue
            ttm = (expiry - day).astype(int) / 365.0
            discount = math.exp(-RATE * ttm)
            forward = close[t] / discount
            for key, value in zip(terms, (day, expiry, forward, discount)):
                terms[key].append(value)
            for strike in range(70, 131):
                call = _call(forward, strike, ttm, discount)
                put = call - discount * (forward - strike)
                for is_call, price in ((1, call), (0, put)):
                    price = max(price, 1e-9)
                    half = min(0.02 + 0.01 * price, 0.4 * price)
                    row = (day, expiry, is_call, strike, price - half, price + half)
                    for key, value in zip(chain, row):
                        chain[key].append(value)
    chain = {k: np.array(v) for k, v in chain.items()}
    terms = {k: np.array(v) for k, v in terms.items()}
    settle = [e for e in expiries if e < dates[-1]]
    settlements = {
        "expiry": np.array(settle, dtype="datetime64[D]"),
        "value": np.array(
            [close[(e - START).astype(int)] for e in settle], dtype=float
        ),
    }
    underlying = {
        "dates": dates,
        "close": close,
        "cash_rate": np.full(days, RATE / 365.0),
    }
    return underlying, chain, terms, settlements


PUT_WRITE = {
    "side": "short",
    "type": "put",
    "expiry": {"rule": "first_after", "days": 0},
    "strike": {"rule": "atm_below"},
    "size": {"rule": "collateral", "value": 1.0},
    "roll": {"rule": "at_expiry"},
    "half_spread_fraction": 0.5,
}


def test_a_put_write_adds_up_and_settles_each_expiry():
    underlying, chain, terms, settlements = _market()
    result = qb.option_strategy(underlying, chain, terms, settlements, spec=PUT_WRITE)
    parts = result["pnl_parts"]
    total = (
        parts["premiums"]
        + parts["settlements"]
        + parts["interest"]
        + parts["open_value"]
        - parts["costs"]
    )
    assert result["equity"][-1] - 1e6 == pytest.approx(total, abs=1e-6)
    np.testing.assert_allclose(
        result["equity"], result["cash"] + result["options_value"], atol=1e-6
    )
    events = result["journal"]["event"]
    assert events.count("settled") == 2
    assert events.count("opened") == 3
    assert result["marks"]["model"] == 0
    assert result["parity_checks"] > 0
    assert "50% of the quoted half-spread" in result["conventions"]
    assert result["dates"].dtype == np.dtype("datetime64[D]")


def test_an_unusable_day_is_listed_and_does_not_stop_the_run():
    underlying, chain, terms, settlements = _market()
    clean = qb.option_strategy(underlying, chain, terms, settlements, spec=PUT_WRITE)
    assert clean["unusable_days"]["date"].size == 0
    assert clean["crossed_quotes"] == 0 and clean["marks"]["carried"] == 0

    # No forward on the first day, and no close on the second.
    lost = terms["date"] == START
    terms["forward"] = np.where(lost, np.nan, terms["forward"])
    underlying["close"] = underlying["close"].copy()
    underlying["close"][1] = np.nan
    result = qb.option_strategy(underlying, chain, terms, settlements, spec=PUT_WRITE)
    days = result["unusable_days"]
    np.testing.assert_array_equal(days["date"], underlying["dates"][:2])
    assert days["date"].dtype == np.dtype("datetime64[D]")
    assert days["reason"] == ["no_forward", "no_close"]
    assert days["action"] == ["opening_postponed"] * 2
    assert days["expiry"] == [result["journal"]["expiry"][0].astype(str), None]
    assert "no forward and discount" in days["detail"][0]
    assert result["journal"]["date"][0] == underlying["dates"][2]
    assert "lists every day whose data could not be used" in result["conventions"]


def test_the_fill_fraction_has_no_default():
    underlying, chain, terms, settlements = _market(10)
    spec = dict(PUT_WRITE)
    del spec["half_spread_fraction"]
    with pytest.raises(ValueError, match="has no default"):
        qb.option_strategy(underlying, chain, terms, settlements, spec=spec)


def test_an_unknown_rule_is_refused_by_name():
    underlying, chain, terms, settlements = _market(10)
    spec = dict(PUT_WRITE, strike={"rule": "closest"})
    with pytest.raises(ValueError, match="strike rule"):
        qb.option_strategy(underlying, chain, terms, settlements, spec=spec)


def _nested(key, **change):
    return {key: {**PUT_WRITE[key], **change}}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"side": None}, "'side' of 'spec' must be a string"),
        ({"type": 1}, "'type' of 'spec' must be a string"),
        ({"name": 3}, "'name' of 'spec' must be a string"),
        ({"settlement": None}, "'settlement' of 'spec' must be a string"),
        ({"expiry": "nearest"}, "'expiry' of 'spec' must be a dict"),
        ({"strike": None}, "'strike' of 'spec' must be a dict"),
        (_nested("expiry", days="30"), "'days' of 'expiry' must be a number"),
        (_nested("expiry", rule=None), "'rule' of 'expiry' must be a string"),
        (
            _nested("strike", rule="moneyness", value=None),
            "'value' of 'strike' must be a number",
        ),
        (
            _nested("strike", rule="delta", value=-0.25, within="x"),
            "'within' of 'strike' must be a number",
        ),
        (_nested("size", value="1"), "'value' of 'size' must be a number"),
        (
            _nested("roll", rule="every", days=2.5),
            "'days' of 'roll' must be a non-negative integer",
        ),
        ({"half_spread_fraction": "0.5"}, "'half_spread_fraction' of 'spec' must be a"),
        ({"multiplier": True}, "'multiplier' of 'spec' must be a number"),
        ({"max_model_mark_age": -1}, "'max_model_mark_age' of 'spec' must be a non-"),
    ],
)
def test_a_wrong_type_in_a_spec_is_refused_by_name(change, message):
    underlying, chain, terms, settlements = _market(10)
    with pytest.raises(qb.Error, match=message):
        qb.option_strategy(
            underlying, chain, terms, settlements, spec={**PUT_WRITE, **change}
        )


PUT_WRITE_SCRIPT = """strategy "Put-write"
underlying SPX
schedule roll at_expiry
options short put(expiry=first_after, days=0, strike=atm_below)
size collateral(100%)
costs fill(half_spread=50%)
"""


def test_a_script_runs_as_its_spec_does():
    underlying, chain, terms, settlements = _market()
    by_spec = qb.option_strategy(underlying, chain, terms, settlements, spec=PUT_WRITE)
    by_script = qb.option_strategy(
        underlying,
        chain,
        terms,
        settlements,
        script=PUT_WRITE_SCRIPT,
        facts={"multiplier": 100},
    )
    np.testing.assert_array_equal(by_script["equity"], by_spec["equity"])
    assert by_script["journal"]["event"] == by_spec["journal"]["event"]


BUY_WRITE_SCRIPT = """strategy "Buy-write"
underlying SPX
schedule roll at_expiry
options short call(expiry=first_after, days=0, strike=atm_above)
size covered(100%)
costs fill(half_spread=0%)
"""


def test_a_covered_call_adds_up_with_its_underlying_and_dividends():
    underlying, chain, terms, settlements = _market()
    with pytest.raises(qb.Error, match="give its dividends"):
        qb.option_strategy(
            underlying, chain, terms, settlements, script=BUY_WRITE_SCRIPT
        )
    underlying["dividend"] = np.full(len(underlying["dates"]), 0.01)
    result = qb.option_strategy(
        underlying, chain, terms, settlements, script=BUY_WRITE_SCRIPT
    )
    parts = dict(result["pnl_parts"])
    costs = parts.pop("costs")
    assert parts["dividends"] > 0.0 and parts["underlying_moves"] != 0.0
    assert result["equity"][-1] - 1e6 == pytest.approx(
        sum(parts.values()) - costs, abs=1e-6
    )
    np.testing.assert_allclose(
        result["equity"],
        result["cash"] + result["options_value"] + result["underlying_value"],
        atol=1e-6,
    )
    journal = result["journal"]
    bought = [t == "underlying" for t in journal["type"]]
    assert np.isnat(journal["expiry"]).tolist() == bought
    assert [e == "underlying_traded" for e in journal["event"]] == bought
    assert journal["quantity"][bought].sum() == result["underlying_quantity"][-1] > 0.0
    by_spec = qb.option_strategy(
        underlying,
        chain,
        terms,
        settlements,
        spec={
            **PUT_WRITE,
            "type": "call",
            "strike": {"rule": "atm_above"},
            "size": {"rule": "covered", "value": 1.0},
            "half_spread_fraction": 0.0,
        },
    )
    np.testing.assert_array_equal(by_spec["equity"], result["equity"])


def test_calls_on_a_stock_are_assigned_and_the_shares_delivered():
    underlying, chain, terms, _ = _market()
    underlying["dividend"] = np.zeros(len(underlying["dates"]))
    result = qb.option_strategy(
        underlying,
        chain,
        terms,
        script=BUY_WRITE_SCRIPT,
        facts={"settlement": "physical"},
    )
    journal = result["journal"]
    assert "settled by delivery of the shares" in result["conventions"]
    at = journal["event"].index("assigned")
    assert journal["event"][at + 1] == "underlying_traded"
    assert journal["price"][at + 1] == journal["strike"][at]
    with pytest.raises(qb.Error, match="covered by the shares only"):
        qb.option_strategy(
            underlying,
            chain,
            terms,
            script=PUT_WRITE_SCRIPT,
            facts={"settlement": "physical"},
        )


def test_the_script_tools_read_a_script_over_options():
    checked = qb.validate_strategy(PUT_WRITE_SCRIPT)
    assert checked["ok"], checked
    assert "Sell a put" in qb.describe_strategy(PUT_WRITE_SCRIPT)
    contexts = {o["name"]: o["context"] for o in qb.strategy_grammar()["operators"]}
    assert contexts["put"] == "option contract"
    assert contexts["fill"] == "cost"


def test_scripts_and_engines_do_not_cross():
    underlying, chain, terms, settlements = _market(10)
    with pytest.raises(ValueError, match="runs with option_strategy"):
        qb.run_strategy(
            PUT_WRITE_SCRIPT,
            underlying["dates"],
            np.ones((10, 1)),
            initial_capital=1e6,
        )
    assets = 'strategy "t"\nuniverse all\nschedule rebalance monthly\nportfolio equal_weight()\n'
    with pytest.raises(ValueError, match="not over options"):
        qb.option_strategy(underlying, chain, terms, settlements, script=assets)
    with pytest.raises(ValueError, match="has no key 'side'"):
        qb.option_strategy(
            underlying,
            chain,
            terms,
            settlements,
            script=PUT_WRITE_SCRIPT,
            facts={"side": "long"},
        )
    with pytest.raises(ValueError, match="not both"):
        qb.option_strategy(
            underlying,
            chain,
            terms,
            settlements,
            spec=PUT_WRITE,
            script=PUT_WRITE_SCRIPT,
        )


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"spec": 3}, "'spec' must be a dict"),
        ({"script": 3}, "'script' must be a string"),
        ({"script": "\ud800"}, "'script' must be a string"),
        (
            {"script": PUT_WRITE_SCRIPT, "facts": {"\ud800": 1}},
            "a key of 'facts' must be a string",
        ),
        ({"script": PUT_WRITE_SCRIPT, "facts": 3}, "'facts' must be a dict"),
        ({"script": PUT_WRITE_SCRIPT, "facts": {1: 2}}, "'facts' has no key '1'"),
        (
            {"script": PUT_WRITE_SCRIPT, "facts": {"multiplier": "100"}},
            "'multiplier' of 'facts' must be a number",
        ),
        (
            {"script": PUT_WRITE_SCRIPT, "facts": {"settlement": 1}},
            "'settlement' of 'facts' must be a string",
        ),
        (
            {"script": PUT_WRITE_SCRIPT, "facts": {"max_model_mark_age": 1.5}},
            "'max_model_mark_age' of 'facts' must be a non-negative integer",
        ),
    ],
)
def test_a_wrong_type_beside_the_spec_is_refused_by_name(arguments, message):
    underlying, chain, terms, settlements = _market(10)
    with pytest.raises(qb.Error, match=message):
        qb.option_strategy(underlying, chain, terms, settlements, **arguments)


def test_settlements_of_a_wrong_type_are_refused_by_name():
    underlying, chain, terms, _ = _market(10)
    with pytest.raises(qb.Error, match="'settlements' must be a dict"):
        qb.option_strategy(underlying, chain, terms, 3, spec=PUT_WRITE)


def test_american_parity_is_checked_at_the_spot_of_the_quotes():
    underlying, chain, terms, _ = _market()
    underlying["dividend"] = np.zeros(len(underlying["dates"]))
    terms["parity_forward"] = terms["forward"]
    terms["forward"] = terms["forward"] * 1.01
    underlying["close"] = underlying["close"] * 1.01

    def run(**change):
        return qb.option_strategy(
            underlying,
            chain,
            {**terms, **change},
            script=BUY_WRITE_SCRIPT,
            facts={"settlement": "physical"},
        )

    assert run()["unusable_days"]["date"].size == 0
    with pytest.raises(qb.Error, match="out of its American bounds"):
        run(parity_forward=None)
    with pytest.raises((qb.Error, ValueError), match="parity_forward"):
        run(parity_forward=terms["parity_forward"][1:])
