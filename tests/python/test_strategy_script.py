import json

import pytest

import quantbacktest as qb

MOMENTUM = """strategy "Momentum 12-1, top decile"
universe sp500_members
schedule rebalance monthly, execute next_close
signal mom = momentum(lookback=12m, skip=1m)  # Jegadeesh & Titman (1993)
score s = rank(mom) within universe
portfolio long_short(s, long=top 10%)
overlay target_volatility(10%, estimator=realized(126d))
costs proportional(5bp), impact(sqrt, coefficient=0.1)
"""


def test_a_valid_script_has_its_canonical_form_fingerprint_and_read_back():
    v = qb.validate_strategy(MOMENTUM)
    assert v["ok"]
    assert v["errors"] == []
    canonical = json.loads(v["canonical"])
    assert canonical["language"] == 2
    assert canonical["universe"] == "sp500_members"
    assert canonical["signals"][0]["name"] == "mom"
    assert len(v["fingerprint"]) == 64
    assert v["warm_up"] == {
        "months": 12,
        "days": 252,
        "text": "12 months, or 252 trading days, whichever is longer",
    }
    assert "from 12 months ago to 1 month ago" in v["read_back"]
    assert qb.describe_strategy(MOMENTUM) == v["read_back"]


def test_the_fingerprint_ignores_the_title_and_the_writing():
    other = MOMENTUM.replace("Momentum 12-1, top decile", "Another name").replace(
        "momentum(lookback=12m, skip=1m)", "momentum(skip=1m, lookback=1y)"
    )
    assert (
        qb.validate_strategy(other)["fingerprint"]
        == qb.validate_strategy(MOMENTUM)["fingerprint"]
    )


def test_an_invalid_script_returns_located_errors_and_never_raises():
    v = qb.validate_strategy(MOMENTUM.replace("volatility(10%,", "volatility(0.1,"))
    assert not v["ok"]
    assert v["canonical"] is None and v["fingerprint"] is None
    assert v["errors"] == [
        {
            "line": 7,
            "column": 27,
            "message": "'target' of target_volatility expects a fraction (10% or 5bp); "
            "this is a plain number: write a fraction with its unit, 10% rather than 0.1",
        }
    ]
    assert not qb.validate_strategy("\x00\xff(((")["ok"]
    with pytest.raises(qb.Error, match="line 7, column 27"):
        qb.describe_strategy(MOMENTUM.replace("volatility(10%,", "volatility(0.1,"))


def test_what_the_run_allows_is_checked():
    script = MOMENTUM.replace(
        "target_volatility(10%, ", "target_volatility(10%, max_gross=150%, "
    )
    assert not qb.validate_strategy(script)["ok"]
    assert qb.validate_strategy(script, allow_borrowing=True)["ok"]


def test_the_grammar_is_exported_from_the_registry():
    g = qb.strategy_grammar()
    assert g["version"] == 2
    assert 'selection  = ( "top" | "bottom" )' in g["ebnf"]
    by_name = {(o["name"], o["context"]): o for o in g["operators"]}
    momentum = by_name[("momentum", "expression")]
    assert momentum["returns"] == "cross_section"
    assert momentum["reference"].startswith("Jegadeesh and Titman (1993)")
    lookback = momentum["parameters"][0]
    assert lookback["name"] == "lookback"
    assert lookback["types"] == ["days", "months"]
    # A named signal (B12): what the paper chose has no default, and is said.
    assert momentum["family"] == "signal"
    assert lookback["default"] is None and lookback["required"]
    assert "Jegadeesh and Titman" in lookback["paper"]
    assert momentum["available"]
    assert by_name[("reversal", "expression")]["runs_in"] == "B12"
    assert by_name[("rank_weights", "portfolio")]["runs_in"] == "B13"
    assert by_name[("rank_weights", "portfolio")]["available"]
    assert by_name[("buy_hold_band", "overlay")]["available"]
    assert by_name[("buy_hold_band", "overlay")]["runs_in"] == "B16"
    assert by_name[("lag", "expression")]["returns"] == "the type of x"
    # Pairs (ADR-022): nothing has a default, and each says what the paper chose.
    pairs = by_name[("pairs_distance", "portfolio")]
    assert pairs["available"] and pairs["runs_in"] == "B19"
    assert len(pairs["parameters"]) == 9
    for parameter in pairs["parameters"]:
        assert parameter["required"] and parameter["default"] is None
        assert "Gatev, Goetzmann and Rouwenhorst" in parameter["paper"]


def test_the_corpus_validates_with_its_fingerprints():
    corpus = qb.strategy_corpus()
    assert len(corpus) >= 10
    for entry in corpus:
        v = qb.validate_strategy(
            entry["script"],
            allow_short=entry["allow_short"],
            allow_borrowing=entry["allow_borrowing"],
        )
        assert v["ok"], entry["script"]
        assert v["fingerprint"] == entry["fingerprint"]
        assert entry["sentence"]


def test_every_script_of_the_corpus_is_described():
    """Issue #91: a script that sells short could not be read back."""
    for entry in qb.strategy_corpus():
        allowed = {k: entry[k] for k in ("allow_short", "allow_borrowing")}
        read_back = qb.describe_strategy(entry["script"], **allowed)
        assert (
            read_back == qb.validate_strategy(entry["script"], **allowed)["read_back"]
        )
        if entry["allow_short"]:
            with pytest.raises(qb.Error, match="must allow short selling"):
                qb.describe_strategy(entry["script"])
