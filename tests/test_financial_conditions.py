import pandas as pd

from src.indicators import IndicatorSet, build_us_indicators
from src.liquidity import financial_conditions_driver
from src.probability_model import feature_block, latest_feature_values
from src.scoring import classify_anfci, classify_nfci_change, score_financial_stress


def weekly(values):
    return pd.Series(values, index=pd.date_range("2026-01-02", periods=len(values), freq="W-FRI"))


def test_us_indicators_read_nfci_level_and_13_week_change():
    nfci = weekly([-0.6] * 10 + [-0.5 + 0.01 * i for i in range(10)])
    values = build_us_indicators({"nfci": nfci, "anfci": weekly([-0.2] * 20)})
    assert values["nfci"] == nfci.iloc[-1]
    assert values["anfci"] == -0.2
    assert round(values["nfci_change_13w"], 4) == round(nfci.iloc[-1] - nfci.iloc[-14], 4)


def test_short_nfci_history_gives_no_change():
    assert build_us_indicators({"nfci": weekly([-0.5] * 5)})["nfci_change_13w"] is None


def test_anfci_and_change_thresholds():
    assert classify_anfci(0.1)[1] == "HIGH"
    assert classify_anfci(-0.1)[1] == "MODERATE"
    assert classify_anfci(-0.44)[1] == "LOW"
    assert classify_anfci(None)[1] == "UNKNOWN"
    assert classify_nfci_change(0.25)[1] == "HIGH"
    assert classify_nfci_change(0.15)[1] == "MODERATE"
    assert classify_nfci_change(0.098)[1] == "LOW"


def test_financial_block_shows_fci_but_does_not_score_it():
    base = {"vix": 28.4, "credit_spread_change": -0.01}
    without = score_financial_stress(IndicatorSet(values=dict(base)))
    tight = score_financial_stress(IndicatorSet(values={**base, "anfci": 0.5, "nfci": 0.6, "nfci_change_13w": 0.4}))
    assert tight.score == without.score and tight.label == without.label
    assert (tight.available, tight.expected) == (without.available, without.expected) == (2, 2)
    fci = [item for item in tight.evidence if "NFCI" in item.name]
    assert [item.classification for item in fci] == ["HIGH", "HIGH"]
    assert all(item.score_contribution == 0 for item in fci)
    assert any("failed the 2005-2026 US backtest" in note for note in tight.notes)


def test_non_us_financial_block_is_unchanged():
    block = score_financial_stress(IndicatorSet(values={"vix": 20.0}))
    assert not any("NFCI" in item.name for item in block.evidence)


def test_liquidity_driver_states():
    assert financial_conditions_driver(None, None).classification == "MISSING DATA"
    assert financial_conditions_driver(0.2, 0.0).score_effect == -8
    assert financial_conditions_driver(-0.1, 0.0).score_effect == -4
    assert financial_conditions_driver(-0.5, 0.3).score_effect == -4
    assert financial_conditions_driver(-0.44, 0.098).score_effect == 0
    assert financial_conditions_driver(-0.7, 0.05).score_effect == 5
    assert financial_conditions_driver(-0.7, 0.15).score_effect == 0


def test_probability_model_carries_fci_features_in_financial_block():
    values = latest_feature_values({"anfci": weekly([-0.3] * 20), "nfci": weekly([-0.5] * 20)})
    assert values["anfci"] == -0.3
    assert values["nfci_change_13w"] == 0.0
    assert feature_block("anfci") == feature_block("nfci_change_13w") == "Financial"
