import pandas as pd

from src.real_yield import classify_trend, describe_series, rate_quadrant


def monthly_series(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2024-01-31", periods=len(values), freq="ME"))


def test_confirmed_three_month_move_classifies_direction() -> None:
    rising = monthly_series([1.0, 1.02, 1.04, 1.06, 1.15, 1.25])
    falling = monthly_series([2.0, 1.98, 1.96, 1.94, 1.85, 1.75])

    assert classify_trend(rising, 0.10, 0.21) == "Rising"
    assert classify_trend(falling, -0.10, -0.21) == "Falling"


def test_daily_noise_does_not_override_missing_confirmation() -> None:
    values = monthly_series([1.0, 1.01, 1.02, 1.03, 1.04, 1.05])
    assert classify_trend(values, -0.01, 0.05) == "Stable"


def test_series_state_has_distribution_statistics() -> None:
    values = pd.Series(
        range(36),
        index=pd.date_range(end=pd.Timestamp.today().normalize(), periods=36, freq="ME"),
        dtype=float,
    )
    state = describe_series("Test", "TEST", values)
    assert state.current is not None
    assert state.percentile is not None
    assert state.z_score is not None


def test_quadrant_requires_both_series() -> None:
    assert rate_quadrant("Falling", "Rising") == "Real Yield Down + Breakeven Up"
    assert rate_quadrant("Unavailable", "Rising") == "Unavailable / Incomplete"

