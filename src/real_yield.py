from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data_sources import fred


RATE_SERIES = {
    "nominal_10y": "DGS10",
    "real_10y": "DFII10",
    "breakeven_10y": "T10YIE",
    "treasury_2y": "DGS2",
    "fed_funds": "FEDFUNDS",
}


@dataclass(frozen=True)
class SeriesState:
    name: str
    series_id: str
    current: float | None
    change_1m: float | None
    change_3m: float | None
    change_6m: float | None
    change_yoy: float | None
    percentile: float | None
    z_score: float | None
    trend: str
    latest_date: str | None


@dataclass(frozen=True)
class RealYieldSnapshot:
    states: dict[str, SeriesState]
    regime: str
    quadrant: str
    interpretation: str
    term_premium_context: str
    curve_shape: float | None
    coverage: dict[str, str]
    missing: list[dict[str, str]]


def load_rate_series(config: dict[str, Any]) -> dict[str, pd.Series]:
    configured = config.get("real_yield", {}).get("fred_series", {})
    return {
        key: fred.fetch_series(configured.get(key, series_id), config)
        for key, series_id in RATE_SERIES.items()
    }


def build_real_yield_snapshot(config: dict[str, Any]) -> RealYieldSnapshot:
    raw = load_rate_series(config)
    labels = {
        "nominal_10y": "Nominal 10Y Treasury yield",
        "real_10y": "10Y TIPS real yield",
        "breakeven_10y": "10Y breakeven inflation",
        "treasury_2y": "2Y Treasury yield",
        "fed_funds": "Effective Federal Funds Rate",
    }
    states = {
        key: describe_series(labels[key], RATE_SERIES[key], series)
        for key, series in raw.items()
    }
    nominal = states["nominal_10y"]
    real = states["real_10y"]
    breakeven = states["breakeven_10y"]
    quadrant = rate_quadrant(real.trend, breakeven.trend)
    regime = classify_regime(nominal, real, breakeven, states["treasury_2y"])
    curve_shape = difference(nominal.current, states["treasury_2y"].current)
    missing = [
        {
            "indicator": state.name,
            "expected_source": f"FRED {state.series_id}",
            "status": "unavailable",
            "confidence_impact": "Reduces rate-decomposition confidence.",
        }
        for state in states.values()
        if state.current is None
    ]
    available = sum(state.current is not None for state in states.values())
    return RealYieldSnapshot(
        states=states,
        regime=regime,
        quadrant=quadrant,
        interpretation=quadrant_interpretation(quadrant),
        term_premium_context=term_premium_context(nominal, real, breakeven, states["treasury_2y"]),
        curve_shape=curve_shape,
        coverage={
            "Rates": f"{available}/{len(states)} configured rate series available",
            "Overall": coverage_label(available, len(states)),
        },
        missing=missing,
    )


def describe_series(name: str, series_id: str, series: pd.Series) -> SeriesState:
    values = clean(series)
    if values.empty:
        return SeriesState(name, series_id, None, None, None, None, None, None, None, "Unavailable", None)
    current = float(values.iloc[-1])
    changes = {months: point_change(values, months) for months in (1, 3, 6, 12)}
    history = values.loc[values.index >= values.index[-1] - pd.DateOffset(years=10)]
    percentile = float((history <= current).mean() * 100) if len(history) >= 24 else None
    std = float(history.std(ddof=0)) if len(history) >= 24 else np.nan
    z_score = float((current - history.mean()) / std) if std and np.isfinite(std) else None
    return SeriesState(
        name=name,
        series_id=series_id,
        current=current,
        change_1m=changes[1],
        change_3m=changes[3],
        change_6m=changes[6],
        change_yoy=changes[12],
        percentile=percentile,
        z_score=z_score,
        trend=classify_trend(values, changes[1], changes[3]),
        latest_date=values.index[-1].date().isoformat(),
    )


def classify_trend(series: pd.Series, one_month: float | None, three_month: float | None) -> str:
    if one_month is None or three_month is None:
        return "Unavailable"
    monthly = series.resample("ME").last().dropna().diff()
    historical_scale = float(monthly.tail(120).abs().median()) if not monthly.empty else 0.0
    material = max(0.05, historical_scale * 0.75)
    if three_month >= material and one_month > 0:
        return "Rising"
    if three_month <= -material and one_month < 0:
        return "Falling"
    return "Stable"


def classify_regime(
    nominal: SeriesState,
    real: SeriesState,
    breakeven: SeriesState,
    short_rate: SeriesState,
) -> str:
    breakeven_outpaces_real = (
        breakeven.change_3m is not None
        and real.change_3m is not None
        and breakeven.change_3m > 0
        and breakeven.change_3m > real.change_3m + 0.05
    )
    if breakeven.trend == "Rising" and (real.trend == "Falling" or breakeven_outpaces_real):
        return "INFLATION-EXPECTATION SHOCK"
    if nominal.trend == "Falling" and breakeven.trend == "Falling":
        return "DISINFLATION / GROWTH SCARE"
    if real.trend == "Falling":
        return "REAL YIELD EASING"
    if real.trend == "Rising":
        if (
            nominal.trend == "Rising"
            and breakeven.trend != "Rising"
            and short_rate.change_3m is not None
            and nominal.change_3m is not None
            and nominal.change_3m > short_rate.change_3m + 0.10
        ):
            return "TERM-PREMIUM / FISCAL PRESSURE"
        return "REAL YIELD TIGHTENING"
    if (
        nominal.trend == "Rising"
        and breakeven.trend != "Rising"
        and short_rate.trend != "Rising"
    ):
        return "TERM-PREMIUM / FISCAL PRESSURE"
    return "MIXED / NO CLEAR REGIME"


def rate_quadrant(real_trend: str, breakeven_trend: str) -> str:
    if "Unavailable" in {real_trend, breakeven_trend}:
        return "Unavailable / Incomplete"
    real_side = "Down" if real_trend == "Falling" else "Up" if real_trend == "Rising" else "Stable"
    breakeven_side = "Down" if breakeven_trend == "Falling" else "Up" if breakeven_trend == "Rising" else "Stable"
    return f"Real Yield {real_side} + Breakeven {breakeven_side}"


def quadrant_interpretation(quadrant: str) -> str:
    if quadrant == "Real Yield Down + Breakeven Down":
        return "Consistent with disinflation, growth concern, or future easing expectations. Duration is often supported; gold still depends on the dollar and risk stress."
    if quadrant == "Real Yield Down + Breakeven Up":
        return "Consistent with easier real financial conditions and reflation or fiscal-credibility concern; often supportive for gold and risk assets and potentially negative for the dollar."
    if quadrant == "Real Yield Up + Breakeven Down":
        return "Consistent with real monetary tightening and more restrictive financial conditions; often difficult for gold and long-duration risk assets."
    if quadrant == "Real Yield Up + Breakeven Up":
        return "Consistent with an inflation or fiscal/term-premium shock. Nominal bonds can face pressure; gold depends on whether inflation fear or real tightening dominates."
    return "The confirmed 1M and 3M directions do not place the market in a clean four-quadrant state."


def term_premium_context(
    nominal: SeriesState,
    real: SeriesState,
    breakeven: SeriesState,
    short_rate: SeriesState,
) -> str:
    if nominal.trend == "Rising" and breakeven.trend != "Rising" and short_rate.trend != "Rising":
        return "Nominal yields are rising without matching breakeven or short-rate confirmation. This is consistent with term-premium or fiscal-supply pressure, but no direct term-premium series is available."
    return "No independent term-premium series is configured; the model reports only a cautious residual inference from nominal, breakeven, and short-rate behavior."


def render_real_yield_report(snapshot: RealYieldSnapshot, details: bool = False) -> str:
    nominal = snapshot.states["nominal_10y"]
    real = snapshot.states["real_10y"]
    breakeven = snapshot.states["breakeven_10y"]
    lines = [
        "REAL YIELD & DOLLAR TIDE MONITOR",
        "=================================================",
        f"Nominal 10Y Yield: {format_yield(nominal.current)}",
        f"10Y TIPS Real Yield: {format_yield(real.current)}",
        f"10Y Breakeven Inflation: {format_yield(breakeven.current)}",
        f"Current Rate Decomposition: {snapshot.regime}",
        f"Rate Quadrant: {snapshot.quadrant}",
        f"Interpretation: {snapshot.interpretation}",
    ]
    if details:
        lines.extend(["", "RATE DECOMPOSITION", "================================================="])
        for state in snapshot.states.values():
            lines.extend(
                [
                    f"{state.name}:",
                    f"  Current: {format_yield(state.current)} ({state.latest_date or 'date unavailable'})",
                    f"  1M / 3M / 6M / YoY change: {format_points(state.change_1m)} / {format_points(state.change_3m)} / {format_points(state.change_6m)} / {format_points(state.change_yoy)}",
                    f"  Historical percentile / z-score: {format_number(state.percentile, '%')} / {format_number(state.z_score)}",
                    f"  Trend: {state.trend}",
                ]
            )
        lines.extend(
            [
                f"Yield-Curve Shape (10Y minus 2Y): {format_points(snapshot.curve_shape)}",
                f"Term Premium Context: {snapshot.term_premium_context}",
                "",
                "Breakeven Caveat:",
                "Breakeven inflation is not a pure inflation forecast. It also contains inflation-risk premia and liquidity differences between nominal Treasuries and TIPS.",
            ]
        )
    lines.extend(["", render_rate_coverage(snapshot)])
    return "\n".join(lines)


def render_rate_coverage(snapshot: RealYieldSnapshot) -> str:
    lines = [
        "DATA COVERAGE",
        "=================================================",
        f"Rates: {snapshot.coverage['Rates']}",
        "Dollar: Not assessed in this rate-only report",
        "Gold: Not assessed in this rate-only report",
        "Treasury Flows: Not integrated; price data is not flow data",
        "Emerging Markets: Not assessed in this rate-only report",
        "Liquidity: Not assessed in this rate-only report",
        f"Overall: {snapshot.coverage['Overall']}",
    ]
    for item in snapshot.missing:
        lines.append(
            f"Missing: {item['indicator']} | Expected: {item['expected_source']} | "
            f"Status: {item['status']} | Impact: {item['confidence_impact']}"
        )
    return "\n".join(lines)


def clean(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="date"))
    values = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    return values.loc[values.index <= pd.Timestamp.today().normalize()]


def point_change(series: pd.Series, months: int) -> float | None:
    target = series.index[-1] - pd.DateOffset(months=months)
    prior = series.loc[series.index <= target]
    return None if prior.empty else float(series.iloc[-1] - prior.iloc[-1])


def difference(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else left - right


def coverage_label(available: int, expected: int) -> str:
    ratio = available / expected if expected else 0
    return "HIGH" if ratio >= 0.8 else "PARTIAL" if ratio >= 0.5 else "LOW"


def format_yield(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}%"


def format_points(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f} pp"


def format_number(value: float | None, suffix: str = "") -> str:
    return "N/A" if value is None else f"{value:.1f}{suffix}"
