from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data_sources import fred
from src.real_yield import RealYieldSnapshot, build_real_yield_snapshot, clean, format_yield
from src.treasury_flows import build_treasury_evidence


MARKET_SERIES = {
    "broad_dollar": "DTWEXBGS",
    "gold": "GOLDAMGBD228NLBM",
    "em_dollar": "TWEXEMEGSMTH",
    "risk_proxy": "SP500",
    "fed_balance_sheet": "WALCL",
    "credit_spread": "BAA10Y",
    "vix": "VIXCLS",
}


@dataclass(frozen=True)
class MarketState:
    name: str
    series_id: str
    current: float | None
    change_1m_pct: float | None
    change_3m_pct: float | None
    change_6m_pct: float | None
    trend: str
    latest_date: str | None


@dataclass(frozen=True)
class DollarTideResult:
    rates: RealYieldSnapshot
    markets: dict[str, MarketState]
    verdict: str
    why: str
    observations: list[str]
    inferences: list[str]
    unsupported_claims: list[str]
    liquidity_context: str
    treasury_quality: str
    missing: list[dict[str, str]]


def build_dollar_tide(
    config: dict[str, Any],
    market_view: str | None = None,
    liquidity_context: str = "Unavailable",
) -> DollarTideResult:
    rates = build_real_yield_snapshot(config)
    configured = config.get("real_yield", {}).get("market_series", {})
    markets = {
        key: describe_market(key, configured.get(key, series_id), fred.fetch_series(configured.get(key, series_id), config))
        for key, series_id in MARKET_SERIES.items()
    }
    real_falling = rates.states["real_10y"].trend == "Falling"
    usd_weak = markets["broad_dollar"].trend == "Falling"
    gold_up = markets["gold"].trend == "Rising"
    em_confirm = markets["em_dollar"].trend == "Falling"  # index is USD versus EM currencies
    stress = markets["vix"].trend == "Rising" or markets["credit_spread"].trend == "Rising"
    available_core = sum(
        value is not None
        for value in (
            rates.states["real_10y"].current,
            markets["broad_dollar"].current,
            markets["gold"].current,
        )
    )
    if available_core < 2:
        verdict = "INSUFFICIENT DATA"
    elif real_falling and usd_weak and gold_up and em_confirm and not stress:
        verdict = "SUPPORTED"
    elif real_falling and gold_up and (not usd_weak or not em_confirm or stress):
        verdict = "PARTIALLY SUPPORTED"
    else:
        verdict = "NOT SUPPORTED"
    why = verdict_reason(verdict, real_falling, usd_weak, gold_up, em_confirm, stress)
    evidence = build_treasury_evidence(rates)
    missing = missing_market_data(markets)
    unsupported = []
    if market_view:
        unsupported.append(
            f'Manual narrative received: "{market_view}". Its causal or intent language is not accepted without direct flow or documentary evidence.'
        )
    unsupported.append("A direct transfer from Treasuries into gold cannot be inferred from price co-movement.")
    return DollarTideResult(
        rates=rates,
        markets=markets,
        verdict=verdict,
        why=why,
        observations=[
            f"Real-yield trend: {rates.states['real_10y'].trend}",
            f"Broad-dollar trend: {markets['broad_dollar'].trend}",
            f"Gold trend: {markets['gold'].trend}",
            f"EM currency context: {markets['em_dollar'].trend}",
            f"Market-stress confirmation: {'present' if stress else 'not confirmed'}",
        ],
        inferences=[
            "The observed price relationships are consistent with this narrative." if verdict in {"SUPPORTED", "PARTIALLY SUPPORTED"} else "The observed price relationships do not currently provide the narrative's required confirmation.",
            f"Global liquidity context: {liquidity_context}.",
        ],
        unsupported_claims=unsupported,
        liquidity_context=liquidity_context,
        treasury_quality=evidence.quality,
        missing=missing,
    )


def describe_market(name: str, series_id: str, series: pd.Series) -> MarketState:
    values = clean(series)
    if values.empty:
        return MarketState(name, series_id, None, None, None, None, "Unavailable", None)
    changes = {months: percent_change(values, months) for months in (1, 3, 6)}
    monthly_returns = values.resample("ME").last().pct_change(fill_method=None).dropna() * 100
    scale = float(monthly_returns.tail(120).abs().median()) if not monthly_returns.empty else 0
    threshold = max(0.25, scale * 0.75)
    trend = "Stable"
    if changes[3] is not None and changes[1] is not None:
        if changes[3] >= threshold and changes[1] > 0:
            trend = "Rising"
        elif changes[3] <= -threshold and changes[1] < 0:
            trend = "Falling"
    return MarketState(
        name=name.replace("_", " ").title(),
        series_id=series_id,
        current=float(values.iloc[-1]),
        change_1m_pct=changes[1],
        change_3m_pct=changes[3],
        change_6m_pct=changes[6],
        trend=trend,
        latest_date=values.index[-1].date().isoformat(),
    )


def render_dollar_tide(result: DollarTideResult, details: bool = False) -> str:
    rates = result.rates.states
    markets = result.markets
    lines = [
        "DOLLAR TIDE NARRATIVE STRESS TEST",
        "=================================================",
        'Default Narrative: "Falling US real yields cause dollar capital to leave the United States and flow into gold and emerging markets."',
        f"Verdict: {result.verdict}",
        f"Why: {result.why}",
        "",
        f"10Y TIPS Real Yield: {format_yield(rates['real_10y'].current)} ({rates['real_10y'].trend})",
        f"Nominal 10Y Trend: {rates['nominal_10y'].trend}",
        f"10Y Breakeven Trend: {rates['breakeven_10y'].trend}",
        f"Broad Dollar Trend: {markets['broad_dollar'].trend}",
        f"Gold Trend: {markets['gold'].trend}",
        f"EM FX Context: {markets['em_dollar'].trend}",
        f"Global Liquidity: {result.liquidity_context}",
        f"Treasury Flow Evidence: {result.treasury_quality}",
    ]
    if details:
        lines.extend(
            [
                "",
                "OBSERVABLE RELATIONSHIPS",
                *[f"- {line}" for line in result.observations],
                "",
                "REASONABLE MACRO INFERENCE",
                *[f"- {line}" for line in result.inferences],
                "",
                "UNSUPPORTED / UNPROVEN CLAIMS",
                *[f"- {line}" for line in result.unsupported_claims],
            ]
        )
    lines.extend(["", render_coverage(result)])
    return "\n".join(lines)


def render_gold_drivers(result: DollarTideResult) -> str:
    gold = result.markets["gold"]
    real = result.rates.states["real_10y"]
    dollar = result.markets["broad_dollar"]
    stress = result.markets["vix"]
    effects = [
        ("Real-Yield Effect", "supportive" if real.trend == "Falling" else "restrictive" if real.trend == "Rising" else "unclear"),
        ("Dollar Effect", "supportive" if dollar.trend == "Falling" else "restrictive" if dollar.trend == "Rising" else "unclear"),
        ("Inflation/Fiscal Effect", result.rates.term_premium_context),
        ("Safe-Haven Effect", "possible stress support" if stress.trend == "Rising" else "not confirmed by VIX trend"),
    ]
    supportive = [name for name, effect in effects[:2] if effect == "supportive"]
    dominant = ", ".join(supportive) if supportive else "No single observable driver dominates"
    confidence = "PARTIAL" if gold.current is not None and real.current is not None else "LOW"
    return "\n".join(
        [
            "GOLD MACRO DRIVER CHECK",
            "=================================================",
            f"Gold Trend: {gold.trend}",
            *[f"{name}: {effect}" for name, effect in effects],
            f"Flow Confirmation: {result.treasury_quality}",
            f"Dominant Observable Driver: {dominant}",
            f"Confidence: {confidence}",
            "Interpretation: Gold strength may be consistent with falling real yields and a weaker dollar, while direct Treasury-to-gold flow evidence is unavailable.",
            "",
            render_coverage(result),
        ]
    )


def run_historical_study(config: dict[str, Any], start_year: int = 2010) -> str:
    rates = {
        key: clean(series).resample("ME").last()
        for key, series in {
            "real": fred.fetch_series("DFII10", config),
            "breakeven": fred.fetch_series("T10YIE", config),
        }.items()
    }
    assets = {
        key: clean(fred.fetch_series(series_id, config)).resample("ME").last()
        for key, series_id in {"Gold": "GOLDAMGBD228NLBM", "Broad USD": "DTWEXBGS", "Risk Proxy": "SP500"}.items()
    }
    frame = pd.concat([rates["real"].rename("real"), rates["breakeven"].rename("breakeven")], axis=1).dropna()
    frame = frame.loc[frame.index.year >= start_year]
    frame["real_change"] = frame["real"].diff(3)
    frame["breakeven_change"] = frame["breakeven"].diff(3)
    frame["quadrant"] = np.select(
        [
            (frame["real_change"] < 0) & (frame["breakeven_change"] < 0),
            (frame["real_change"] < 0) & (frame["breakeven_change"] >= 0),
            (frame["real_change"] >= 0) & (frame["breakeven_change"] < 0),
        ],
        ["Real Down + Breakeven Down", "Real Down + Breakeven Up", "Real Up + Breakeven Down"],
        default="Real Up + Breakeven Up",
    )
    for name, series in assets.items():
        aligned = series.reindex(frame.index, method="ffill")
        frame[f"{name}_3m"] = aligned.shift(-3) / aligned - 1
        frame[f"{name}_6m"] = aligned.shift(-6) / aligned - 1
    lines = [
        "REAL YIELD HISTORICAL REGIME STUDY",
        "=================================================",
        f"Start Year: {start_year}",
        "Method: Month-end regimes use only contemporaneous and prior 3M rate changes. Forward asset returns are evaluated afterward; no future data enters classification.",
        "Language: Associations below do not establish causality.",
    ]
    coverage = [
        "",
        "DATA COVERAGE",
        "=================================================",
        f"Rates: {'available' if not frame.empty else 'insufficient'}",
        f"Dollar: {'available' if not assets['Broad USD'].empty else 'unavailable'}",
        f"Gold: {'available' if not assets['Gold'].empty else 'unavailable; stable public hook retained'}",
        "Treasury Flows: Not used; this is a price-association study",
        "Emerging Markets: No historical EM return proxy integrated",
        "Liquidity: Not used in rate-quadrant classification",
        f"Overall: {'PARTIAL' if not frame.empty else 'INSUFFICIENT DATA'}",
    ]
    if frame.empty:
        return "\n".join([*lines, "Result: INSUFFICIENT DATA", *coverage])
    for quadrant, group in frame.groupby("quadrant"):
        lines.extend(["", quadrant, f"Sample count: {len(group)}"])
        for asset in assets:
            for horizon in (3, 6):
                values = group[f"{asset}_{horizon}m"].dropna()
                if values.empty:
                    lines.append(f"- {asset} next {horizon}M: unavailable")
                    continue
                mean = float(values.mean() * 100)
                positive = float((values > 0).mean() * 100)
                se = float(values.std(ddof=1) / np.sqrt(len(values)) * 100) if len(values) > 1 else np.nan
                ci = f"[{mean - 1.96 * se:+.1f}%, {mean + 1.96 * se:+.1f}%]" if np.isfinite(se) else "N/A"
                lines.append(
                    f"- {asset} next {horizon}M: avg {mean:+.1f}%; positive {positive:.0f}%; n={len(values)}; approximate 95% CI {ci}"
                )
    lines.append("\nThese outcomes were historically associated with each quadrant; they were not necessarily caused by it.")
    lines.extend(coverage)
    return "\n".join(lines)


def verdict_reason(verdict: str, real: bool, usd: bool, gold: bool, em: bool, stress: bool) -> str:
    if verdict == "INSUFFICIENT DATA":
        return "Too few core series are available to test the narrative."
    if verdict == "SUPPORTED":
        return "Falling real yields, a weaker broad dollar, stronger gold, firmer EM currencies, and no contradictory stress signal jointly confirm the observable relationships."
    if verdict == "PARTIALLY SUPPORTED":
        return "Falling real yields and stronger gold align, but dollar, EM, or financial-stress evidence does not fully confirm."
    contradictions = []
    if not real:
        contradictions.append("real yields are not confirmed falling")
    if not usd:
        contradictions.append("the broad dollar is not confirmed weakening")
    if not gold:
        contradictions.append("gold is not confirmed rising")
    if not em:
        contradictions.append("EM currency strength is not confirmed")
    if stress:
        contradictions.append("financial stress offers an alternative explanation")
    return "; ".join(contradictions).capitalize() + "."


def missing_market_data(markets: dict[str, MarketState]) -> list[dict[str, str]]:
    expected = {
        "broad_dollar": "FRED DTWEXBGS",
        "gold": "FRED/LBMA GOLDAMGBD228NLBM",
        "em_dollar": "FRED TWEXEMEGSMTH",
        "risk_proxy": "FRED SP500",
        "fed_balance_sheet": "FRED WALCL",
        "credit_spread": "FRED BAA10Y",
        "vix": "FRED VIXCLS",
    }
    missing = [
        {
            "indicator": markets[key].name,
            "expected_source": source,
            "status": "unavailable",
            "confidence_impact": "Reduces narrative-test confidence.",
        }
        for key, source in expected.items()
        if markets[key].current is None
    ]
    missing.extend(
        [
            {
                "indicator": "Direct Treasury and gold flows",
                "expected_source": "Official Treasury/TIC or stable public fund-flow data",
                "status": "TODO adapter",
                "confidence_impact": "Prevents direct capital-transfer claims.",
            },
            {
                "indicator": "Geopolitical stress proxy",
                "expected_source": "Stable public source",
                "status": "not integrated",
                "confidence_impact": "Safe-haven attribution remains partial.",
            },
        ]
    )
    return missing


def render_coverage(result: DollarTideResult) -> str:
    markets = result.markets
    lines = [
        "DATA COVERAGE",
        "=================================================",
        f"Rates: {result.rates.coverage['Rates']}",
        f"Dollar: {'available' if markets['broad_dollar'].current is not None else 'unavailable'}",
        f"Gold: {'available' if markets['gold'].current is not None else 'unavailable'}",
        f"Treasury Flows: {result.treasury_quality}",
        f"Emerging Markets: {'partial proxy available' if markets['em_dollar'].current is not None else 'unavailable'}",
        f"Liquidity: {result.liquidity_context}",
        f"Overall: {'PARTIAL' if result.missing else 'HIGH'}",
    ]
    lines.extend(
        f"Missing: {item['indicator']} | Expected: {item['expected_source']} | Status: {item['status']} | Impact: {item['confidence_impact']}"
        for item in result.missing
    )
    return "\n".join(lines)


def percent_change(series: pd.Series, months: int) -> float | None:
    prior = series.loc[series.index <= series.index[-1] - pd.DateOffset(months=months)]
    if prior.empty or prior.iloc[-1] == 0:
        return None
    return float((series.iloc[-1] / prior.iloc[-1] - 1) * 100)
