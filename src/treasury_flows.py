from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.real_yield import RealYieldSnapshot, format_yield


@dataclass(frozen=True)
class TreasuryEvidence:
    quality: str
    price_observations: list[str]
    flow_observations: list[str]
    missing_adapters: list[dict[str, str]]
    conclusion: str


FLOW_ADAPTERS = [
    ("Treasury auction bid-to-cover and indirect bidder share", "Official U.S. Treasury auction data", "TODO adapter"),
    ("Foreign Treasury holdings", "U.S. Treasury TIC", "TODO adapter"),
    ("Bank and fund Treasury holdings", "Federal Reserve / official flow accounts", "TODO adapter"),
    ("Treasury and gold ETF flows", "Stable public fund-flow source", "TODO adapter"),
    ("Central-bank gold purchases", "Official central-bank / IMF reporting", "TODO adapter"),
]


def build_treasury_evidence(snapshot: RealYieldSnapshot, direct_flows: dict[str, Any] | None = None) -> TreasuryEvidence:
    direct_flows = direct_flows or {}
    nominal = snapshot.states["nominal_10y"]
    real = snapshot.states["real_10y"]
    price = [
        f"Nominal 10Y yield is {format_yield(nominal.current)} and trending {nominal.trend.lower()}.",
        f"10Y real yield is {format_yield(real.current)} and trending {real.trend.lower()}.",
        f"Rate decomposition is {snapshot.regime}.",
    ]
    confirmed = [f"{key}: {value}" for key, value in direct_flows.items() if value is not None]
    missing = [
        {
            "indicator": indicator,
            "expected_source": source,
            "status": status,
            "confidence_impact": "Prevents confirmation of direct capital flows.",
        }
        for indicator, source, status in FLOW_ADAPTERS
        if indicator not in direct_flows
    ]
    if len(confirmed) >= 3:
        quality = "STRONG FLOW CONFIRMATION"
    elif confirmed:
        quality = "PARTIAL FLOW CONFIRMATION"
    elif price:
        quality = "PRICE SIGNAL ONLY"
    else:
        quality = "INSUFFICIENT DATA"
    conclusion = (
        "The model observes relative-price behavior but cannot prove that Treasury capital directly moved into gold."
        if not confirmed
        else "Available direct-flow observations supplement price behavior, but do not establish a one-for-one Treasury-to-gold rotation."
    )
    return TreasuryEvidence(quality, price, confirmed, missing, conclusion)


def render_treasury_evidence(evidence: TreasuryEvidence) -> str:
    return "\n".join(
        [
            "TREASURY DEMAND EVIDENCE",
            "=================================================",
            f"Evidence Quality: {evidence.quality}",
            "",
            "Price Evidence:",
            *[f"- {item}" for item in evidence.price_observations],
            "",
            "Direct / Stronger Flow Evidence:",
            *([f"- {item}" for item in evidence.flow_observations] or ["- No direct flow series is currently integrated."]),
            "",
            f"Conclusion: {evidence.conclusion}",
            "",
            "DATA COVERAGE",
            "=================================================",
            "Rates: Available where shown above",
            "Dollar: Not required for this evidence classification",
            "Gold: Price is not direct flow evidence",
            f"Treasury Flows: {evidence.quality}",
            "Emerging Markets: Not required for this evidence classification",
            "Liquidity: Not required for this evidence classification",
            f"Overall: {'PARTIAL' if evidence.quality == 'PRICE SIGNAL ONLY' else evidence.quality}",
            *[
                f"Missing: {item['indicator']} | Expected: {item['expected_source']} | "
                f"Status: {item['status']} | Impact: {item['confidence_impact']}"
                for item in evidence.missing_adapters
            ],
        ]
    )


MOTIVE_CLAIMS = {
    "fed_debt_service": {
        "claim": "The Fed cut rates primarily to reduce government debt-service costs.",
        "alternatives": ["inflation progress", "labor-market risk", "dual-mandate considerations", "financial-condition calibration"],
    },
    "gold_treasury_rotation": {
        "claim": "The Fed stopped cutting because gold was draining demand from Treasuries.",
        "alternatives": ["sticky inflation", "resilient labor demand", "risk-management concerns", "independent gold demand drivers"],
    },
    "hawkish_messaging": {
        "claim": "Hawkish messaging was used mainly to push capital back into Treasuries.",
        "alternatives": ["inflation-risk communication", "expectations management", "policy optionality", "financial-stability calibration"],
    },
}


def render_motive_check(claim_key: str, snapshot: RealYieldSnapshot) -> str:
    if claim_key not in MOTIVE_CLAIMS:
        valid = ", ".join(MOTIVE_CLAIMS)
        raise ValueError(f"Unknown motive claim '{claim_key}'. Choose: {valid}.")
    item = MOTIVE_CLAIMS[claim_key]
    observable = [
        f"Federal Funds stance: {snapshot.states['fed_funds'].trend}",
        f"Nominal 10Y trend: {snapshot.states['nominal_10y'].trend}",
        f"Real-yield regime: {snapshot.regime}",
    ]
    return "\n".join(
        [
            "POLICY MOTIVE CLAIM CHECK",
            "=================================================",
            f"Claim: {item['claim']}",
            "Observable Evidence:",
            *[f"- {line}" for line in observable],
            "Alternative Explanations:",
            *[f"- {line}" for line in item["alternatives"]],
            "Evidence Gaps:",
            "- No direct documentary evidence establishing the claimed primary motive is integrated.",
            "- Market-price co-movement cannot identify hidden policymaker intent.",
            "Verdict: NOT TESTABLE WITH AVAILABLE DATA",
            "Interpretation: A fiscal constraint or market effect may be plausible context, but the claimed primary motive is unproven.",
            "",
            "DATA COVERAGE",
            "=================================================",
            f"Rates: {snapshot.coverage.get('Rates', 'Available where shown')}",
            "Dollar: Not sufficient to establish policy motive",
            "Gold: Not sufficient to establish policy motive",
            "Treasury Flows: Direct evidence not integrated",
            "Emerging Markets: Not sufficient to establish policy motive",
            "Liquidity: Market context cannot establish hidden intent",
            "Overall: INSUFFICIENT FOR MOTIVE ATTRIBUTION",
        ]
    )
