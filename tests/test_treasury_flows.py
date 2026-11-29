from src.real_yield import RealYieldSnapshot, SeriesState
from src.treasury_flows import build_treasury_evidence, render_motive_check


def snapshot() -> RealYieldSnapshot:
    state = SeriesState("Rate", "TEST", 2.0, -0.1, -0.2, -0.3, 0.1, 50.0, 0.0, "Falling", "2026-01-01")
    states = {
        "nominal_10y": state,
        "real_10y": state,
        "breakeven_10y": state,
        "treasury_2y": state,
        "fed_funds": state,
    }
    return RealYieldSnapshot(states, "REAL YIELD EASING", "Real Yield Down + Breakeven Down", "", "", 0.0, {}, [])


def test_prices_alone_never_become_flow_confirmation() -> None:
    evidence = build_treasury_evidence(snapshot())
    assert evidence.quality == "PRICE SIGNAL ONLY"
    assert "cannot prove" in evidence.conclusion


def test_hidden_motive_defaults_to_not_testable() -> None:
    report = render_motive_check("fed_debt_service", snapshot())
    assert "Verdict: NOT TESTABLE WITH AVAILABLE DATA" in report
    assert "primary motive is unproven" in report

