"""Unit tests for Pit Wall F1 core pipeline."""

from __future__ import annotations

import pytest

from pitwall.charts import (
    degradation_chart,
    stints_timeline_chart,
    strategy_gap_chart,
    undercut_chart,
)
from pitwall.data import clean_laps, estimate_pit_loss, stints_from_laps
from pitwall.degradation import fit_degradation_models
from pitwall.sample_data import build_demo_race
from pitwall.strategy import (
    StintPlan,
    is_valid_dry_strategy,
    optimise_strategies,
    simulate_strategy,
    strategies_to_dataframe,
    undercut_window_analysis,
)


def test_clean_laps_removes_opening_and_pit_laps() -> None:
    race = build_demo_race()
    cleaned = clean_laps(race.laps)
    assert not cleaned.empty
    assert (cleaned["LapNumber"] > 1).all()
    assert (~cleaned["PitIn"]).all()
    assert (~cleaned["PitOut"]).all()
    assert (cleaned["TrackStatus"] == "1").all()


def test_estimate_pit_loss_recovers_synthetic_value() -> None:
    race = build_demo_race()
    pit_loss = estimate_pit_loss(race.laps)
    assert 20.0 <= pit_loss <= 25.0


def test_fit_degradation_recovers_compound_order() -> None:
    race = build_demo_race()
    cleaned = clean_laps(race.laps)
    profile = fit_degradation_models(cleaned, total_laps=race.total_laps)

    soft = profile.models["SOFT"]
    med = profile.models["MEDIUM"]
    hard = profile.models["HARD"]

    assert not soft.is_fallback
    assert not med.is_fallback
    assert not hard.is_fallback
    # Soft should be faster fresh and degrade faster than Medium, which degrades faster than Hard
    assert soft.base_pace_s < med.base_pace_s < hard.base_pace_s
    assert soft.deg_per_lap_s > med.deg_per_lap_s > hard.deg_per_lap_s


def test_strategy_validation_enforces_f1_dry_rules() -> None:
    assert is_valid_dry_strategy([StintPlan("MEDIUM", 30), StintPlan("HARD", 41)], total_laps=71)
    # Single compound violates F1 dry-race regulations
    assert not is_valid_dry_strategy([StintPlan("MEDIUM", 35), StintPlan("MEDIUM", 36)], total_laps=71)
    # Wrong total lap count
    assert not is_valid_dry_strategy([StintPlan("SOFT", 20), StintPlan("HARD", 40)], total_laps=71)


def test_safety_car_reduces_total_race_time_when_pitting_under_sc() -> None:
    race = build_demo_race()
    profile = fit_degradation_models(clean_laps(race.laps), total_laps=race.total_laps)
    stints = [StintPlan("MEDIUM", 28), StintPlan("HARD", 43)]

    normal = simulate_strategy(stints, profile, race.total_laps, pit_loss_s=22.0)
    under_sc = simulate_strategy(
        stints, profile, race.total_laps, pit_loss_s=22.0, safety_car_laps={27, 28, 29}
    )

    assert under_sc.total_time_s < normal.total_time_s
    assert pytest.approx(normal.total_time_s - under_sc.total_time_s, abs=0.01) == 9.0


def test_optimiser_returns_ranked_valid_strategies() -> None:
    race = build_demo_race()
    profile = fit_degradation_models(clean_laps(race.laps), total_laps=race.total_laps)
    ranked = optimise_strategies(profile, total_laps=race.total_laps, pit_loss_s=22.4, max_stops=2, top_n=5)

    assert len(ranked) == 5
    times = [r.total_time_s for r in ranked]
    assert times == sorted(times)
    for r in ranked:
        assert is_valid_dry_strategy(r.stints, race.total_laps)

    table = strategies_to_dataframe(ranked)
    assert len(table) == 5
    assert table.iloc[0]["Delta (s)"] == "FASTEST"


def test_undercut_analysis_positive_on_worn_tyres() -> None:
    race = build_demo_race()
    profile = fit_degradation_models(clean_laps(race.laps), total_laps=race.total_laps)
    uc = undercut_window_analysis(
        profile=profile,
        current_compound="MEDIUM",
        new_compound="HARD",
        current_tyre_age=25,
        pit_lap=26,
        total_laps=race.total_laps,
        horizon_laps=4,
    )
    assert len(uc) == 4
    assert uc["Cumulative Undercut Gain (s)"].iloc[-1] > 0


def test_charts_build_without_error() -> None:
    race = build_demo_race()
    cleaned = clean_laps(race.laps)
    profile = fit_degradation_models(cleaned, total_laps=race.total_laps)
    ranked = optimise_strategies(profile, total_laps=race.total_laps, pit_loss_s=22.4, top_n=3)
    stints = stints_from_laps(race.laps)
    uc = undercut_window_analysis(profile, "MEDIUM", "HARD", 22, 24, race.total_laps)

    assert len(degradation_chart(cleaned, profile, race.total_laps).data) >= 3
    assert len(strategy_gap_chart(ranked).data) == 3
    assert len(stints_timeline_chart(stints, race.finishing_order).data) > 0
    assert len(undercut_chart(uc).data) == 1
