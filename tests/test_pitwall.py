"""Unit tests for Pit Wall F1 core pipeline."""

from __future__ import annotations

import json

import pytest

from pitwall.charts import (
    degradation_chart,
    driver_pace_distribution_chart,
    lap_pace_trace_chart,
    stints_timeline_chart,
    strategy_gap_chart,
    undercut_chart,
)
from pitwall.data import clean_laps, driver_pace_summary, estimate_pit_loss, stints_from_laps
from pitwall.degradation import fit_degradation_models
from pitwall.sample_data import DEMO_CIRCUITS, build_demo_race
from pitwall.strategy import (
    StintPlan,
    is_valid_dry_strategy,
    optimise_strategies,
    simulate_strategy,
    strategies_to_dataframe,
    strategy_to_json,
    strategy_to_lap_dataframe,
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
    assert len(strategy_gap_chart(ranked, safety_car_laps={28, 29, 30}).data) == 3
    assert len(stints_timeline_chart(stints, race.finishing_order).data) > 0
    assert len(undercut_chart(uc).data) == 1
    assert (
        len(
            driver_pace_distribution_chart(
                cleaned, race.total_laps, 0.035, race.finishing_order, race.team_colors
            ).data
        )
        > 0
    )
    assert len(lap_pace_trace_chart(cleaned, race.finishing_order[:3], race.team_colors).data) == 3


@pytest.mark.parametrize("circuit", list(DEMO_CIRCUITS.keys()))
def test_all_demo_circuits_run_full_pipeline(circuit: str) -> None:
    race = build_demo_race(circuit)
    cleaned = clean_laps(race.laps)
    assert not cleaned.empty
    profile = fit_degradation_models(cleaned, total_laps=race.total_laps)
    ranked = optimise_strategies(profile, total_laps=race.total_laps, pit_loss_s=estimate_pit_loss(race.laps))
    assert ranked
    assert is_valid_dry_strategy(ranked[0].stints, race.total_laps)


def test_strategy_export_csv_and_json() -> None:
    race = build_demo_race()
    profile = fit_degradation_models(clean_laps(race.laps), total_laps=race.total_laps)
    stints = [StintPlan("MEDIUM", 28), StintPlan("HARD", 43)]
    res = simulate_strategy(stints, profile, race.total_laps, pit_loss_s=22.4, safety_car_laps={27, 28})

    lap_df = strategy_to_lap_dataframe(res)
    assert len(lap_df) == race.total_laps
    assert int(lap_df["PitStop"].sum()) == 1
    assert int(lap_df.loc[lap_df["PitStop"], "Lap"].iloc[0]) == 28

    raw_json = strategy_to_json(
        res,
        race_name="2024 Mexico City Grand Prix",
        pit_loss_s=22.4,
        fuel_effect=0.035,
        safety_car_laps={27, 28},
    )
    parsed = json.loads(raw_json)
    assert parsed["pit_stops"] == 1
    assert parsed["pit_laps"] == [28]
    assert parsed["simulation_parameters"]["safety_car_laps"] == [27, 28]
    assert len(parsed["stints"]) == 2


def test_driver_pace_summary_metrics() -> None:
    race = build_demo_race("Japanese Grand Prix (Suzuka)")
    summary = driver_pace_summary(
        race.laps,
        total_laps=race.total_laps,
        finishing_order=race.finishing_order,
    )
    assert len(summary) == len(race.finishing_order)
    assert (summary["Clean Laps"] > 0).all()
    assert (summary["Consistency σ (s)"] >= 0).all()
    assert set(["Driver", "Team", "Stints", "Stops", "Fastest Lap (s)", "Fuel-Corr Median (s)"]).issubset(
        summary.columns
    )


def test_broadcast_ui_components_and_insights() -> None:
    from pitwall.ui import (
        build_degradation_insight,
        build_pace_insight,
        build_strategy_insight,
        build_undercut_insight,
        render_compound_cards,
        render_hero_panel,
        render_stint_bar,
    )

    race = build_demo_race("Mexico City Grand Prix")
    cleaned = clean_laps(race.laps)
    profile = fit_degradation_models(cleaned, total_laps=race.total_laps)
    ranked = optimise_strategies(profile, total_laps=race.total_laps, pit_loss_s=22.4, top_n=4)
    uc = undercut_window_analysis(profile, "MEDIUM", "HARD", 22, 25, race.total_laps)
    pace = driver_pace_summary(race.laps, total_laps=race.total_laps, finishing_order=race.finishing_order)

    hero_html = render_hero_panel(
        year=race.year,
        event=race.event,
        total_laps=race.total_laps,
        pit_loss_s=22.4,
        best_strategy=ranked[0],
        runner_up=ranked[1],
        sc_laps={28, 29, 30},
    )
    assert "Mexico City Grand Prix" in hero_html
    assert "pw-stint-track" in hero_html

    bar_html = render_stint_bar(ranked[0].stints, total_laps=race.total_laps, pit_laps=ranked[0].pit_laps)
    assert "pw-stint-seg" in bar_html

    comp_html = render_compound_cards(profile)
    assert "Blando" in comp_html and "Medio" in comp_html and "Duro" in comp_html

    assert "parada" in build_strategy_insight(ranked, {28, 29})
    assert "Blando" in build_degradation_insight(profile)
    assert "undercut" in build_undercut_insight(uc, "MEDIUM", "HARD").lower()
    assert race.finishing_order[0] in build_pace_insight(pace) or "ritmo" in build_pace_insight(pace).lower()


