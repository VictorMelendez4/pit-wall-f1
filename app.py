"""Streamlit web app for Pit Wall F1."""

from __future__ import annotations

import streamlit as st

from pitwall import SLICK_COMPOUNDS
from pitwall.charts import (
    degradation_chart,
    stints_timeline_chart,
    strategy_gap_chart,
    undercut_chart,
)
from pitwall.data import (
    RaceData,
    clean_laps,
    estimate_pit_loss,
    get_completed_races,
    load_race,
    stints_from_laps,
)
from pitwall.degradation import DEFAULT_FUEL_EFFECT_S_PER_LAP, fit_degradation_models
from pitwall.sample_data import DEMO_CIRCUITS, build_demo_race
from pitwall.strategy import (
    StintPlan,
    is_valid_dry_strategy,
    optimise_strategies,
    simulate_strategy,
    strategies_to_dataframe,
    undercut_window_analysis,
)

st.set_page_config(
    page_title="Pit Wall F1 — Race Strategy Simulator",
    page_icon="🏎️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_schedule(year: int) -> list[str]:
    return get_completed_races(year)


@st.cache_data(show_spinner=False)
def cached_race(year: int, event: str) -> RaceData:
    return load_race(year, event)


st.title("🏎️ Pit Wall F1 — Race Strategy Simulator")
st.caption(
    "Fuel-corrected tyre degradation modelling, 1-stop / 2-stop strategy optimisation, "
    "and undercut analysis powered by FastF1."
)

# --- Sidebar controls ---
with st.sidebar:
    st.header("Race Selection")
    data_source = st.radio(
        "Data source",
        options=["Demo Races (Instant)", "Live FastF1 Telemetry"],
        index=0,
    )

    race: RaceData | None = None
    if data_source == "Demo Races (Instant)":
        circuit = st.selectbox("Circuit", options=list(DEMO_CIRCUITS.keys()), index=0)
        race = build_demo_race(circuit)
    else:
        year = st.selectbox("Season", options=[2025, 2024, 2023, 2022], index=1)
        try:
            events = cached_schedule(year)
        except Exception as exc:
            st.error(f"Could not fetch {year} schedule from FastF1: {exc}")
            events = []

        if events:
            default_idx = next((i for i, e in enumerate(events) if "Mexico" in e), 0)
            event_name = st.selectbox("Grand Prix", options=events, index=default_idx)
            if st.button("Load Race Data", type="primary", use_container_width=True):
                with st.spinner(f"Loading {year} {event_name} via FastF1..."):
                    try:
                        st.session_state["loaded_race"] = cached_race(year, event_name)
                    except Exception as exc:
                        st.error(str(exc))
                        st.stop()
            race = st.session_state.get("loaded_race")
            if race is None:
                st.info("Click **Load Race Data** to download telemetry (cached locally after first load).")
                st.stop()
        else:
            st.stop()

    st.divider()
    st.header("Simulation Parameters")
    estimated_pit_loss = estimate_pit_loss(race.laps)
    pit_loss_s = st.slider(
        "Pit stop time loss (s)",
        min_value=14.0,
        max_value=32.0,
        value=round(estimated_pit_loss, 1),
        step=0.2,
    )
    fuel_effect = st.slider(
        "Fuel effect (s/lap lighter)",
        min_value=0.015,
        max_value=0.060,
        value=DEFAULT_FUEL_EFFECT_S_PER_LAP,
        step=0.005,
        format="%.3f",
    )
    max_stops = st.radio("Max pit stops", options=[1, 2], index=1, horizontal=True)

    sc_enabled = st.checkbox("Simulate Safety Car window", value=False)
    sc_laps: set[int] = set()
    if sc_enabled:
        sc_start, sc_end = st.slider(
            "Safety Car laps",
            min_value=5,
            max_value=race.total_laps - 5,
            value=(int(race.total_laps * 0.4), int(race.total_laps * 0.4) + 3),
        )
        sc_laps = set(range(sc_start, sc_end + 1))

# --- Fit models & run optimiser ---
clean = clean_laps(race.laps)
if clean.empty:
    st.warning("This race had no clean slick-tyre laps (likely wet race). Try another Grand Prix.")
    st.stop()

profile = fit_degradation_models(clean, total_laps=race.total_laps, fuel_effect=fuel_effect)
top_strategies = optimise_strategies(
    profile=profile,
    total_laps=race.total_laps,
    pit_loss_s=pit_loss_s,
    max_stops=max_stops,
    safety_car_laps=sc_laps,
)

# --- Header KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Grand Prix", f"{race.year} {race.event}")
c2.metric("Race Distance", f"{race.total_laps} laps")
c3.metric("Estimated Pit Loss", f"{estimated_pit_loss:.1f} s")
c4.metric("Best Strategy", top_strategies[0].label if top_strategies else "N/A")

tab_deg, tab_opt, tab_custom, tab_under = st.tabs(
    ["📈 Tyre Degradation", "🏁 Strategy Optimiser", "🛠️ Custom Strategy", "⚡ Undercut & Stints"]
)

with tab_deg:
    st.plotly_chart(degradation_chart(clean, profile, race.total_laps), use_container_width=True)
    st.subheader("Fitted Compound Parameters")
    st.dataframe(profile.to_dataframe(), use_container_width=True, hide_index=True)

with tab_opt:
    if not top_strategies:
        st.warning("No valid dry strategies found for the selected parameters.")
    else:
        st.subheader("Top Ranked Strategies")
        st.dataframe(strategies_to_dataframe(top_strategies), use_container_width=True, hide_index=True)
        st.plotly_chart(strategy_gap_chart(top_strategies[:5]), use_container_width=True)

with tab_custom:
    st.subheader("Build & Compare Your Own Strategy")
    stops = st.radio("Number of pit stops", options=[1, 2], index=0, horizontal=True, key="custom_stops")

    if stops == 1:
        col_a, col_b, col_c = st.columns(3)
        c_s1 = col_a.selectbox("Stint 1 Compound", SLICK_COMPOUNDS, index=1, key="c1_1")
        c_s2 = col_b.selectbox("Stint 2 Compound", SLICK_COMPOUNDS, index=2, key="c1_2")
        pit1 = col_c.slider("Pit Lap", 5, race.total_laps - 5, int(race.total_laps * 0.4))
        custom_stints = [StintPlan(c_s1, pit1), StintPlan(c_s2, race.total_laps - pit1)]
    else:
        col_a, col_b, col_c = st.columns(3)
        c_s1 = col_a.selectbox("Stint 1 Compound", SLICK_COMPOUNDS, index=0, key="c2_1")
        c_s2 = col_b.selectbox("Stint 2 Compound", SLICK_COMPOUNDS, index=1, key="c2_2")
        c_s3 = col_c.selectbox("Stint 3 Compound", SLICK_COMPOUNDS, index=2, key="c2_3")
        p1, p2 = st.slider(
            "Pit Laps (Stop 1 & Stop 2)",
            min_value=5,
            max_value=race.total_laps - 5,
            value=(int(race.total_laps * 0.28), int(race.total_laps * 0.65)),
        )
        if p2 <= p1:
            p2 = min(race.total_laps - 1, p1 + 1)
        custom_stints = [
            StintPlan(c_s1, p1),
            StintPlan(c_s2, p2 - p1),
            StintPlan(c_s3, race.total_laps - p2),
        ]

    if not is_valid_dry_strategy(custom_stints, race.total_laps):
        st.error("Dry F1 regulations require at least **two different slick compounds**.")
    else:
        custom_res = simulate_strategy(
            custom_stints, profile, race.total_laps, pit_loss_s, safety_car_laps=sc_laps
        )
        compare_list = [custom_res] + top_strategies[:3]
        delta_best = custom_res.total_time_s - top_strategies[0].total_time_s
        st.metric(
            label=f"Your Strategy: {custom_res.label}",
            value=f"{int(custom_res.total_time_s // 60)}:{custom_res.total_time_s % 60:06.3f}",
            delta=f"{delta_best:+.2f} s vs optimal",
            delta_color="inverse",
        )
        st.plotly_chart(strategy_gap_chart(compare_list), use_container_width=True)

with tab_under:
    st.subheader("Undercut Window Calculator")
    u1, u2, u3, u4 = st.columns(4)
    old_comp = u1.selectbox("Current (worn) compound", SLICK_COMPOUNDS, index=1)
    new_comp = u2.selectbox("New (fresh) compound", SLICK_COMPOUNDS, index=2)
    tyre_age = u3.slider("Current tyre age (laps)", 5, 40, 22)
    pit_lap = u4.slider("Pit lap", 8, race.total_laps - 6, min(25, race.total_laps - 6))

    uc_df = undercut_window_analysis(
        profile=profile,
        current_compound=old_comp,
        new_compound=new_comp,
        current_tyre_age=tyre_age,
        pit_lap=pit_lap,
        total_laps=race.total_laps,
        horizon_laps=5,
    )
    st.plotly_chart(undercut_chart(uc_df), use_container_width=True)
    st.dataframe(uc_df, use_container_width=True, hide_index=True)

    st.divider()
    stints_df = stints_from_laps(race.laps)
    st.plotly_chart(
        stints_timeline_chart(stints_df, race.finishing_order, top_n=12),
        use_container_width=True,
    )
