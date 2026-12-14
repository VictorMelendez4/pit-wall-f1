"""Streamlit web app for Pit Wall F1 (F1 Broadcast UI)."""

from __future__ import annotations

import streamlit as st

from pitwall import SLICK_COMPOUNDS
from pitwall.charts import (
    degradation_chart,
    driver_pace_distribution_chart,
    lap_pace_trace_chart,
    stints_timeline_chart,
    strategy_gap_chart,
    undercut_chart,
)
from pitwall.data import (
    RaceData,
    clean_laps,
    driver_pace_summary,
    estimate_pit_loss,
    get_completed_races,
    load_race,
    stints_from_laps,
)
from pitwall.degradation import DEFAULT_FUEL_EFFECT_S_PER_LAP, fit_degradation_models
from pitwall.sample_data import DEMO_CIRCUITS, build_demo_race
from pitwall.strategy import (
    StintPlan,
    StrategyResult,
    is_valid_dry_strategy,
    optimise_strategies,
    simulate_strategy,
    strategies_to_dataframe,
    strategy_to_json,
    strategy_to_lap_dataframe,
    undercut_window_analysis,
)
from pitwall.ui import (
    COMPOUND_LABELS_ES,
    broadcast_css,
    build_degradation_insight,
    build_pace_insight,
    build_strategy_insight,
    build_undercut_insight,
    format_race_time,
    render_compound_cards,
    render_hero_panel,
    render_insight_card,
    render_masthead,
    render_section_header,
    render_stint_bar,
)

st.set_page_config(
    page_title="Pit Wall F1 — Simulador de Estrategia",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(broadcast_css(), unsafe_allow_html=True)


def _slugify(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")


def _compound_display(comp: str) -> str:
    return f"{COMPOUND_LABELS_ES.get(comp, comp)} ({comp[0]})"


def _render_export_buttons(
    result: StrategyResult,
    race_name: str,
    pit_loss_s: float,
    fuel_effect: float,
    sc_laps: set[int],
    key_prefix: str,
) -> None:
    slug = _slugify(race_name)
    lap_csv = strategy_to_lap_dataframe(result).to_csv(index=False)
    summary_json = strategy_to_json(
        result=result,
        race_name=race_name,
        pit_loss_s=pit_loss_s,
        fuel_effect=fuel_effect,
        safety_car_laps=sc_laps,
    )
    e1, e2, _ = st.columns([1.3, 1.3, 3.4])
    e1.download_button(
        label="Descargar vuelta a vuelta (CSV)",
        data=lap_csv,
        file_name=f"pitwall_{slug}_vueltas.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"{key_prefix}_csv",
    )
    e2.download_button(
        label="Descargar resumen (JSON)",
        data=summary_json,
        file_name=f"pitwall_{slug}_estrategia.json",
        mime="application/json",
        use_container_width=True,
        key=f"{key_prefix}_json",
    )


@st.cache_data(show_spinner=False)
def cached_schedule(year: int) -> list[str]:
    return get_completed_races(year)


@st.cache_data(show_spinner=False)
def cached_race(year: int, event: str) -> RaceData:
    return load_race(year, event)


# --- Top Command Bar (full-width, no sidebar) ---
sc_enabled_state = bool(st.session_state.get("sc_enabled", False))
source_state = st.session_state.get("data_source", "Demo instantáneo")
st.markdown(
    render_masthead(
        source_label="Modo Demo · 6 circuitos" if source_state == "Demo instantáneo" else "Telemetría FastF1",
        sc_active=sc_enabled_state,
    ),
    unsafe_allow_html=True,
)

ctrl_source, ctrl_circuit, ctrl_stops, ctrl_sc, ctrl_adv = st.columns([1.35, 2.2, 1.15, 1.05, 1.25])

with ctrl_source:
    data_source = st.selectbox(
        "Fuente de datos",
        options=["Demo instantáneo", "FastF1 en vivo"],
        index=0,
        key="data_source",
        help="El modo Demo carga 6 circuitos al instante sin descargas; FastF1 conecta con telemetría real.",
    )

race: RaceData | None = None
with ctrl_circuit:
    if data_source == "Demo instantáneo":
        circuit = st.selectbox(
            "Gran Premio",
            options=list(DEMO_CIRCUITS.keys()),
            index=0,
            key="demo_circuit",
        )
        race = build_demo_race(circuit)
    else:
        y_col, gp_col, btn_col = st.columns([0.9, 1.9, 1.0])
        year = y_col.selectbox("Año", options=[2025, 2024, 2023, 2022], index=1, key="f1_year")
        try:
            events = cached_schedule(year)
        except Exception as exc:
            st.error(f"No se pudo cargar el calendario {year} desde FastF1: {exc}")
            events = []
        if events:
            default_idx = next((i for i, e in enumerate(events) if "Mexico" in e), 0)
            event_name = gp_col.selectbox("Carrera", options=events, index=default_idx, key="f1_event")
            with btn_col:
                st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
                if st.button("Cargar", type="primary", use_container_width=True):
                    with st.spinner(f"Descargando {year} {event_name}..."):
                        try:
                            st.session_state["loaded_race"] = cached_race(year, event_name)
                        except Exception as exc:
                            st.error(str(exc))
                            st.stop()
            race = st.session_state.get("loaded_race")
            if race is None:
                st.info("Haz clic en Cargar para descargar la telemetría de la carrera seleccionada.")
                st.stop()
        else:
            st.stop()

with ctrl_stops:
    max_stops_label = st.selectbox(
        "Máx. paradas",
        options=["Hasta 2 paradas", "Solo 1 parada"],
        index=0,
        help="Limita el optimizador a estrategias de 1 parada o permite comparar 1 y 2 paradas.",
    )
    max_stops = 2 if max_stops_label == "Hasta 2 paradas" else 1

with ctrl_sc:
    st.markdown("<div style='height: 1.85rem;'></div>", unsafe_allow_html=True)
    sc_enabled = st.toggle(
        "Safety Car",
        value=False,
        key="sc_enabled",
        help="Simula un coche de seguridad: entrar a pits durante el Safety Car cuesta ~9 s menos.",
    )

estimated_pit_loss = estimate_pit_loss(race.laps)
circuit_slug = _slugify(f"{race.year}_{race.event}")

with ctrl_adv:
    st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
    with st.popover("Ajustes técnicos", use_container_width=True):
        st.caption("Calibra el modelo físico para probar distintos escenarios de carrera.")
        pit_loss_s = st.slider(
            "Pérdida en pits (s)",
            min_value=14.0,
            max_value=32.0,
            value=round(estimated_pit_loss, 1),
            step=0.2,
            key=f"pit_loss_{circuit_slug}",
            help="Tiempo total que pierde un auto al pasar por el pit lane respecto a seguir en pista.",
        )
        fuel_effect = st.slider(
            "Efecto combustible (s/vuelta)",
            min_value=0.015,
            max_value=0.060,
            value=DEFAULT_FUEL_EFFECT_S_PER_LAP,
            step=0.005,
            format="%.3f",
            help="Cuánto más rápido va el auto cada vuelta al quemar combustible (~0.035 s/vuelta).",
        )
        sc_laps: set[int] = set()
        if sc_enabled:
            sc_start, sc_end = st.slider(
                "Ventana de Safety Car (vueltas)",
                min_value=5,
                max_value=race.total_laps - 5,
                value=(int(race.total_laps * 0.4), int(race.total_laps * 0.4) + 3),
                key=f"sc_window_{circuit_slug}",
                help="Rango de vueltas en las que el Safety Car está en pista.",
            )
            sc_laps = set(range(sc_start, sc_end + 1))

# --- Fit models & run optimiser ---
clean = clean_laps(race.laps)
if clean.empty:
    st.warning("Esta carrera no tiene vueltas limpias en seco (posible lluvia). Prueba con otro Gran Premio.")
    st.stop()

profile = fit_degradation_models(clean, total_laps=race.total_laps, fuel_effect=fuel_effect)
top_strategies = optimise_strategies(
    profile=profile,
    total_laps=race.total_laps,
    pit_loss_s=pit_loss_s,
    max_stops=max_stops,
    safety_car_laps=sc_laps,
)
race_label = f"{race.year} {race.event}"

# --- Hero Broadcast Panel ---
st.markdown(
    render_hero_panel(
        year=race.year,
        event=race.event,
        total_laps=race.total_laps,
        pit_loss_s=pit_loss_s,
        best_strategy=top_strategies[0] if top_strategies else None,
        runner_up=top_strategies[1] if len(top_strategies) > 1 else None,
        sc_laps=sc_laps,
    ),
    unsafe_allow_html=True,
)

# --- Story-first Navigation (zero emojis) ---
tab_opt, tab_deg, tab_custom, tab_under, tab_pace = st.tabs(
    [
        "01 · Estrategia Óptima",
        "02 · Degradación de Neumáticos",
        "03 · Tu Estrategia",
        "04 · Undercut y Stints",
        "05 · Ritmo y Telemetría",
    ]
)

# === TAB 01: ESTRATEGIA ÓPTIMA ===
with tab_opt:
    st.markdown(
        render_section_header(
            "Comparativa de Estrategias Óptimas",
            "Evalúa todas las combinaciones válidas de neumáticos (regla FIA: mínimo 2 compuestos en seco) "
            "para encontrar el menor tiempo total de carrera.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        render_insight_card("Conclusión rápida", build_strategy_insight(top_strategies, sc_laps)),
        unsafe_allow_html=True,
    )

    if not top_strategies:
        st.warning("No se encontraron estrategias válidas con los parámetros actuales.")
    else:
        ranked_df = strategies_to_dataframe(top_strategies).rename(
            columns={
                "Rank": "Pos.",
                "Strategy": "Estrategia",
                "Stops": "Paradas",
                "Total Time": "Tiempo Total",
                "Delta (s)": "Diferencia",
            }
        )
        ranked_df["Diferencia"] = ranked_df["Diferencia"].replace({"FASTEST": "ÓPTIMA"})

        col_chart, col_table = st.columns([1.45, 1.0], gap="large")
        with col_chart:
            st.plotly_chart(
                strategy_gap_chart(top_strategies[:5], safety_car_laps=sc_laps),
                use_container_width=True,
                theme=None,
            )
        with col_table:
            st.markdown(
                render_section_header(
                    "Ranking de Opciones",
                    "Cada fila muestra la mejor vuelta de parada para esa combinación de compuestos.",
                ),
                unsafe_allow_html=True,
            )
            st.dataframe(ranked_df, use_container_width=True, hide_index=True, height=340)

        st.markdown(
            render_section_header(
                "Exportar Plan de Carrera",
                "Descarga el detalle vuelta a vuelta en CSV o el resumen técnico en JSON.",
            ),
            unsafe_allow_html=True,
        )
        selected_idx = st.selectbox(
            "Estrategia a exportar",
            options=list(range(len(top_strategies))),
            format_func=lambda idx: f"#{idx + 1} — {top_strategies[idx].label}",
            key=f"opt_export_select_{circuit_slug}",
        )
        _render_export_buttons(
            result=top_strategies[selected_idx],
            race_name=race_label,
            pit_loss_s=pit_loss_s,
            fuel_effect=fuel_effect,
            sc_laps=sc_laps,
            key_prefix="opt",
        )

# === TAB 02: DEGRADACIÓN DE NEUMÁTICOS ===
with tab_deg:
    st.markdown(
        render_section_header(
            "Comportamiento y Desgaste por Compuesto",
            "Mide cuánto tiempo pierde cada tipo de neumático a medida que acumula vueltas, "
            "eliminando el efecto del combustible y la diferencia de velocidad entre escuderías.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        render_insight_card("Lectura de neumáticos", build_degradation_insight(profile)),
        unsafe_allow_html=True,
    )
    st.markdown(render_compound_cards(profile), unsafe_allow_html=True)

    st.plotly_chart(
        degradation_chart(clean, profile, race.total_laps),
        use_container_width=True,
        theme=None,
    )
    with st.expander("Ver tabla técnica de parámetros ajustados (HuberRegressor)", expanded=False):
        deg_df = profile.to_dataframe().rename(
            columns={
                "Compound": "Compuesto",
                "Base Pace (s)": "Ritmo Base (s)",
                "Degradation (s/lap)": "Desgaste (s/vuelta)",
                "10-Lap Loss (s)": "Pérdida en 10v (s)",
                "Clean Laps": "Vueltas Limpias",
                "MAE (s)": "Error MAE (s)",
                "Max Stint Observed": "Stint Máx. Obs.",
                "Source": "Origen",
            }
        )
        st.dataframe(deg_df, use_container_width=True, hide_index=True)

# === TAB 03: TU ESTRATEGIA ===
with tab_custom:
    st.markdown(
        render_section_header(
            "Laboratorio de Estrategia Personalizada",
            "Diseña tu propio plan de 1 o 2 paradas, elige los compuestos Pirelli y la vuelta de entrada "
            "a pits para medir cuántos segundos ganas o pierdes frente al modelo óptimo.",
        ),
        unsafe_allow_html=True,
    )

    stops = st.radio(
        "Número de paradas",
        options=[1, 2],
        index=0,
        horizontal=True,
        format_func=lambda n: "1 parada (2 stints)" if n == 1 else "2 paradas (3 stints)",
        key="custom_stops",
    )

    if stops == 1:
        col_a, col_b, col_c = st.columns([1, 1, 1.4])
        c_s1 = col_a.selectbox(
            "Stint 1", SLICK_COMPOUNDS, index=1, format_func=_compound_display, key="c1_1"
        )
        c_s2 = col_b.selectbox(
            "Stint 2", SLICK_COMPOUNDS, index=2, format_func=_compound_display, key="c1_2"
        )
        pit1 = col_c.slider(
            "Vuelta de parada en pits",
            5,
            race.total_laps - 5,
            int(race.total_laps * 0.4),
            key=f"c1_pit_{circuit_slug}",
        )
        custom_stints = [StintPlan(c_s1, pit1), StintPlan(c_s2, race.total_laps - pit1)]
    else:
        col_a, col_b, col_c = st.columns(3)
        c_s1 = col_a.selectbox(
            "Stint 1", SLICK_COMPOUNDS, index=0, format_func=_compound_display, key="c2_1"
        )
        c_s2 = col_b.selectbox(
            "Stint 2", SLICK_COMPOUNDS, index=1, format_func=_compound_display, key="c2_2"
        )
        c_s3 = col_c.selectbox(
            "Stint 3", SLICK_COMPOUNDS, index=2, format_func=_compound_display, key="c2_3"
        )
        p1, p2 = st.slider(
            "Vueltas de parada (Parada 1 y Parada 2)",
            min_value=5,
            max_value=race.total_laps - 5,
            value=(int(race.total_laps * 0.28), int(race.total_laps * 0.65)),
            key=f"c2_pits_{circuit_slug}",
        )
        if p2 <= p1:
            p2 = min(race.total_laps - 1, p1 + 1)
        custom_stints = [
            StintPlan(c_s1, p1),
            StintPlan(c_s2, p2 - p1),
            StintPlan(c_s3, race.total_laps - p2),
        ]

    if not is_valid_dry_strategy(custom_stints, race.total_laps):
        st.error(
            "Reglamento FIA en seco: debes usar al menos dos compuestos diferentes "
            "(por ejemplo, Medio y Duro)."
        )
    else:
        custom_res = simulate_strategy(
            custom_stints, profile, race.total_laps, pit_loss_s, safety_car_laps=sc_laps
        )
        custom_caption = (
            f"Tu plan: {custom_res.label} · "
            f"Tiempo total {format_race_time(custom_res.total_time_s)}"
        )
        st.markdown(
            render_stint_bar(
                custom_res.stints,
                total_laps=race.total_laps,
                caption=custom_caption,
                pit_laps=custom_res.pit_laps,
            ),
            unsafe_allow_html=True,
        )

        if top_strategies:
            delta_best = custom_res.total_time_s - top_strategies[0].total_time_s
            if delta_best <= 0.05:
                verdict = (
                    f"Tu estrategia ({custom_res.label}) iguala o mejora la referencia del optimizador "
                    f"({delta_best:+.2f} s frente a {top_strategies[0].label})."
                )
            else:
                verdict = (
                    f"Tu estrategia ({custom_res.label}) terminaría +{delta_best:.2f} s detrás de la "
                    f"opción óptima ({top_strategies[0].label}). Ajusta las vueltas de parada o los "
                    "compuestos para recortar la brecha."
                )
            st.markdown(render_insight_card("Resultado vs Óptima", verdict), unsafe_allow_html=True)

        compare_list = [custom_res] + top_strategies[:3]
        st.plotly_chart(
            strategy_gap_chart(compare_list, safety_car_laps=sc_laps),
            use_container_width=True,
            theme=None,
        )
        _render_export_buttons(
            result=custom_res,
            race_name=race_label,
            pit_loss_s=pit_loss_s,
            fuel_effect=fuel_effect,
            sc_laps=sc_laps,
            key_prefix="custom",
        )

# === TAB 04: UNDERCUT Y STINTS ===
with tab_under:
    st.markdown(
        render_section_header(
            "Calculadora de Undercut",
            "El undercut consiste en parar antes que tu rival para rodar con llantas nuevas más rápidas "
            "y ganarle la posición cuando él entre a pits vueltas después.",
        ),
        unsafe_allow_html=True,
    )
    u1, u2, u3, u4 = st.columns(4)
    old_comp = u1.selectbox(
        "Compuesto actual (usado)",
        SLICK_COMPOUNDS,
        index=1,
        format_func=_compound_display,
        key="uc_old",
    )
    new_comp = u2.selectbox(
        "Compuesto nuevo",
        SLICK_COMPOUNDS,
        index=2,
        format_func=_compound_display,
        key="uc_new",
    )
    tyre_age = u3.slider(
        "Edad actual de la llanta (vueltas)",
        5,
        40,
        22,
        help="Cuántas vueltas lleva rodando el neumático que vas a reemplazar.",
    )
    pit_lap = u4.slider(
        "Vuelta de parada",
        8,
        race.total_laps - 6,
        min(25, race.total_laps - 6),
        key=f"uc_pit_{circuit_slug}",
    )

    uc_df = undercut_window_analysis(
        profile=profile,
        current_compound=old_comp,
        new_compound=new_comp,
        current_tyre_age=tyre_age,
        pit_lap=pit_lap,
        total_laps=race.total_laps,
        horizon_laps=5,
    )
    st.markdown(
        render_insight_card("Lectura táctica", build_undercut_insight(uc_df, old_comp, new_comp)),
        unsafe_allow_html=True,
    )

    uc_chart_col, uc_tbl_col = st.columns([1.35, 1.0], gap="large")
    with uc_chart_col:
        st.plotly_chart(undercut_chart(uc_df), use_container_width=True, theme=None)
    with uc_tbl_col:
        uc_display = uc_df.rename(
            columns={
                "Laps Early": "Antes",
                "Lap": "Vuelta",
                "Worn Lap (s)": "Usada (s)",
                "Fresh Lap (s)": "Nueva (s)",
                "Lap Gain (s)": "Gan./V (s)",
                "Cumulative Undercut Gain (s)": "Acum. (s)",
            }
        )
        st.dataframe(uc_display, use_container_width=True, hide_index=True, height=340)

    st.markdown(
        render_section_header(
            "Stints Reales de la Carrera",
            "Compara qué secuencia de neumáticos utilizó realmente cada piloto en pista.",
        ),
        unsafe_allow_html=True,
    )
    stints_df = stints_from_laps(race.laps)
    st.plotly_chart(
        stints_timeline_chart(stints_df, race.finishing_order, top_n=12),
        use_container_width=True,
        theme=None,
    )

# === TAB 05: RITMO Y TELEMETRÍA ===
with tab_pace:
    st.markdown(
        render_section_header(
            "Ritmo de Carrera y Consistencia por Piloto",
            "Analiza las vueltas limpias (sin tráfico severo ni pits) para comparar velocidad pura "
            "y regularidad de cada piloto a lo largo del Gran Premio.",
        ),
        unsafe_allow_html=True,
    )
    pace_df = driver_pace_summary(
        race.laps,
        total_laps=race.total_laps,
        fuel_effect=fuel_effect,
        finishing_order=race.finishing_order,
    )
    st.markdown(
        render_insight_card("Resumen de telemetría", build_pace_insight(pace_df)),
        unsafe_allow_html=True,
    )

    pace_display = pace_df.rename(
        columns={
            "Driver": "Piloto",
            "Team": "Escudería",
            "Stints": "Secuencia",
            "Stops": "Paradas",
            "Clean Laps": "Vueltas Limpias",
            "Fastest Lap (s)": "Vuelta Rápida (s)",
            "Median Lap (s)": "Mediana Real (s)",
            "Fuel-Corr Median (s)": "Mediana Corregida (s)",
            "Consistency σ (s)": "Consistencia σ (s)",
        }
    )
    st.dataframe(pace_display, use_container_width=True, hide_index=True)

    st.plotly_chart(
        driver_pace_distribution_chart(
            clean_laps=clean,
            total_laps=race.total_laps,
            fuel_effect=fuel_effect,
            finishing_order=race.finishing_order,
            team_colors=race.team_colors,
        ),
        use_container_width=True,
        theme=None,
    )

    st.markdown(
        render_section_header(
            "Comparador Vuelta a Vuelta",
            "Selecciona los pilotos que quieras superponer para observar caídas de ritmo "
            "y el efecto de llantas nuevas.",
        ),
        unsafe_allow_html=True,
    )
    available_drivers = [d for d in race.finishing_order if d in set(clean["Driver"])]
    selected_drivers = st.multiselect(
        "Pilotos a comparar",
        options=available_drivers,
        default=available_drivers[:4],
        key=f"pace_drivers_{circuit_slug}",
    )
    if selected_drivers:
        st.plotly_chart(
            lap_pace_trace_chart(clean, selected_drivers, race.team_colors),
            use_container_width=True,
            theme=None,
        )
