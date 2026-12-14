"""Plotly visualisations for Pit Wall F1 (F1 Broadcast aesthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pitwall import COMPOUND_COLORS, SLICK_COMPOUNDS
from pitwall.degradation import RaceDegradationProfile
from pitwall.strategy import StrategyResult

DARK_BG = "#131720"
PANEL_BG = "#0F131B"
GRID_COLOR = "#202736"
TEXT_COLOR = "#F3F6FA"
MUTED_TEXT = "#9AA4B2"

COMPOUND_ES = {
    "SOFT": "Blando (S)",
    "MEDIUM": "Medio (M)",
    "HARD": "Duro (H)",
    "INTERMEDIATE": "Intermedio (I)",
    "WET": "Lluvia (W)",
}


def _apply_pitwall_layout(
    fig: go.Figure,
    title: str,
    x_title: str,
    y_title: str,
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            x=0.015,
            xanchor="left",
            font=dict(family="Chakra Petch, Inter, sans-serif", size=16, color=TEXT_COLOR),
        ),
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(family="Inter, sans-serif", size=12.5, color=TEXT_COLOR),
        hoverlabel=dict(bgcolor="#1A202C", bordercolor="#323C4E", font=dict(color=TEXT_COLOR)),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(color=TEXT_COLOR, size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=62, r=24, t=58, b=95 if show_legend else 55),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont=dict(color=MUTED_TEXT),
            title_font=dict(color=TEXT_COLOR),
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont=dict(color=MUTED_TEXT),
            title_font=dict(color=TEXT_COLOR),
        ),
    )
    return fig


def degradation_chart(
    clean_laps: pd.DataFrame,
    profile: RaceDegradationProfile,
    total_laps: int,
) -> go.Figure:
    """Scatter of normalised clean laps with fitted linear degradation curves."""
    fig = go.Figure()
    df = clean_laps.copy()
    df["FuelCorrected_s"] = df["LapTime_s"] - profile.fuel_effect_s_per_lap * (
        (total_laps / 2.0) - df["LapNumber"]
    )
    driver_offset = df.groupby("Driver")["FuelCorrected_s"].transform("median") - profile.reference_pace_s
    df["Normalised_s"] = df["FuelCorrected_s"] - driver_offset

    for comp in SLICK_COMPOUNDS:
        color = COMPOUND_COLORS[comp]
        label_es = COMPOUND_ES.get(comp, comp)
        sub = df[df["Compound"] == comp]
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub["TyreLife"],
                    y=sub["Normalised_s"],
                    mode="markers",
                    name=f"{label_es} vueltas",
                    marker=dict(color=color, size=5, opacity=0.32),
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{label_es}</b><br>"
                        "Edad llanta: %{x:.0f} vueltas<br>"
                        "Tiempo normalizado: %{y:.3f} s<extra></extra>"
                    ),
                )
            )

        if comp in profile.models:
            m = profile.models[comp]
            max_life = max(15, m.max_observed_life)
            xs = np.arange(1, max_life + 1)
            ys = m.base_pace_s + m.deg_per_lap_s * (xs - 1)
            suffix = " (estimado)" if m.is_fallback else f" (+{m.deg_per_lap_s:.3f} s/vuelta)"
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"{label_es}{suffix}",
                    line=dict(color=color, width=3, dash="dash" if m.is_fallback else "solid"),
                    hovertemplate=(
                        f"<b>{label_es}</b><br>"
                        "Edad llanta: %{x:.0f} vueltas<br>"
                        "Ritmo estimado: %{y:.3f} s<extra></extra>"
                    ),
                )
            )

    return _apply_pitwall_layout(
        fig,
        title="Curvas de Degradación por Compuesto (Corregido por Combustible)",
        x_title="Edad del Neumático (vueltas)",
        y_title="Tiempo de Vuelta Normalizado (s)",
    )


def strategy_gap_chart(
    strategies: list[StrategyResult],
    safety_car_laps: set[int] | None = None,
) -> go.Figure:
    """Lap-by-lap cumulative gap (seconds) of each strategy relative to the fastest."""
    fig = go.Figure()
    if not strategies:
        return fig

    fastest = min(strategies, key=lambda s: s.total_time_s)
    laps = list(range(1, len(fastest.cumulative_s) + 1))

    if safety_car_laps:
        sc_start, sc_end = min(safety_car_laps), max(safety_car_laps)
        fig.add_vrect(
            x0=sc_start - 0.5,
            x1=sc_end + 0.5,
            fillcolor="rgba(255, 209, 46, 0.14)",
            line_width=1,
            line_color="#FFD12E",
            line_dash="dot",
            annotation_text=f"SAFETY CAR (V{sc_start}–V{sc_end})",
            annotation_position="top left",
            annotation_font=dict(color="#FFD12E", size=11),
        )

    palette = ["#00D2BE", "#FF8700", "#E10600", "#FFD12E", "#A0AEC0", "#3671C6"]
    for idx, strat in enumerate(strategies):
        gaps = [c - b for c, b in zip(strat.cumulative_s, fastest.cumulative_s)]
        fig.add_trace(
            go.Scatter(
                x=laps,
                y=gaps,
                mode="lines",
                name=strat.label,
                line=dict(color=palette[idx % len(palette)], width=3.2 if strat is fastest else 2),
                hovertemplate=(
                    f"<b>{strat.label}</b><br>"
                    "Vuelta %{x}<br>"
                    "Diferencia vs óptima: %{y:+.2f} s<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color="#6C7687")
    return _apply_pitwall_layout(
        fig,
        title="Diferencia Acumulada vs Estrategia Óptima (más bajo = más rápido)",
        x_title="Vuelta",
        y_title="Brecha vs Óptima (s)",
    )


def stints_timeline_chart(stints: pd.DataFrame, finishing_order: list[str], top_n: int = 12) -> go.Figure:
    """Horizontal stacked bar chart of actual tyre stints for top finishers."""
    fig = go.Figure()
    if stints.empty:
        return fig

    drivers = [d for d in finishing_order if d in set(stints["Driver"])][:top_n]
    drivers_rev = list(reversed(drivers))

    seen_compounds: set[str] = set()
    for driver in drivers_rev:
        d_stints = stints[stints["Driver"] == driver].sort_values("Stint")
        for row in d_stints.itertuples():
            comp = str(row.Compound).upper()
            label_es = COMPOUND_ES.get(comp, comp)
            show_legend = comp not in seen_compounds
            seen_compounds.add(comp)
            text_color = "#0B0D12" if comp in {"MEDIUM", "HARD"} else "#FFFFFF"
            fig.add_trace(
                go.Bar(
                    y=[driver],
                    x=[row.Laps],
                    base=[row.StartLap - 1],
                    orientation="h",
                    name=label_es,
                    legendgroup=comp,
                    showlegend=show_legend,
                    text=[f"{comp[0]} · {int(row.Laps)}v"] if row.Laps >= 7 else [""],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(color=text_color, size=11, family="Chakra Petch, Inter, sans-serif"),
                    marker=dict(
                        color=COMPOUND_COLORS.get(comp, "#888888"),
                        line=dict(color=DARK_BG, width=1.8),
                    ),
                    hovertemplate=(
                        f"<b>{driver}</b> — Stint {int(row.Stint)}<br>"
                        f"Compuesto: {label_es}<br>"
                        f"Vueltas {int(row.StartLap)}–{int(row.EndLap)} "
                        f"({int(row.Laps)} vueltas)<extra></extra>"
                    ),
                )
            )

    fig.update_layout(barmode="overlay")
    return _apply_pitwall_layout(
        fig,
        title=f"Stints Reales de Carrera (Top {len(drivers)} Pilotos)",
        x_title="Vuelta",
        y_title="Piloto",
    )


def undercut_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart of cumulative undercut gain by laps pitted early."""
    fig = go.Figure()
    if df.empty:
        return fig

    values = df["Cumulative Undercut Gain (s)"]
    colors = ["#2EA043" if v >= 0 else "#E10600" for v in values]
    fig.add_trace(
        go.Bar(
            x=[f"{int(k)} vuelta" if int(k) == 1 else f"{int(k)} vueltas" for k in df["Laps Early"]],
            y=values,
            marker_color=colors,
            text=[f"{v:+.2f} s" for v in values],
            textposition="outside",
            textfont=dict(color=TEXT_COLOR, size=12, family="Chakra Petch, Inter, sans-serif"),
            cliponaxis=False,
            hovertemplate="Parando %{x} antes<br>Ganancia acumulada: %{y:+.3f} s<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#6C7687", line_width=1)
    y_min = min(0.0, float(values.min()))
    y_max = max(0.0, float(values.max()))
    pad = max(0.45, (y_max - y_min) * 0.2)
    fig = _apply_pitwall_layout(
        fig,
        title="Ganancia Acumulada por Undercut",
        x_title="Vueltas de Anticipación frente al Rival",
        y_title="Ganancia Acumulada (s)",
        show_legend=False,
    )
    fig.update_yaxes(range=[y_min - (pad if y_min < 0 else 0.12), y_max + pad])
    return fig


def driver_pace_distribution_chart(
    clean_laps: pd.DataFrame,
    total_laps: int,
    fuel_effect: float,
    finishing_order: list[str],
    team_colors: dict[str, str],
    top_n: int = 10,
) -> go.Figure:
    """Box plot of fuel-corrected clean lap times per driver."""
    fig = go.Figure()
    if clean_laps.empty:
        return fig

    df = clean_laps.copy()
    df["FuelCorrected_s"] = df["LapTime_s"] - fuel_effect * ((total_laps / 2.0) - df["LapNumber"])
    drivers = [d for d in finishing_order if d in set(df["Driver"])][:top_n]

    for driver in drivers:
        sub = df[df["Driver"] == driver]
        color = team_colors.get(driver, "#9AA4B2")
        fig.add_trace(
            go.Box(
                y=sub["FuelCorrected_s"],
                name=driver,
                marker_color=color,
                boxmean=True,
                showlegend=False,
            )
        )

    return _apply_pitwall_layout(
        fig,
        title="Distribución de Ritmo por Piloto (Corregido por Combustible · más bajo = más rápido)",
        x_title="Piloto (Orden de Llegada)",
        y_title="Tiempo de Vuelta Corregido (s)",
        show_legend=False,
    )


def lap_pace_trace_chart(
    clean_laps: pd.DataFrame,
    drivers: list[str],
    team_colors: dict[str, str],
) -> go.Figure:
    """Lap-by-lap clean race pace trace for selected drivers."""
    fig = go.Figure()
    if clean_laps.empty or not drivers:
        return fig

    for driver in drivers:
        sub = clean_laps[clean_laps["Driver"] == driver].sort_values("LapNumber")
        if sub.empty:
            continue
        color = team_colors.get(driver, "#9AA4B2")
        fig.add_trace(
            go.Scatter(
                x=sub["LapNumber"],
                y=sub["LapTime_s"],
                mode="lines+markers",
                name=driver,
                line=dict(color=color, width=2.4),
                marker=dict(size=4.5),
                hovertemplate=(
                    f"<b>{driver}</b> — Vuelta %{{x:.0f}}<br>"
                    "Tiempo: %{y:.3f} s<extra></extra>"
                ),
            )
        )

    return _apply_pitwall_layout(
        fig,
        title="Evolución del Ritmo Vuelta a Vuelta (Vueltas Limpias)",
        x_title="Vuelta",
        y_title="Tiempo de Vuelta (s)",
    )
