"""Plotly visualisations for Pit Wall F1."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pitwall import COMPOUND_COLORS, SLICK_COMPOUNDS
from pitwall.degradation import RaceDegradationProfile
from pitwall.strategy import StrategyResult

DARK_BG = "#0E1117"
PANEL_BG = "#161B22"
GRID_COLOR = "#262C36"
TEXT_COLOR = "#E6EDF3"
MUTED_TEXT = "#8B949E"


def _apply_pitwall_layout(
    fig: go.Figure,
    title: str,
    x_title: str,
    y_title: str,
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16, color=TEXT_COLOR)),
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(family="Inter, sans-serif", size=13, color=TEXT_COLOR),
        hoverlabel=dict(bgcolor="#1F2937", bordercolor="#30363D", font=dict(color=TEXT_COLOR)),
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
        margin=dict(l=60, r=25, t=60, b=95 if show_legend else 55),
        xaxis=dict(gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR), title_font=dict(color=TEXT_COLOR)),
        yaxis=dict(gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR), title_font=dict(color=TEXT_COLOR)),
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
        sub = df[df["Compound"] == comp]
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub["TyreLife"],
                    y=sub["Normalised_s"],
                    mode="markers",
                    name=f"{comp} laps",
                    marker=dict(color=color, size=5, opacity=0.35),
                    showlegend=False,
                )
            )

        if comp in profile.models:
            m = profile.models[comp]
            max_life = max(15, m.max_observed_life)
            xs = np.arange(1, max_life + 1)
            ys = m.base_pace_s + m.deg_per_lap_s * (xs - 1)
            suffix = " (fallback)" if m.is_fallback else f" (+{m.deg_per_lap_s:.3f} s/lap)"
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"{comp}{suffix}",
                    line=dict(color=color, width=3, dash="dash" if m.is_fallback else "solid"),
                )
            )

    return _apply_pitwall_layout(
        fig,
        title="Fuel-Corrected Tyre Degradation by Compound",
        x_title="Tyre Age (laps)",
        y_title="Normalised Lap Time (s)",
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
            fillcolor="rgba(255, 209, 46, 0.16)",
            line_width=1,
            line_color="#FFD12E",
            line_dash="dot",
            annotation_text=f"SC (L{sc_start}–L{sc_end})",
            annotation_position="top left",
            annotation_font=dict(color="#FFD12E", size=11),
        )

    palette = ["#00D2BE", "#FF8700", "#DC0000", "#FFD12E", "#B6BABD", "#3671C6"]
    for idx, strat in enumerate(strategies):
        gaps = [c - b for c, b in zip(strat.cumulative_s, fastest.cumulative_s)]
        fig.add_trace(
            go.Scatter(
                x=laps,
                y=gaps,
                mode="lines",
                name=strat.label,
                line=dict(color=palette[idx % len(palette)], width=3 if strat is fastest else 2),
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color="#6E7681")
    return _apply_pitwall_layout(
        fig,
        title="Cumulative Gap to Fastest Strategy (lower is faster)",
        x_title="Lap Number",
        y_title="Gap to Fastest (s)",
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
            show_legend = comp not in seen_compounds
            seen_compounds.add(comp)
            text_color = "#111111" if comp in {"MEDIUM", "HARD"} else "#FFFFFF"
            fig.add_trace(
                go.Bar(
                    y=[driver],
                    x=[row.Laps],
                    base=[row.StartLap - 1],
                    orientation="h",
                    name=comp,
                    legendgroup=comp,
                    showlegend=show_legend,
                    text=[f"{comp[0]} · {int(row.Laps)}L"] if row.Laps >= 7 else [""],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(color=text_color, size=11, family="Inter, sans-serif"),
                    marker=dict(
                        color=COMPOUND_COLORS.get(comp, "#888888"),
                        line=dict(color=DARK_BG, width=1.5),
                    ),
                    hovertemplate=(
                        f"<b>{driver}</b> — Stint {int(row.Stint)}<br>"
                        f"Compound: {comp}<br>"
                        f"Laps {int(row.StartLap)}–{int(row.EndLap)} ({int(row.Laps)} laps)<extra></extra>"
                    ),
                )
            )

    fig.update_layout(barmode="overlay")
    return _apply_pitwall_layout(
        fig,
        title=f"Actual Race Stints (Top {len(drivers)} Finishers)",
        x_title="Lap Number",
        y_title="Driver",
    )


def undercut_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart of cumulative undercut gain by laps pitted early."""
    fig = go.Figure()
    if df.empty:
        return fig

    values = df["Cumulative Undercut Gain (s)"]
    colors = ["#2EA043" if v >= 0 else "#F85149" for v in values]
    fig.add_trace(
        go.Bar(
            x=[f"+{int(k)} lap(s)" for k in df["Laps Early"]],
            y=values,
            marker_color=colors,
            text=[f"{v:+.2f}s" for v in values],
            textposition="outside",
            textfont=dict(color=TEXT_COLOR, size=12),
            cliponaxis=False,
        )
    )
    fig.add_hline(y=0, line_color="#6E7681", line_width=1)
    y_min = min(0.0, float(values.min()))
    y_max = max(0.0, float(values.max()))
    pad = max(0.4, (y_max - y_min) * 0.18)
    fig = _apply_pitwall_layout(
        fig,
        title="Cumulative Undercut Gain (positive = pitting earlier gains time)",
        x_title="Laps Pitted Earlier than Rival",
        y_title="Cumulative Gain (s)",
        show_legend=False,
    )
    fig.update_yaxes(range=[y_min - (pad if y_min < 0 else 0.1), y_max + pad])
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
        color = team_colors.get(driver, "#8B949E")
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
        title="Fuel-Corrected Race Pace Distribution by Driver (lower is faster)",
        x_title="Driver (Finishing Order)",
        y_title="Fuel-Corrected Lap Time (s)",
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
        color = team_colors.get(driver, "#8B949E")
        fig.add_trace(
            go.Scatter(
                x=sub["LapNumber"],
                y=sub["LapTime_s"],
                mode="lines+markers",
                name=driver,
                line=dict(color=color, width=2.2),
                marker=dict(size=4),
                hovertemplate=(
                    f"<b>{driver}</b> — Lap %{{x:.0f}}<br>"
                    "Lap Time: %{y:.3f}s<extra></extra>"
                ),
            )
        )

    return _apply_pitwall_layout(
        fig,
        title="Clean Lap Pace Trace (Selected Drivers)",
        x_title="Lap Number",
        y_title="Lap Time (s)",
    )

