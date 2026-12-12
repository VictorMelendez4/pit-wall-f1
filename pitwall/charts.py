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


def _apply_pitwall_layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(family="Inter, sans-serif", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=55, r=25, t=65, b=50),
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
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


def strategy_gap_chart(strategies: list[StrategyResult]) -> go.Figure:
    """Lap-by-lap cumulative gap (seconds) of each strategy relative to the fastest."""
    fig = go.Figure()
    if not strategies:
        return fig

    fastest = min(strategies, key=lambda s: s.total_time_s)
    laps = list(range(1, len(fastest.cumulative_s) + 1))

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
            fig.add_trace(
                go.Bar(
                    y=[driver],
                    x=[row.Laps],
                    base=[row.StartLap - 1],
                    orientation="h",
                    name=comp,
                    legendgroup=comp,
                    showlegend=show_legend,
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

    colors = ["#2EA043" if v >= 0 else "#F85149" for v in df["Cumulative Undercut Gain (s)"]]
    fig.add_trace(
        go.Bar(
            x=[f"+{int(k)} lap(s)" for k in df["Laps Early"]],
            y=df["Cumulative Undercut Gain (s)"],
            marker_color=colors,
            text=[f"{v:+.2f}s" for v in df["Cumulative Undercut Gain (s)"]],
            textposition="outside",
        )
    )
    fig.add_hline(y=0, line_color="#6E7681", line_width=1)
    return _apply_pitwall_layout(
        fig,
        title="Cumulative Undercut Gain (positive = pitting earlier gains time)",
        x_title="Laps Pitted Earlier than Rival",
        y_title="Cumulative Gain (s)",
    )
