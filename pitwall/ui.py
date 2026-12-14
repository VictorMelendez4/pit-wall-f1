"""Custom F1 Broadcast UI components, CSS, and dynamic non-expert insights."""

from __future__ import annotations

import html

import pandas as pd

from pitwall import COMPOUND_COLORS
from pitwall.degradation import RaceDegradationProfile
from pitwall.strategy import StintPlan, StrategyResult

COMPOUND_LABELS_ES: dict[str, str] = {
    "SOFT": "Blando",
    "MEDIUM": "Medio",
    "HARD": "Duro",
    "INTERMEDIATE": "Intermedio",
    "WET": "Lluvia",
}

COMPOUND_SHORT: dict[str, str] = {
    "SOFT": "S",
    "MEDIUM": "M",
    "HARD": "H",
    "INTERMEDIATE": "I",
    "WET": "W",
}


def broadcast_css() -> str:
    """Return global F1 Broadcast stylesheet (zero sidebar, crisp dark telemetry UI)."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg-base: #0B0D12;
        --bg-surface: #131720;
        --bg-elevated: #1A202C;
        --border-subtle: #242B38;
        --border-strong: #323C4E;
        --f1-red: #E10600;
        --text-primary: #F3F6FA;
        --text-secondary: #9AA4B2;
        --text-muted: #6C7687;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    /* Hide sidebar completely for full-width widescreen command layout */
    section[data-testid="stSidebar"],
    button[data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.2rem !important;
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2.5rem !important;
        padding-bottom: 3rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
    }

    /* Brand Top Bar */
    .pw-masthead {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding-bottom: 0.9rem;
        margin-bottom: 1.1rem;
        border-bottom: 1px solid var(--border-subtle);
    }
    .pw-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .pw-accent-bar {
        width: 5px;
        height: 36px;
        background: var(--f1-red);
        border-radius: 2px;
    }
    .pw-brand-title {
        font-family: 'Chakra Petch', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--text-primary);
        line-height: 1.1;
    }
    .pw-brand-sub {
        font-size: 0.8rem;
        color: var(--text-secondary);
        letter-spacing: 0.03em;
        margin-top: 2px;
    }
    .pw-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--text-secondary);
    }
    .pw-status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #2EA043;
        box-shadow: 0 0 8px rgba(46, 160, 67, 0.7);
    }
    .pw-status-dot.sc {
        background: #FFD12E;
        box-shadow: 0 0 8px rgba(255, 209, 46, 0.8);
    }

    /* Hero Broadcast Panel */
    .pw-hero {
        background: linear-gradient(135deg, #131720 0%, #171D2A 100%);
        border: 1px solid var(--border-subtle);
        border-top: 3px solid var(--f1-red);
        border-radius: 12px;
        padding: 1.25rem 1.5rem 1.35rem 1.5rem;
        margin: 0.65rem 0 1.25rem 0;
    }
    .pw-hero-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        margin-bottom: 1.05rem;
    }
    .pw-hero-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--f1-red);
        margin-bottom: 0.2rem;
    }
    .pw-hero-title {
        font-family: 'Chakra Petch', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.15;
    }
    .pw-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1.1rem;
    }
    @media (max-width: 900px) {
        .pw-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .pw-kpi {
        background: rgba(11, 13, 18, 0.65);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
    }
    .pw-kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 0.3rem;
    }
    .pw-kpi-value {
        font-family: 'Chakra Petch', sans-serif;
        font-size: 1.22rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: var(--text-primary);
        line-height: 1.2;
    }
    .pw-kpi-sub {
        font-size: 0.75rem;
        color: var(--text-secondary);
        margin-top: 0.2rem;
    }

    /* Pirelli Compound Ring Badge */
    .pw-tyre-ring {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 50%;
        border: 3px solid var(--ring-color, #FFFFFF);
        background: #0B0D12;
        color: #FFFFFF;
        font-family: 'Chakra Petch', sans-serif;
        font-size: 0.74rem;
        font-weight: 700;
        flex-shrink: 0;
    }
    .pw-tyre-ring.lg {
        width: 34px;
        height: 34px;
        border-width: 4px;
        font-size: 0.95rem;
    }

    /* Proportional Stint Bar */
    .pw-stint-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.45rem;
    }
    .pw-stint-caption {
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--text-secondary);
    }
    .pw-stint-track {
        display: flex;
        width: 100%;
        height: 40px;
        border-radius: 8px;
        overflow: hidden;
        background: #0B0D12;
        border: 1px solid var(--border-subtle);
        gap: 3px;
        padding: 3px;
    }
    .pw-stint-seg {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.45rem;
        border-radius: 5px;
        padding: 0 0.5rem;
        font-family: 'Chakra Petch', sans-serif;
        font-size: 0.82rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Insight Callout (AWS Race Insights style) */
    .pw-insight {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-left: 3px solid var(--f1-red);
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        margin: 0.4rem 0 1.05rem 0;
    }
    .pw-insight-kicker {
        font-family: 'Chakra Petch', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--f1-red);
        margin-bottom: 0.25rem;
    }
    .pw-insight-body {
        font-size: 0.92rem;
        color: var(--text-primary);
        line-height: 1.48;
    }

    /* Section Header & Micro-guide */
    .pw-section-head {
        margin: 0.25rem 0 0.55rem 0;
    }
    .pw-section-title {
        font-family: 'Chakra Petch', sans-serif;
        font-size: 1.18rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        color: var(--text-primary);
        margin-bottom: 0.15rem;
    }
    .pw-section-desc {
        font-size: 0.86rem;
        color: var(--text-secondary);
        line-height: 1.45;
    }

    /* Compound Summary Cards */
    .pw-comp-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.9rem;
        margin: 0.5rem 0 1.1rem 0;
    }
    @media (max-width: 820px) {
        .pw-comp-grid { grid-template-columns: 1fr; }
    }
    .pw-comp-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-top: 3px solid var(--ring-color, #FFFFFF);
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
    }
    .pw-comp-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.65rem;
    }
    .pw-comp-name {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-family: 'Chakra Petch', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .pw-comp-tag {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--text-secondary);
        background: #0B0D12;
        border: 1px solid var(--border-subtle);
        padding: 0.18rem 0.5rem;
        border-radius: 999px;
    }
    .pw-comp-stats {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.65rem;
    }
    .pw-comp-stat-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
    }
    .pw-comp-stat-val {
        font-family: 'Chakra Petch', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: var(--text-primary);
    }

    /* Polish Streamlit native tabs to editorial Broadcast style */
    button[data-baseweb="tab"] {
        font-family: 'Chakra Petch', sans-serif !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.04em !important;
        text-transform: uppercase !important;
        color: var(--text-secondary) !important;
        padding: 0.6rem 0.95rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--text-primary) !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: var(--f1-red) !important;
        height: 3px !important;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.35rem !important;
        border-bottom: 1px solid var(--border-subtle) !important;
        margin-bottom: 1rem !important;
    }

    /* Clean subtle borders on Streamlit dataframes and expanders */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        overflow: hidden;
    }
    </style>
    """


def format_race_time(total_seconds: float) -> str:
    """Format total race seconds as H:MM:SS.mmm or MM:SS.mmm."""
    hours = int(total_seconds // 3600)
    rem = total_seconds % 3600
    mins = int(rem // 60)
    secs = rem % 60
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:06.3f}"
    return f"{mins}:{secs:06.3f}"


def render_masthead(source_label: str, sc_active: bool) -> str:
    """Top Pit Wall brand masthead (zero emojis)."""
    dot_cls = "pw-status-dot sc" if sc_active else "pw-status-dot"
    status_text = "Safety Car Activo" if sc_active else source_label
    return f"""
    <div class="pw-masthead">
        <div class="pw-brand">
            <div class="pw-accent-bar"></div>
            <div>
                <div class="pw-brand-title">PIT WALL F1</div>
                <div class="pw-brand-sub">Simulador de Estrategia de Carrera y Degradación de Neumáticos</div>
            </div>
        </div>
        <div class="pw-status-pill">
            <span class="{dot_cls}"></span>
            <span>{html.escape(status_text)}</span>
        </div>
    </div>
    """


def render_stint_bar(
    stints: list[StintPlan] | tuple[StintPlan, ...],
    total_laps: int,
    caption: str = "Plan de paradas recomendado",
    pit_laps: tuple[int, ...] = (),
) -> str:
    """Proportional Pirelli-colored stint bar with lap ranges and pit markers."""
    segments: list[str] = []
    lap_cursor = 1
    for stint in stints:
        comp = stint.compound.upper()
        color = COMPOUND_COLORS.get(comp, "#888888")
        short = COMPOUND_SHORT.get(comp, comp[:1])
        end_lap = lap_cursor + stint.laps - 1
        pct = (stint.laps / max(1, total_laps)) * 100.0
        text_color = "#0B0D12" if comp in {"MEDIUM", "HARD"} else "#FFFFFF"
        label = (
            f"{short} · V{lap_cursor}–{end_lap} ({stint.laps}v)"
            if pct >= 18
            else f"{short} · {stint.laps}v"
        )
        segments.append(
            f'<div class="pw-stint-seg" style="width:{pct:.2f}%;background:{color};color:{text_color};">'
            f"<span>{html.escape(label)}</span></div>"
        )
        lap_cursor = end_lap + 1

    pits_text = (
        "Paradas en " + ", ".join(f"V{p}" for p in pit_laps)
        if pit_laps
        else "Sin paradas"
    )
    return f"""
    <div class="pw-stint-header">
        <span class="pw-stint-caption">{html.escape(caption)}</span>
        <span class="pw-stint-caption">{html.escape(pits_text)}</span>
    </div>
    <div class="pw-stint-track">{"".join(segments)}</div>
    """


def render_hero_panel(
    year: int,
    event: str,
    total_laps: int,
    pit_loss_s: float,
    best_strategy: StrategyResult | None,
    runner_up: StrategyResult | None,
    sc_laps: set[int],
) -> str:
    """F1 Broadcast Hero header with KPIs and proportional optimal stint bar."""
    if best_strategy is not None:
        best_label = best_strategy.label
        best_time = format_race_time(best_strategy.total_time_s)
        stops_text = f"{best_strategy.pit_stops} parada" + ("" if best_strategy.pit_stops == 1 else "s")
        if runner_up is not None:
            margin = runner_up.total_time_s - best_strategy.total_time_s
            margin_sub = f"-{margin:.2f} s frente a la 2.ª mejor"
        else:
            margin_sub = best_time
        stint_bar_html = render_stint_bar(
            best_strategy.stints,
            total_laps=total_laps,
            caption="Secuencia óptima recomendada (regla FIA: mínimo 2 compuestos)",
            pit_laps=best_strategy.pit_laps,
        )
    else:
        best_label = "Sin resultado"
        best_time = "—"
        stops_text = "—"
        margin_sub = "Ajusta los parámetros"
        stint_bar_html = ""

    sc_badge = (
        f"Ventana SC: V{min(sc_laps)}–V{max(sc_laps)}"
        if sc_laps
        else "Condición: Bandera verde"
    )

    return f"""
    <div class="pw-hero">
        <div class="pw-hero-top">
            <div>
                <div class="pw-hero-kicker">Temporada {year} · {html.escape(sc_badge)}</div>
                <div class="pw-hero-title">{html.escape(event)}</div>
            </div>
        </div>
        <div class="pw-kpi-grid">
            <div class="pw-kpi">
                <div class="pw-kpi-label">Distancia</div>
                <div class="pw-kpi-value">{total_laps} vueltas</div>
                <div class="pw-kpi-sub">Carrera en seco</div>
            </div>
            <div class="pw-kpi">
                <div class="pw-kpi-label">Pérdida en Pits</div>
                <div class="pw-kpi-value">{pit_loss_s:.1f} s</div>
                <div class="pw-kpi-sub">Tiempo perdido por parada</div>
            </div>
            <div class="pw-kpi">
                <div class="pw-kpi-label">Estrategia Óptima</div>
                <div class="pw-kpi-value">{html.escape(best_label)}</div>
                <div class="pw-kpi-sub">{html.escape(stops_text)} · {html.escape(margin_sub)}</div>
            </div>
            <div class="pw-kpi">
                <div class="pw-kpi-label">Tiempo Total Estimado</div>
                <div class="pw-kpi-value">{html.escape(best_time)}</div>
                <div class="pw-kpi-sub">Ritmo neto simulado</div>
            </div>
        </div>
        {stint_bar_html}
    </div>
    """


def render_section_header(title: str, description: str) -> str:
    """Clean section title with a concise 1-line explanation for non-experts."""
    return f"""
    <div class="pw-section-head">
        <div class="pw-section-title">{html.escape(title)}</div>
        <div class="pw-section-desc">{html.escape(description)}</div>
    </div>
    """


def render_insight_card(kicker: str, message: str) -> str:
    """Dynamic Broadcast takeaway callout."""
    return f"""
    <div class="pw-insight">
        <div class="pw-insight-kicker">{html.escape(kicker)}</div>
        <div class="pw-insight-body">{html.escape(message)}</div>
    </div>
    """


def _compact_html(snippet: str) -> str:
    """Strip line indentation so Streamlit Markdown never parses HTML as a code block."""
    return "".join(line.strip() for line in snippet.splitlines() if line.strip())


def render_compound_cards(profile: RaceDegradationProfile) -> str:
    """Three Pirelli-ring summary cards for SOFT, MEDIUM, and HARD."""
    cards: list[str] = []
    for comp in ("SOFT", "MEDIUM", "HARD"):
        if comp not in profile.models:
            continue
        m = profile.models[comp]
        color = COMPOUND_COLORS[comp]
        short = COMPOUND_SHORT[comp]
        es_name = COMPOUND_LABELS_ES[comp]
        source_tag = "Estimado" if m.is_fallback else f"{m.sample_size} vueltas"
        cards.append(
            _compact_html(
                f"""
                <div class="pw-comp-card" style="--ring-color:{color};">
                    <div class="pw-comp-head">
                        <div class="pw-comp-name">
                            <span class="pw-tyre-ring lg" style="--ring-color:{color};">{short}</span>
                            <span>{es_name}</span>
                        </div>
                        <span class="pw-comp-tag">{html.escape(source_tag)}</span>
                    </div>
                    <div class="pw-comp-stats">
                        <div>
                            <div class="pw-comp-stat-label">Desgaste / 10 vueltas</div>
                            <div class="pw-comp-stat-val">+{m.deg_per_lap_s * 10:.2f} s</div>
                        </div>
                        <div>
                            <div class="pw-comp-stat-label">Ritmo base (nuevo)</div>
                            <div class="pw-comp-stat-val">{m.base_pace_s:.2f} s</div>
                        </div>
                        <div>
                            <div class="pw-comp-stat-label">Pérdida por vuelta</div>
                            <div class="pw-comp-stat-val">+{m.deg_per_lap_s:.3f} s</div>
                        </div>
                        <div>
                            <div class="pw-comp-stat-label">Stint máx. observado</div>
                            <div class="pw-comp-stat-val">{m.max_observed_life} vueltas</div>
                        </div>
                    </div>
                </div>
                """
            )
        )
    return f'<div class="pw-comp-grid">{"".join(cards)}</div>'


def build_strategy_insight(
    top_strategies: list[StrategyResult],
    sc_laps: set[int],
) -> str:
    """Generate a plain-Spanish takeaway explaining the optimal strategy."""
    if not top_strategies:
        return (
            "No hay estrategias válidas con los límites actuales. "
            "Prueba permitir 2 paradas o reducir la pérdida en pits."
        )

    best = top_strategies[0]
    stops_txt = "1 parada" if best.pit_stops == 1 else "2 paradas"
    comps_es = " → ".join(COMPOUND_LABELS_ES.get(s.compound, s.compound) for s in best.stints)
    pits_txt = ", ".join(f"vuelta {p}" for p in best.pit_laps)

    parts = [f"La opción más rápida es ir a {stops_txt} ({comps_es}), entrando a pits en la {pits_txt}."]

    alt_stop = next((s for s in top_strategies[1:] if s.pit_stops != best.pit_stops), None)
    if alt_stop is not None:
        diff = alt_stop.total_time_s - best.total_time_s
        alt_txt = "1 parada" if alt_stop.pit_stops == 1 else "2 paradas"
        parts.append(f"Ahorra {diff:.2f} s frente a la mejor alternativa de {alt_txt} ({alt_stop.label}).")

    if sc_laps and any(p in sc_laps for p in best.pit_laps):
        parts.append("Aprovecha el Safety Car para hacer una parada más barata en tiempo.")

    return " ".join(parts)


def build_degradation_insight(profile: RaceDegradationProfile) -> str:
    """Plain-Spanish takeaway summarizing tyre wear differences."""
    soft = profile.models.get("SOFT")
    hard = profile.models.get("HARD")
    med = profile.models.get("MEDIUM")
    if soft and hard:
        pace_adv = hard.base_pace_s - soft.base_pace_s
        soft_10 = soft.deg_per_lap_s * 10
        hard_10 = hard.deg_per_lap_s * 10
        return (
            f"Con llanta nueva, el Blando es {pace_adv:.2f} s/vuelta más veloz que el Duro, "
            f"pero pierde +{soft_10:.2f} s cada 10 vueltas frente a solo +{hard_10:.2f} s del Duro. "
            "Mientras más empinada sea la línea en la gráfica, más rápido se degrada el neumático."
        )
    if med:
        return f"El compuesto Medio pierde aproximadamente +{med.deg_per_lap_s * 10:.2f} s cada 10 vueltas."
    return "Las curvas muestran cuánto se ralentiza cada compuesto conforme envejece la llanta."


def build_undercut_insight(uc_df: pd.DataFrame, old_comp: str, new_comp: str) -> str:
    """Plain-Spanish takeaway explaining whether the undercut works."""
    if uc_df.empty:
        return "Selecciona una vuelta de parada anterior al final de la carrera para evaluar el undercut."
    gain_1 = float(uc_df["Cumulative Undercut Gain (s)"].iloc[0])
    gain_last = float(uc_df["Cumulative Undercut Gain (s)"].iloc[-1])
    horizon = int(uc_df["Laps Early"].iloc[-1])
    old_es = COMPOUND_LABELS_ES.get(old_comp, old_comp)
    new_es = COMPOUND_LABELS_ES.get(new_comp, new_comp)
    if gain_1 > 0:
        return (
            f"El undercut funciona: cambiar de {old_es} usado a {new_es} nuevo gana +{gain_1:.2f} s "
            f"con solo 1 vuelta de anticipación y hasta +{gain_last:.2f} s si el rival tarda "
            f"{horizon} vueltas en responder."
        )
    return (
        f"Aquí el undercut no conviene de inmediato ({gain_1:+.2f} s en 1 vuelta): el {old_es} usado "
        f"aún mantiene ritmo competitivo frente al {new_es} nuevo, por lo que quedarse fuera "
        "(overcut) puede ser mejor."
    )


def build_pace_insight(pace_df: pd.DataFrame) -> str:
    """Plain-Spanish takeaway highlighting fastest and most consistent drivers."""
    if pace_df.empty:
        return "No hay suficientes vueltas limpias para comparar el ritmo entre pilotos."
    fastest_row = pace_df.loc[pace_df["Fuel-Corr Median (s)"].idxmin()]
    consistent_row = pace_df.loc[pace_df["Consistency σ (s)"].idxmin()]
    return (
        f"{fastest_row['Driver']} ({fastest_row['Team']}) marca el mejor ritmo medio corregido por "
        f"combustible ({fastest_row['Fuel-Corr Median (s)']:.3f} s/vuelta). "
        f"El piloto más consistente es {consistent_row['Driver']} con una variación de "
        f"±{consistent_row['Consistency σ (s)']:.3f} s."
    )
