"""Deterministic synthetic race datasets for instant offline demo and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pitwall.data import LAP_COLUMNS, RaceData

DEMO_CIRCUITS: dict[str, dict] = {
    "Mexico City Grand Prix": {
        "year": 2024,
        "total_laps": 71,
        "base_pace": 80.5,
        "pit_loss": 22.4,
        "compounds": {"SOFT": (-0.65, 0.092), "MEDIUM": (0.00, 0.052), "HARD": (0.50, 0.026)},
        "drivers": [
            ("VER", "Red Bull Racing", "#3671C6", -0.25, [("MEDIUM", 26), ("HARD", 45)]),
            ("NOR", "McLaren", "#FF8000", -0.18, [("MEDIUM", 28), ("HARD", 43)]),
            ("LEC", "Ferrari", "#E8002D", -0.10, [("MEDIUM", 24), ("HARD", 47)]),
            ("HAM", "Mercedes", "#27F4D2", 0.05, [("SOFT", 16), ("MEDIUM", 27), ("HARD", 28)]),
            ("PER", "Red Bull Racing", "#3671C6", 0.12, [("HARD", 40), ("MEDIUM", 31)]),
            ("PIA", "McLaren", "#FF8000", 0.08, [("SOFT", 18), ("HARD", 30), ("MEDIUM", 23)]),
        ],
    },
    "British Grand Prix (Silverstone)": {
        "year": 2024,
        "total_laps": 52,
        "base_pace": 91.2,
        "pit_loss": 20.5,
        "compounds": {"SOFT": (-0.85, 0.135), "MEDIUM": (0.00, 0.078), "HARD": (0.60, 0.038)},
        "drivers": [
            ("HAM", "Mercedes", "#27F4D2", -0.22, [("MEDIUM", 19), ("HARD", 33)]),
            ("VER", "Red Bull Racing", "#3671C6", -0.20, [("MEDIUM", 18), ("HARD", 20), ("SOFT", 14)]),
            ("NOR", "McLaren", "#FF8000", -0.16, [("SOFT", 14), ("MEDIUM", 19), ("HARD", 19)]),
            ("PIA", "McLaren", "#FF8000", -0.05, [("MEDIUM", 20), ("HARD", 32)]),
            ("LEC", "Ferrari", "#E8002D", 0.04, [("SOFT", 13), ("HARD", 22), ("MEDIUM", 17)]),
            ("RUS", "Mercedes", "#27F4D2", 0.09, [("HARD", 28), ("MEDIUM", 24)]),
        ],
    },
    "Monaco Grand Prix": {
        "year": 2024,
        "total_laps": 78,
        "base_pace": 75.8,
        "pit_loss": 19.2,
        "compounds": {"SOFT": (-0.50, 0.055), "MEDIUM": (0.00, 0.028), "HARD": (0.40, 0.015)},
        "drivers": [
            ("LEC", "Ferrari", "#E8002D", -0.28, [("MEDIUM", 32), ("HARD", 46)]),
            ("PIA", "McLaren", "#FF8000", -0.15, [("MEDIUM", 34), ("HARD", 44)]),
            ("SAI", "Ferrari", "#E8002D", -0.10, [("HARD", 48), ("MEDIUM", 30)]),
            ("NOR", "McLaren", "#FF8000", -0.05, [("SOFT", 22), ("HARD", 56)]),
            ("RUS", "Mercedes", "#27F4D2", 0.06, [("HARD", 50), ("MEDIUM", 28)]),
            ("VER", "Red Bull Racing", "#3671C6", 0.02, [("HARD", 45), ("SOFT", 18), ("MEDIUM", 15)]),
        ],
    },
    "Belgian Grand Prix (Spa)": {
        "year": 2024,
        "total_laps": 44,
        "base_pace": 107.4,
        "pit_loss": 23.6,
        "compounds": {"SOFT": (-0.95, 0.145), "MEDIUM": (0.00, 0.082), "HARD": (0.65, 0.042)},
        "drivers": [
            ("HAM", "Mercedes", "#27F4D2", -0.20, [("MEDIUM", 12), ("HARD", 16), ("HARD", 16)]),
            ("PIA", "McLaren", "#FF8000", -0.17, [("MEDIUM", 13), ("HARD", 17), ("HARD", 14)]),
            ("LEC", "Ferrari", "#E8002D", -0.11, [("MEDIUM", 13), ("HARD", 15), ("HARD", 16)]),
            ("VER", "Red Bull Racing", "#3671C6", -0.14, [("SOFT", 10), ("HARD", 18), ("MEDIUM", 16)]),
            ("NOR", "McLaren", "#FF8000", -0.06, [("MEDIUM", 15), ("HARD", 15), ("HARD", 14)]),
            ("RUS", "Mercedes", "#27F4D2", -0.04, [("MEDIUM", 11), ("HARD", 33)]),
        ],
    },
    "Italian Grand Prix (Monza)": {
        "year": 2024,
        "total_laps": 53,
        "base_pace": 83.2,
        "pit_loss": 24.5,
        "compounds": {"SOFT": (-0.55, 0.072), "MEDIUM": (0.00, 0.036), "HARD": (0.42, 0.019)},
        "drivers": [
            ("LEC", "Ferrari", "#E8002D", -0.22, [("MEDIUM", 16), ("HARD", 37)]),
            ("PIA", "McLaren", "#FF8000", -0.20, [("MEDIUM", 17), ("HARD", 21), ("HARD", 15)]),
            ("NOR", "McLaren", "#FF8000", -0.18, [("MEDIUM", 15), ("HARD", 18), ("HARD", 20)]),
            ("SAI", "Ferrari", "#E8002D", -0.10, [("MEDIUM", 19), ("HARD", 34)]),
            ("HAM", "Mercedes", "#27F4D2", -0.04, [("MEDIUM", 16), ("HARD", 22), ("SOFT", 15)]),
            ("VER", "Red Bull Racing", "#3671C6", 0.02, [("HARD", 22), ("HARD", 19), ("MEDIUM", 12)]),
        ],
    },
    "Japanese Grand Prix (Suzuka)": {
        "year": 2024,
        "total_laps": 53,
        "base_pace": 94.8,
        "pit_loss": 22.8,
        "compounds": {"SOFT": (-0.90, 0.165), "MEDIUM": (0.00, 0.098), "HARD": (0.58, 0.048)},
        "drivers": [
            ("VER", "Red Bull Racing", "#3671C6", -0.26, [("MEDIUM", 16), ("MEDIUM", 18), ("HARD", 19)]),
            ("PER", "Red Bull Racing", "#3671C6", -0.12, [("MEDIUM", 15), ("MEDIUM", 18), ("HARD", 20)]),
            ("SAI", "Ferrari", "#E8002D", -0.14, [("MEDIUM", 15), ("MEDIUM", 21), ("HARD", 17)]),
            ("LEC", "Ferrari", "#E8002D", -0.08, [("MEDIUM", 26), ("HARD", 27)]),
            ("NOR", "McLaren", "#FF8000", -0.10, [("MEDIUM", 12), ("HARD", 15), ("HARD", 26)]),
            ("ALO", "Aston Martin", "#229971", 0.04, [("SOFT", 13), ("MEDIUM", 20), ("HARD", 20)]),
        ],
    },
}


def build_demo_race(circuit: str = "Mexico City Grand Prix", seed: int = 42) -> RaceData:
    """Generate a realistic synthetic Grand Prix dataset for instant offline use."""
    cfg = DEMO_CIRCUITS.get(circuit, DEMO_CIRCUITS["Mexico City Grand Prix"])
    rng = np.random.default_rng(seed)
    total_laps: int = cfg["total_laps"]
    base_mid_pace: float = cfg["base_pace"]
    fuel_effect = 0.035
    pit_loss: float = cfg["pit_loss"]
    compound_cfg: dict[str, tuple[float, float]] = cfg["compounds"]

    rows: list[dict] = []
    totals: list[tuple[str, float]] = []

    for abbr, team, _color, driver_delta, stints in cfg["drivers"]:
        lap_num = 0
        total_time = 0.0
        for stint_idx, (comp, length) in enumerate(stints, start=1):
            offset, deg = compound_cfg[comp]
            for tyre_life in range(1, length + 1):
                lap_num += 1
                pit_in = stint_idx < len(stints) and tyre_life == length
                pit_out = stint_idx > 1 and tyre_life == 1
                fuel_delta = fuel_effect * ((total_laps / 2.0) - lap_num)
                noise = float(rng.normal(0.0, 0.14))

                lt = base_mid_pace + driver_delta + offset + deg * (tyre_life - 1) + fuel_delta + noise
                if lap_num == 1:
                    lt += 4.2
                if pit_in:
                    lt += pit_loss * 0.45
                if pit_out:
                    lt += pit_loss * 0.55

                total_time += lt
                rows.append(
                    {
                        "Driver": abbr,
                        "Team": team,
                        "LapNumber": float(lap_num),
                        "LapTime_s": lt,
                        "Compound": comp,
                        "TyreLife": float(tyre_life),
                        "Stint": float(stint_idx),
                        "PitIn": pit_in,
                        "PitOut": pit_out,
                        "TrackStatus": "1",
                    }
                )
        totals.append((abbr, total_time))

    totals.sort(key=lambda x: x[1])
    finishing_order = [d for d, _ in totals]
    team_colors = {abbr: color for abbr, _t, color, _d, _s in cfg["drivers"]}

    return RaceData(
        year=cfg["year"],
        event=f"{circuit} (Demo)",
        laps=pd.DataFrame(rows, columns=LAP_COLUMNS),
        total_laps=total_laps,
        finishing_order=finishing_order,
        team_colors=team_colors,
    )
