"""Loading and cleaning race lap data from FastF1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pitwall import SLICK_COMPOUNDS

CACHE_DIR = Path(__file__).resolve().parent.parent / ".fastf1-cache"

DEFAULT_PIT_LOSS_S = 22.0

LAP_COLUMNS = [
    "Driver",
    "Team",
    "LapNumber",
    "LapTime_s",
    "Compound",
    "TyreLife",
    "Stint",
    "PitIn",
    "PitOut",
    "TrackStatus",
]


@dataclass
class RaceData:
    """Normalised lap data for one race."""

    year: int
    event: str
    laps: pd.DataFrame
    total_laps: int
    finishing_order: list[str]
    team_colors: dict[str, str]


def enable_cache(path: Path = CACHE_DIR) -> None:
    import fastf1

    path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(path))


def get_completed_races(year: int) -> list[str]:
    """Names of the Grands Prix of `year` whose race has already happened."""
    import fastf1

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    race_dates = pd.to_datetime(schedule["Session5DateUtc"])
    return schedule.loc[race_dates < now, "EventName"].tolist()


def normalise_laps(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert a FastF1 `Laps` frame into plain columns with seconds as floats."""
    df = pd.DataFrame(
        {
            "Driver": raw["Driver"].astype(str),
            "Team": raw["Team"].astype(str),
            "LapNumber": raw["LapNumber"].astype(float),
            "LapTime_s": raw["LapTime"].dt.total_seconds(),
            "Compound": raw["Compound"].fillna("UNKNOWN").astype(str).str.upper(),
            "TyreLife": raw["TyreLife"].astype(float),
            "Stint": raw["Stint"].astype(float),
            "PitIn": raw["PitInTime"].notna(),
            "PitOut": raw["PitOutTime"].notna(),
            "TrackStatus": raw["TrackStatus"].fillna("").astype(str),
        }
    )
    return df[LAP_COLUMNS].reset_index(drop=True)


def load_race(year: int, event: str) -> RaceData:
    """Download (or read from cache) a race session and normalise its laps."""
    import fastf1
    from fastf1.exceptions import DataNotLoadedError

    enable_cache()
    session = fastf1.get_session(year, event, "R")
    session.load(laps=True, telemetry=False, weather=False, messages=False)

    try:
        raw_laps = session.laps
    except DataNotLoadedError as exc:
        raise RuntimeError(
            "FastF1 could not download lap timing data. Recent FastF1 versions require "
            "F1_USERNAME and F1_PASSWORD environment variables for live API access. "
            "Switch to 'Demo Races (Instant)' in the sidebar or set those variables."
        ) from exc

    laps = normalise_laps(raw_laps)
    results = session.results.sort_values("Position")
    finishing_order = results["Abbreviation"].dropna().astype(str).tolist()
    team_colors = {
        str(row.Abbreviation): f"#{row.TeamColor}" if row.TeamColor else "#888888"
        for row in results.itertuples()
    }
    return RaceData(
        year=year,
        event=session.event["EventName"],
        laps=laps,
        total_laps=int(laps["LapNumber"].max()),
        finishing_order=finishing_order,
        team_colors=team_colors,
    )


def clean_laps(laps: pd.DataFrame, max_ratio: float = 1.07) -> pd.DataFrame:
    """Keep only representative green-flag laps on slick tyres.

    Removes the opening lap, in/out laps, laps under SC/VSC/yellow flags and
    laps slower than `max_ratio` times the driver's median lap.
    """
    df = laps.dropna(subset=["LapTime_s", "TyreLife"])
    df = df[
        df["Compound"].isin(SLICK_COMPOUNDS)
        & (df["LapNumber"] > 1)
        & ~df["PitIn"]
        & ~df["PitOut"]
        & (df["TrackStatus"] == "1")
    ]
    if df.empty:
        return df.copy()
    driver_median = df.groupby("Driver")["LapTime_s"].transform("median")
    return df[df["LapTime_s"] <= driver_median * max_ratio].copy()


def stints_from_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per driver stint: compound, first and last lap, length."""
    df = laps.dropna(subset=["Stint"])
    if df.empty:
        return pd.DataFrame(columns=["Driver", "Stint", "Compound", "StartLap", "EndLap", "Laps"])
    stints = (
        df.groupby(["Driver", "Stint"])
        .agg(
            Compound=("Compound", "first"),
            StartLap=("LapNumber", "min"),
            EndLap=("LapNumber", "max"),
        )
        .reset_index()
    )
    stints["Laps"] = stints["EndLap"] - stints["StartLap"] + 1
    return stints


def estimate_pit_loss(laps: pd.DataFrame, default: float = DEFAULT_PIT_LOSS_S) -> float:
    """Median time lost per pit stop: (in-lap + out-lap) - 2 x driver's typical lap.

    Only stops made under green flag are used, so SC/VSC stops don't skew it.
    """
    green = clean_laps(laps)
    if green.empty:
        return default
    typical = green.groupby("Driver")["LapTime_s"].median()

    losses = []
    by_driver = laps.dropna(subset=["LapTime_s"]).set_index(["Driver", "LapNumber"])
    for row in laps[laps["PitIn"]].itertuples():
        out_key = (row.Driver, row.LapNumber + 1)
        if row.Driver not in typical or out_key not in by_driver.index:
            continue
        out_lap = by_driver.loc[out_key]
        if row.TrackStatus != "1" or out_lap["TrackStatus"] != "1" or pd.isna(row.LapTime_s):
            continue
        loss = row.LapTime_s + out_lap["LapTime_s"] - 2 * typical[row.Driver]
        if 10 <= loss <= 45:
            losses.append(loss)

    return float(np.median(losses)) if losses else default


def driver_pace_summary(
    laps: pd.DataFrame,
    total_laps: int,
    fuel_effect: float = 0.035,
    finishing_order: list[str] | None = None,
) -> pd.DataFrame:
    """Per-driver pace and consistency metrics computed from clean slick laps."""
    green = clean_laps(laps)
    if green.empty:
        return pd.DataFrame()

    df = green.copy()
    df["FuelCorrected_s"] = df["LapTime_s"] - fuel_effect * ((total_laps / 2.0) - df["LapNumber"])
    stints = stints_from_laps(laps)

    order = finishing_order if finishing_order else list(df["Driver"].unique())
    rows: list[dict] = []
    for driver in order:
        sub = df[df["Driver"] == driver]
        if sub.empty:
            continue
        d_stints = stints[stints["Driver"] == driver].sort_values("Stint")
        seq = " → ".join(str(c)[0] for c in d_stints["Compound"]) if not d_stints.empty else "—"
        stops = max(0, len(d_stints) - 1) if not d_stints.empty else 0
        std_val = float(sub["FuelCorrected_s"].std(ddof=1)) if len(sub) > 1 else 0.0
        rows.append(
            {
                "Driver": driver,
                "Team": str(sub["Team"].iloc[0]),
                "Stints": seq,
                "Stops": stops,
                "Clean Laps": len(sub),
                "Fastest Lap (s)": round(float(sub["LapTime_s"].min()), 3),
                "Median Lap (s)": round(float(sub["LapTime_s"].median()), 3),
                "Fuel-Corr Median (s)": round(float(sub["FuelCorrected_s"].median()), 3),
                "Consistency σ (s)": round(std_val, 3),
            }
        )

    return pd.DataFrame(rows)

