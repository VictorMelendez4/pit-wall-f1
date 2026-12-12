"""Fuel-corrected tyre degradation modelling per compound."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error

from pitwall import SLICK_COMPOUNDS

# Typical F1 fuel effect: ~0.03-0.035 s faster per lap as fuel burns off
DEFAULT_FUEL_EFFECT_S_PER_LAP = 0.035

# Sensible fallback degradation slopes (s/lap) and pace offsets (s vs MEDIUM)
# used only when a compound had too few clean laps in the race.
FALLBACK_COMPOUND_PARAMS: dict[str, tuple[float, float]] = {
    "SOFT": (-0.65, 0.095),
    "MEDIUM": (0.00, 0.055),
    "HARD": (0.55, 0.030),
}


@dataclass(frozen=True)
class CompoundModel:
    """Linear degradation model for one slick compound.

    Predicted fuel-corrected lap time at tyre age `age` (1-indexed):
        base_pace_s + deg_per_lap_s * (age - 1)
    """

    compound: str
    base_pace_s: float
    deg_per_lap_s: float
    sample_size: int
    mae_s: float
    max_observed_life: int
    is_fallback: bool = False

    def predict_lap_time(
        self,
        tyre_age: int,
        lap_number: int,
        total_laps: int,
        fuel_effect: float = DEFAULT_FUEL_EFFECT_S_PER_LAP,
    ) -> float:
        """Predict raw lap time (including fuel load effect) for a given lap and tyre age."""
        age = max(1, tyre_age)
        # Fuel correction is anchored at race midpoint so base_pace_s represents mid-race fuel
        fuel_delta = fuel_effect * ((total_laps / 2.0) - lap_number)
        return self.base_pace_s + self.deg_per_lap_s * (age - 1) + fuel_delta


@dataclass
class RaceDegradationProfile:
    """Collection of compound models fitted on a race."""

    models: dict[str, CompoundModel]
    fuel_effect_s_per_lap: float
    reference_pace_s: float

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for comp in SLICK_COMPOUNDS:
            if comp not in self.models:
                continue
            m = self.models[comp]
            rows.append(
                {
                    "Compound": m.compound,
                    "Base Pace (s)": round(m.base_pace_s, 3),
                    "Degradation (s/lap)": round(m.deg_per_lap_s, 4),
                    "10-Lap Loss (s)": round(m.deg_per_lap_s * 10, 2),
                    "Clean Laps": m.sample_size,
                    "MAE (s)": round(m.mae_s, 3),
                    "Max Stint Observed": m.max_observed_life,
                    "Source": "Fallback" if m.is_fallback else "Fitted",
                }
            )
        return pd.DataFrame(rows)


def fit_degradation_models(
    clean_laps: pd.DataFrame,
    total_laps: int,
    fuel_effect: float = DEFAULT_FUEL_EFFECT_S_PER_LAP,
    min_samples: int = 12,
) -> RaceDegradationProfile:
    """Fit robust linear degradation curves (HuberRegressor) per slick compound.

    Normalises out driver-to-driver pace differences so the slope reflects tyre
    wear rather than faster cars running one compound and slower cars another.
    """
    if clean_laps.empty:
        raise ValueError("clean_laps is empty; cannot fit degradation models.")

    df = clean_laps.copy()
    # Adjust lap times to mid-race fuel load
    df["FuelCorrected_s"] = df["LapTime_s"] - fuel_effect * ((total_laps / 2.0) - df["LapNumber"])

    # Compute field reference pace and per-driver pace offset so fast/slow cars align
    reference_pace = float(df["FuelCorrected_s"].median())
    driver_offset = df.groupby("Driver")["FuelCorrected_s"].transform("median") - reference_pace
    df["Normalised_s"] = df["FuelCorrected_s"] - driver_offset

    models: dict[str, CompoundModel] = {}
    for comp in SLICK_COMPOUNDS:
        sub = df[df["Compound"] == comp]
        if len(sub) < min_samples or sub["TyreLife"].nunique() < 3:
            continue

        X = (sub["TyreLife"].to_numpy(dtype=float) - 1.0).reshape(-1, 1)
        y = sub["Normalised_s"].to_numpy(dtype=float)

        reg = HuberRegressor(max_iter=300)
        reg.fit(X, y)
        slope = float(max(0.005, reg.coef_[0]))
        intercept = float(reg.intercept_)
        preds = intercept + slope * X.ravel()
        mae = float(mean_absolute_error(y, preds))

        models[comp] = CompoundModel(
            compound=comp,
            base_pace_s=intercept,
            deg_per_lap_s=slope,
            sample_size=len(sub),
            mae_s=mae,
            max_observed_life=int(sub["TyreLife"].max()),
            is_fallback=False,
        )

    # Fill any missing slick compound using relative offsets anchored to a fitted compound
    anchor = models.get("MEDIUM") or next(iter(models.values()), None)
    anchor_pace = anchor.base_pace_s if anchor else reference_pace
    anchor_offset = FALLBACK_COMPOUND_PARAMS[anchor.compound][0] if anchor else 0.0

    for comp in SLICK_COMPOUNDS:
        if comp not in models:
            rel_offset, default_slope = FALLBACK_COMPOUND_PARAMS[comp]
            models[comp] = CompoundModel(
                compound=comp,
                base_pace_s=anchor_pace + (rel_offset - anchor_offset),
                deg_per_lap_s=default_slope,
                sample_size=0,
                mae_s=0.0,
                max_observed_life=25,
                is_fallback=True,
            )

    return RaceDegradationProfile(
        models=models,
        fuel_effect_s_per_lap=fuel_effect,
        reference_pace_s=reference_pace,
    )
