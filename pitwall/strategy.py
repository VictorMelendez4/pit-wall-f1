"""Race strategy simulation, optimisation, and undercut analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product

import pandas as pd

from pitwall import SLICK_COMPOUNDS
from pitwall.degradation import RaceDegradationProfile

# Practical maximum stint length caps to avoid unrealistic 55-lap soft stints
DEFAULT_MAX_STINT: dict[str, int] = {
    "SOFT": 26,
    "MEDIUM": 38,
    "HARD": 50,
}


@dataclass(frozen=True)
class StintPlan:
    """One stint in a race strategy."""

    compound: str
    laps: int


@dataclass
class StrategyResult:
    """Simulated outcome of a full-race strategy."""

    stints: tuple[StintPlan, ...]
    total_time_s: float
    pit_stops: int
    pit_laps: tuple[int, ...]
    lap_times_s: list[float]
    cumulative_s: list[float]

    @property
    def label(self) -> str:
        comps = " → ".join(s.compound[0] for s in self.stints)
        if not self.pit_laps:
            return f"{comps} (0 stops)"
        pits = ", ".join(f"L{lap}" for lap in self.pit_laps)
        return f"{comps} (pit {pits})"

    @property
    def compounds_used(self) -> set[str]:
        return {s.compound for s in self.stints}


def is_valid_dry_strategy(stints: list[StintPlan] | tuple[StintPlan, ...], total_laps: int) -> bool:
    """Check F1 dry-race rules: exact lap count, positive stints, >= 2 slick compounds."""
    if not stints:
        return False
    if any(s.laps <= 0 or s.compound not in SLICK_COMPOUNDS for s in stints):
        return False
    if sum(s.laps for s in stints) != total_laps:
        return False
    return len({s.compound for s in stints}) >= 2


def simulate_strategy(
    stints: list[StintPlan] | tuple[StintPlan, ...],
    profile: RaceDegradationProfile,
    total_laps: int,
    pit_loss_s: float,
    safety_car_laps: set[int] | None = None,
    sc_pit_discount_s: float = 9.0,
) -> StrategyResult:
    """Simulate a strategy lap-by-lap and return total time and trace."""
    if sum(s.laps for s in stints) != total_laps:
        raise ValueError(
            f"Stint laps ({sum(s.laps for s in stints)}) must equal total_laps ({total_laps})."
        )

    sc_laps = safety_car_laps or set()
    lap_times: list[float] = []
    cumulative: list[float] = []
    pit_laps: list[int] = []

    current_lap = 0
    elapsed = 0.0

    for stint_idx, stint in enumerate(stints):
        model = profile.models[stint.compound]
        for tyre_age in range(1, stint.laps + 1):
            current_lap += 1
            lt = model.predict_lap_time(
                tyre_age=tyre_age,
                lap_number=current_lap,
                total_laps=total_laps,
                fuel_effect=profile.fuel_effect_s_per_lap,
            )
            # Apply pit loss on the lap the driver pits (last lap of any non-final stint)
            if stint_idx < len(stints) - 1 and tyre_age == stint.laps:
                if current_lap in sc_laps:
                    effective_loss = max(4.0, pit_loss_s - sc_pit_discount_s)
                else:
                    effective_loss = pit_loss_s
                lt += effective_loss
                pit_laps.append(current_lap)

            elapsed += lt
            lap_times.append(lt)
            cumulative.append(elapsed)

    return StrategyResult(
        stints=tuple(stints),
        total_time_s=elapsed,
        pit_stops=len(stints) - 1,
        pit_laps=tuple(pit_laps),
        lap_times_s=lap_times,
        cumulative_s=cumulative,
    )


def optimise_strategies(
    profile: RaceDegradationProfile,
    total_laps: int,
    pit_loss_s: float,
    max_stops: int = 2,
    min_stint_laps: int = 6,
    step: int = 2,
    top_n: int = 8,
    safety_car_laps: set[int] | None = None,
) -> list[StrategyResult]:
    """Grid-search valid 1-stop and 2-stop strategies and return the fastest `top_n`."""
    max_stint = {
        c: max(DEFAULT_MAX_STINT[c], profile.models[c].max_observed_life + 4)
        for c in SLICK_COMPOUNDS
    }
    candidates: list[StrategyResult] = []

    # 1-stop strategies
    if max_stops >= 1:
        for c1, c2 in product(SLICK_COMPOUNDS, repeat=2):
            if c1 == c2:
                continue
            for lap1 in range(min_stint_laps, total_laps - min_stint_laps + 1, step):
                lap2 = total_laps - lap1
                if lap1 > max_stint[c1] or lap2 > max_stint[c2]:
                    continue
                stints = (StintPlan(c1, lap1), StintPlan(c2, lap2))
                candidates.append(
                    simulate_strategy(stints, profile, total_laps, pit_loss_s, safety_car_laps)
                )

    # 2-stop strategies
    if max_stops >= 2:
        step2 = max(step, 3)
        for c1, c2, c3 in product(SLICK_COMPOUNDS, repeat=3):
            if len({c1, c2, c3}) < 2:
                continue
            for l1 in range(min_stint_laps, total_laps - 2 * min_stint_laps + 1, step2):
                if l1 > max_stint[c1]:
                    continue
                for l2 in range(min_stint_laps, total_laps - l1 - min_stint_laps + 1, step2):
                    l3 = total_laps - l1 - l2
                    if l2 > max_stint[c2] or l3 > max_stint[c3]:
                        continue
                    stints = (StintPlan(c1, l1), StintPlan(c2, l2), StintPlan(c3, l3))
                    candidates.append(
                        simulate_strategy(stints, profile, total_laps, pit_loss_s, safety_car_laps)
                    )

    candidates.sort(key=lambda r: r.total_time_s)

    # Keep best pit timing per unique compound sequence so results are diverse
    best_by_seq: dict[tuple[str, ...], StrategyResult] = {}
    for res in candidates:
        seq = tuple(s.compound for s in res.stints)
        if seq not in best_by_seq:
            best_by_seq[seq] = res
            if len(best_by_seq) >= top_n:
                break

    return list(best_by_seq.values())


def strategies_to_dataframe(results: list[StrategyResult]) -> pd.DataFrame:
    """Format ranked strategies as a clean comparison table."""
    if not results:
        return pd.DataFrame()
    best = min(r.total_time_s for r in results)
    rows = []
    for idx, r in enumerate(results, start=1):
        delta = r.total_time_s - best
        mins, secs = divmod(r.total_time_s, 60)
        rows.append(
            {
                "Rank": idx,
                "Strategy": r.label,
                "Stops": r.pit_stops,
                "Total Time": f"{int(mins)}:{secs:06.3f}",
                "Delta (s)": f"+{delta:.2f}s" if delta > 0 else "FASTEST",
            }
        )
    return pd.DataFrame(rows)


def undercut_window_analysis(
    profile: RaceDegradationProfile,
    current_compound: str,
    new_compound: str,
    current_tyre_age: int,
    pit_lap: int,
    total_laps: int,
    horizon_laps: int = 5,
) -> pd.DataFrame:
    """Estimate cumulative undercut gain (positive = pitting early gains time).

    Compares Driver A pitting on `pit_lap` onto fresh `new_compound` vs Driver B
    staying out on worn `current_compound` for 1..`horizon_laps` extra laps.
    """
    old_m = profile.models[current_compound]
    new_m = profile.models[new_compound]

    rows = []
    cum_gain = 0.0
    for k in range(1, horizon_laps + 1):
        lap = pit_lap + k
        if lap > total_laps:
            break
        worn_time = old_m.predict_lap_time(
            current_tyre_age + k, lap, total_laps, profile.fuel_effect_s_per_lap
        )
        fresh_time = new_m.predict_lap_time(k, lap, total_laps, profile.fuel_effect_s_per_lap)
        lap_gain = worn_time - fresh_time
        cum_gain += lap_gain
        rows.append(
            {
                "Laps Early": k,
                "Lap": lap,
                "Worn Lap (s)": round(worn_time, 3),
                "Fresh Lap (s)": round(fresh_time, 3),
                "Lap Gain (s)": round(lap_gain, 3),
                "Cumulative Undercut Gain (s)": round(cum_gain, 3),
            }
        )
    return pd.DataFrame(rows)


def strategy_to_lap_dataframe(result: StrategyResult) -> pd.DataFrame:
    """Build a lap-by-lap export table for a simulated strategy."""
    pit_set = set(result.pit_laps)
    rows: list[dict] = []
    lap_idx = 0
    for stint_num, stint in enumerate(result.stints, start=1):
        for tyre_age in range(1, stint.laps + 1):
            lap_num = lap_idx + 1
            rows.append(
                {
                    "Lap": lap_num,
                    "Stint": stint_num,
                    "Compound": stint.compound,
                    "TyreLife": tyre_age,
                    "LapTime_s": round(result.lap_times_s[lap_idx], 3),
                    "Cumulative_s": round(result.cumulative_s[lap_idx], 3),
                    "PitStop": lap_num in pit_set,
                }
            )
            lap_idx += 1
    return pd.DataFrame(rows)


def strategy_to_json(
    result: StrategyResult,
    race_name: str,
    pit_loss_s: float,
    fuel_effect: float,
    safety_car_laps: set[int] | None = None,
) -> str:
    """Serialize a strategy and its simulation context to formatted JSON."""
    mins, secs = divmod(result.total_time_s, 60)
    payload = {
        "race": race_name,
        "strategy": result.label,
        "pit_stops": result.pit_stops,
        "pit_laps": list(result.pit_laps),
        "total_time_s": round(result.total_time_s, 3),
        "total_time_formatted": f"{int(mins)}:{secs:06.3f}",
        "stints": [
            {"stint": i, "compound": s.compound, "laps": s.laps}
            for i, s in enumerate(result.stints, start=1)
        ],
        "simulation_parameters": {
            "pit_loss_s": round(pit_loss_s, 2),
            "fuel_effect_s_per_lap": round(fuel_effect, 4),
            "safety_car_laps": sorted(safety_car_laps) if safety_car_laps else [],
        },
    }
    return json.dumps(payload, indent=2)

