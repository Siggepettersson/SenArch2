"""
SenArch Solar-Battery Sizing (Multi-year, PSH-based) using Open-Meteo
Author: Sigge Pettersson (updated)
Date: 2025-10-10

Description:
- Loads telemetry data from SenArch CSV (optionally filtered by gateway)
- Fetches multi-year daily shortwave radiation (irradiance) from Open-Meteo
- Converts irradiance to Peak Sun Hours (PSH) and simulates daily SOC
- Evaluates 99% reliability target via daily SOC simulation
- Calculates recommended battery (Ah) and solar panel (Wp) for a 5V gateway
- Recommends smallest SenArch hardware meeting reliability target

Notes:
- Battery domain is 12 V nominal (range 11.5–14 V per SenArch)
- Gateway load domain is 5 V; we include DC-DC efficiency
- PSH uses shortwave_radiation_sum (MJ/m^2) converted to kWh/m^2 (÷3.6)
"""

import argparse
import calendar
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# ------------------------------
# DEFAULTS / CONFIGURATION (overridable via CLI)
# ------------------------------
DEFAULT_BATTERY_VOLTAGE = 12.0     # AGM nominal (range ~11.5–14 V)
DEFAULT_LOAD_VOLTAGE = 5.0         # Gateway/load rail
DEFAULT_DC_DC_EFF = 0.90           # 12V → 5V buck efficiency
DEFAULT_SYSTEM_DERATE = 0.80       # Wiring, temp, controller losses (excludes tilt, see tilt factor)
DEFAULT_BATTERY_DOD = 0.60         # AGM usable fraction
DEFAULT_SAFETY_MARGIN = 1.20       # Headroom on consumption
DEFAULT_RELIABILITY = 0.99         # Target uptime
DEFAULT_YEARS = 5                  # Number of past full calendar years to fetch

# Additional modeling defaults
DEFAULT_TILT_FACTOR = 1.00         # Multiplier to account for panel tilt vs horizontal irradiance
DEFAULT_PANEL_DEGRADATION_PER_YEAR = 0.005  # 0.5%/year panel aging
DEFAULT_SELF_DISCHARGE_PER_MONTH = 0.03     # 3%/month AGM self-discharge
DEFAULT_INITIAL_SOC_FRAC = 0.50             # Start simulation at 50% SOC
DEFAULT_BURN_IN_DAYS = 180                  # Days excluded from uptime metrics (SOC stabilization)
DEFAULT_MAX_CHARGE_C_RATE = 0.20            # 0.2C max charge current acceptance

# SenArch catalog (fixed options)
# NOTE: Battery Ah ratings are at 12 V nominal (not 5 V)
SENARCH_SOLAR_OPTIONS = [
    {"Wp": 50,  "weight": 5,  "size": "640x456x30"},
    {"Wp": 100, "weight": 7,  "size": "970x565x25"},
    {"Wp": 150, "weight": 8,  "size": "890x870x25"},
]

SENARCH_BATTERY_OPTIONS = [
    {"Ah": 50,  "weight": 16, "size": "229x132x210"},   # 50 Ah @ 12 V ≈ 600 Wh (nominal)
    {"Ah": 100, "weight": 28, "size": "330x171x224"},  # 100 Ah @ 12 V ≈ 1200 Wh (nominal)
]

def geocode_city(name: str) -> Optional[Tuple[float, float]]:
    """Resolve city name to (lat, lon) using Open-Meteo Geocoding API."""
    try:
        r = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": name, "count": 1, "language": "en", "format": "json"},
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        results = data.get("results") or []
        if not results:
            return None
        top = results[0]
        lat = float(top["latitude"])  # type: ignore[index]
        lon = float(top["longitude"])  # type: ignore[index]
        return lat, lon
    except Exception as exc:
        print(f"⚠️ Geocoding failed for '{name}': {exc}")
        return None


def fetch_irradiance_psh(latitude: float, longitude: float, years: int) -> Optional[pd.DataFrame]:
    """Fetch multi-year daily irradiance and compute PSH (kWh/m^2) per day.

    Returns a DataFrame with columns: ['date', 'psh_kwh_m2'] spanning full past N years.
    """
    last_full_year = date.today().year - 1
    start_year = last_full_year - years + 1
    start_date = f"{start_year}-01-01"
    end_date = f"{last_full_year}-12-31"

    try:
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "start_date": start_date,
                "end_date": end_date,
                "daily": "shortwave_radiation_sum",
                "timezone": "UTC",
            },
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        daily = data.get("daily") or {}
        times = daily.get("time") or []
        sw_sum = daily.get("shortwave_radiation_sum") or []
        if not times or not sw_sum or len(times) != len(sw_sum):
            print("⚠️ Open-Meteo response missing expected 'daily' arrays; using fallback")
            return None

        # Convert MJ/m^2 to kWh/m^2 by dividing by 3.6
        psh = [float(x) / 3.6 if x is not None else 0.0 for x in sw_sum]
        df = pd.DataFrame({"date": pd.to_datetime(times), "psh_kwh_m2": psh})
        # Add year column for degradation modeling and reporting
        df["year"] = df["date"].dt.year
        return df
    except Exception as exc:
        print(f"⚠️ Error fetching irradiance data: {exc}")
        return None

def analyze_psh_statistics(psh_df: pd.DataFrame) -> Dict[str, float]:
    """Compute helpful PSH and streak statistics for reporting."""
    df = psh_df.copy()
    df["month"] = df["date"].dt.month
    monthly_means = df.groupby("month")["psh_kwh_m2"].mean()
    worst_two = monthly_means.nsmallest(2)
    worst_two_avg_psh = float(worst_two.mean()) if len(worst_two) >= 2 else float(monthly_means.mean())

    # Define low-irradiance threshold relative to worst two months
    low_threshold = worst_two_avg_psh * 0.5

    # Streak analysis
    is_low = (df["psh_kwh_m2"] < low_threshold).astype(int).values.tolist()
    max_streak = 0
    curr = 0
    streaks: List[int] = []
    for v in is_low:
        if v:
            curr += 1
        else:
            if curr > 0:
                streaks.append(curr)
            max_streak = max(max_streak, curr)
            curr = 0
    if curr > 0:
        streaks.append(curr)
        max_streak = max(max_streak, curr)

    p95_streak = int(np.percentile(streaks, 95)) if streaks else 3
    p95_streak = max(p95_streak, 3)

    return {
        "worst_two_avg_psh": worst_two_avg_psh,
        "low_threshold_psh": low_threshold,
        "p95_streak_days": float(p95_streak),
        "max_streak_days": float(max_streak),
    }

def load_gateway_consumption(csv_path: str, gateway_serial: Optional[str]) -> Tuple[float, float]:
    """Compute load-side and battery-side daily energy from telemetry.

    Returns (load_wh_per_day_at_5v, mean_current_A).
    """
    print("→ Loading telemetry data...")
    column_names = [
        "gateway_serial",
        "customer_id",
        "timestamp",
        "voltage_battery",
        "voltage_gateway",
        "voltage_solar",
        "current_battery",
        "current_gateway",
        "current_solar",
        "temperature",
        "light",
        "accelerometer",
        "humidity",
    ]

    # Read only the columns we need for performance
    usecols = ["gateway_serial", "timestamp", "current_gateway"]
    df = pd.read_csv(
        csv_path,
        header=None,
        names=column_names,
        na_values=["\\N"],
        low_memory=True,
        usecols=usecols,
    )

    # Filter gateway if provided
    if gateway_serial:
        before = len(df)
        df = df[df["gateway_serial"] == gateway_serial]
        if df.empty:
            raise ValueError(f"No rows found for gateway_serial='{gateway_serial}' (from {before} rows)")

    # Convert current mA → A
    df["current_gateway"] = pd.to_numeric(df["current_gateway"], errors="coerce")
    df = df.dropna(subset=["current_gateway"])
    df["current_gateway_A"] = df["current_gateway"] / 1000.0

    # Compute average current (assuming uniform sampling)
    avg_current_A = float(df["current_gateway_A"].mean())

    # Load-side energy (Wh @ 5V) per day
    # Assumes current is representative over 24h
    load_wh_per_day = avg_current_A * 24.0 * DEFAULT_LOAD_VOLTAGE

    return load_wh_per_day, avg_current_A

def compute_consumption(load_wh_5v_per_day: float, dc_dc_eff: float, safety: float) -> Tuple[float, float]:
    """Return (battery_side_wh_per_day_with_margin, battery_side_wh_per_day).

    Converts 5V load Wh to 12V battery-side Wh accounting for DC-DC efficiency
    and applies safety margin.
    """
    battery_side_wh = load_wh_5v_per_day / max(dc_dc_eff, 1e-6)
    battery_side_wh_with_margin = battery_side_wh * safety
    return battery_side_wh_with_margin, battery_side_wh

def simulate_uptime(
    psh_df: pd.DataFrame,
    panel_wp: float,
    daily_consumption_wh_batt_with_margin: float,
    battery_capacity_wh_usable: float,
    system_derate: float,
    tilt_factor: float,
    panel_degradation_per_year: float,
    self_discharge_per_month: float,
    initial_soc_frac: float,
    burn_in_days: int,
    battery_voltage: float,
    max_charge_c_rate: float,
    initial_soc_wh: Optional[float] = None,
) -> Dict[str, float]:
    """Simulate daily battery SOC and compute uptime fraction over dataset.

    Returns dict with uptime, fail_days, total_days, daily_balance_stats, etc.
    """
    soc = (
        battery_capacity_wh_usable * max(min(initial_soc_frac, 1.0), 0.0)
        if initial_soc_wh is None
        else min(initial_soc_wh, battery_capacity_wh_usable)
    )
    total_days = int(len(psh_df))
    fail_days = 0
    balances: List[float] = []
    days_elapsed = 0

    # Precompute max charge acceptance (Wh/day) based on C-rate
    # Max charging power ≈ C * Ah * V (W); per day Wh limit = power * equivalent sun hours (approx PSH)
    max_charge_current_A = max_charge_c_rate * (battery_capacity_wh_usable / battery_voltage)

    for _, row in psh_df.iterrows():
        psh_kwh_m2 = float(row["psh_kwh_m2"])  # kWh/m^2
        year_index = int(row.get("year", psh_df.iloc[0]["year"]))

        # Apply panel degradation relative to first year
        years_since_start = max(0, year_index - int(psh_df.iloc[0]["year"]))
        degradation_factor = (1.0 - panel_degradation_per_year) ** years_since_start

        # Daily generation (Wh): Wp * PSH * derate * tilt * degradation
        raw_generation_wh = panel_wp * psh_kwh_m2 * system_derate * tilt_factor * degradation_factor

        # Charging current limiting: approximate max storable energy in a day
        # Max charging power (W) ~= I_max * V_batt. Effective charge window ~ PSH hours.
        max_charge_power_w = max_charge_current_A * battery_voltage
        max_storable_wh_today = max_charge_power_w * psh_kwh_m2  # using PSH as effective full-sun hours
        generation_wh = min(raw_generation_wh, max_storable_wh_today)

        # Net daily balance at battery side
        daily_balance = generation_wh - daily_consumption_wh_batt_with_margin

        # Apply monthly self-discharge at start of each month boundary (approx every 30 days)
        if days_elapsed > 0 and days_elapsed % 30 == 0:
            soc *= (1.0 - self_discharge_per_month)

        balances.append(daily_balance)

        # If balance is negative and SOC cannot cover the deficit, mark an outage day
        if soc + daily_balance < 0:
            fail_days += 1
            soc = 0.0
        else:
            soc = min(battery_capacity_wh_usable, soc + daily_balance)

        days_elapsed += 1

    # Exclude burn-in days from reliability metric
    effective_days = max(0, total_days - burn_in_days)
    effective_fail_days = max(0, fail_days - min(fail_days, burn_in_days))
    uptime = 1.0 - (effective_fail_days / max(effective_days, 1))
    return {
        "uptime": uptime,
        "fail_days": float(effective_fail_days),
        "total_days": float(effective_days),
        "avg_daily_balance_wh": float(np.mean(balances) if balances else 0.0),
        "p5_daily_balance_wh": float(np.percentile(balances, 5) if balances else 0.0),
        "p95_daily_balance_wh": float(np.percentile(balances, 95) if balances else 0.0),
    }

def find_optimal_combination(
    psh_df: pd.DataFrame,
    solar_options: List[Dict[str, float]],
    battery_options: List[Dict[str, float]],
    battery_voltage: float,
    daily_consumption_wh_batt_with_margin: float,
    reliability_target: float,
    system_derate: float,
    tilt_factor: float,
    panel_degradation_per_year: float,
    self_discharge_per_month: float,
    initial_soc_frac: float,
    burn_in_days: int,
    max_charge_c_rate: float,
) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, float]], Dict[str, float]]:
    """Pick the lightest solar+battery combo meeting reliability target.

    Returns (panel, battery, sim_stats). If none meet the target, returns the
    best-effort (highest uptime) combination's stats with panel/battery None.
    """
    best_choice: Optional[Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]] = None
    best_weight = float("inf")

    best_attempt: Optional[Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]] = None
    best_uptime = -1.0

    # Sort to ensure deterministic tie-breaking: increasing total weight then Wp then Ah
    sorted_panels = sorted(solar_options, key=lambda p: (p["weight"], p["Wp"]))
    sorted_batts = sorted(battery_options, key=lambda b: (b["weight"], b["Ah"]))

    for panel in sorted_panels:
        for battery in sorted_batts:
            usable_capacity_wh = battery["Ah"] * battery_voltage * DEFAULT_BATTERY_DOD
            stats = simulate_uptime(
                psh_df,
                panel_wp=panel["Wp"],
                daily_consumption_wh_batt_with_margin=daily_consumption_wh_batt_with_margin,
                battery_capacity_wh_usable=usable_capacity_wh,
                system_derate=system_derate,
                tilt_factor=tilt_factor,
                panel_degradation_per_year=panel_degradation_per_year,
                self_discharge_per_month=self_discharge_per_month,
                initial_soc_frac=initial_soc_frac,
                burn_in_days=burn_in_days,
                battery_voltage=battery_voltage,
                max_charge_c_rate=max_charge_c_rate,
            )
            uptime = stats["uptime"]
            total_weight = panel["weight"] + battery["weight"]

            if uptime >= reliability_target:
                if total_weight < best_weight:
                    best_weight = total_weight
                    best_choice = (panel, battery, {**stats, "total_weight": total_weight})
            # Track best attempt in case none meet target
            if uptime > best_uptime:
                best_uptime = uptime
                best_attempt = (panel, battery, {**stats, "total_weight": total_weight})

    if best_choice:
        return best_choice[0], best_choice[1], best_choice[2]
    if best_attempt:
        # No valid combo meets target; return best attempt with None markers
        return None, None, best_attempt[2]
    return None, None, {"uptime": 0.0, "fail_days": 0.0, "total_days": 0.0}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SenArch solar-battery sizing (multi-year PSH-based)")
    parser.add_argument(
        "--csv-path",
        type=str,
        default=r"C:/Users/Sigge/Desktop/9_Semester - Diplomprojekt/Diplomprojekt - SenArch/Data_SenArch/cohostdata_cleaned.csv",
        help="Path to telemetry CSV (default: provided Windows path)",
    )
    parser.add_argument("--gateway-serial", type=str, default=None, help="Filter telemetry to a specific gateway")
    parser.add_argument("--avg-load-w", type=float, default=None, help="Override: constant average load at 5V (Watts)")

    location = parser.add_mutually_exclusive_group(required=False)
    location.add_argument("--city", type=str, default="copenhagen", help="City name to geocode (default copenhagen)")
    location.add_argument("--lat", type=float, help="Latitude")
    parser.add_argument("--lon", type=float, help="Longitude (required if --lat is used)")

    parser.add_argument("--years", type=int, default=DEFAULT_YEARS, help="Number of full past years to fetch (default 5)")
    parser.add_argument("--derate", type=float, default=DEFAULT_SYSTEM_DERATE, help="Overall system derate, excluding tilt (default 0.80)")
    parser.add_argument("--dc-dc-eff", type=float, default=DEFAULT_DC_DC_EFF, help="12V→5V buck efficiency (default 0.90)")
    parser.add_argument("--battery-voltage", type=float, default=DEFAULT_BATTERY_VOLTAGE, help="Battery nominal voltage (default 12V)")
    parser.add_argument("--dod", type=float, default=DEFAULT_BATTERY_DOD, help="Usable DoD fraction for AGM (default 0.60)")
    parser.add_argument("--safety", type=float, default=DEFAULT_SAFETY_MARGIN, help="Safety margin on consumption (default 1.20)")
    parser.add_argument("--reliability", type=float, default=DEFAULT_RELIABILITY, help="Target uptime fraction (default 0.99)")
    parser.add_argument("--tilt-factor", type=float, default=DEFAULT_TILT_FACTOR, help="Tilt/orientation multiplier vs horizontal irradiance (default 1.00)")
    parser.add_argument("--panel-degradation", type=float, default=DEFAULT_PANEL_DEGRADATION_PER_YEAR, help="Panel degradation per year (default 0.005 = 0.5%)")
    parser.add_argument("--self-discharge", type=float, default=DEFAULT_SELF_DISCHARGE_PER_MONTH, help="Battery self-discharge per month (default 0.03 = 3%)")
    parser.add_argument("--initial-soc", type=float, default=DEFAULT_INITIAL_SOC_FRAC, help="Initial SOC fraction (default 0.50)")
    parser.add_argument("--burn-in-days", type=int, default=DEFAULT_BURN_IN_DAYS, help="Days excluded at start for SOC stabilization (default 180)")
    parser.add_argument("--max-charge-c-rate", type=float, default=DEFAULT_MAX_CHARGE_C_RATE, help="Max charge acceptance C-rate (default 0.20)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve location
    if args.lat is not None and args.lon is not None:
        lat, lon = float(args.lat), float(args.lon)
        print(f"→ Using coordinates ({lat:.4f}, {lon:.4f})")
    elif args.city:
        geo = geocode_city(args.city)
        if not geo:
            raise SystemExit(f"Failed to geocode city '{args.city}'")
        lat, lon = geo
        print(f"→ Geocoded '{args.city}' to ({lat:.4f}, {lon:.4f})")
    else:
        # Fallback hardcoded Copenhagen
        lat, lon = 55.6761, 12.5683
        print(f"→ Defaulting to Copenhagen ({lat:.4f}, {lon:.4f})")

    # Load consumption
    if args.avg_load_w is not None:
        load_wh_per_day = float(args.avg_load_w) * 24.0
        avg_current_A = load_wh_per_day / (24.0 * DEFAULT_LOAD_VOLTAGE)
        print("→ Using user-provided average load (W) at 5V")
    else:
        if not args.csv_path:
            raise SystemExit("Either provide --avg-load-w or --csv-path to derive consumption from telemetry")
        load_wh_per_day, avg_current_A = load_gateway_consumption(args.csv_path, args.gateway_serial)

    # Battery-side consumption with safety
    daily_batt_wh_with_margin, daily_batt_wh = compute_consumption(load_wh_per_day, args.dc_dc_eff, args.safety)

    # Fetch irradiance PSH (multi-year)
    print(f"\n→ Fetching irradiance (PSH) for {args.years} past full years from Open-Meteo...")
    psh_df = fetch_irradiance_psh(lat, lon, args.years)
    used_fallback = False
    if psh_df is None:
        # Fallback: flat conservative PSH=2 kWh/m^2/day for one year
        used_fallback = True
        last_full_year = date.today().year - 1
        dates = pd.date_range(start=f"{last_full_year}-01-01", end=f"{last_full_year}-12-31", freq="D")
        psh_df = pd.DataFrame({"date": dates, "psh_kwh_m2": np.full(len(dates), 2.0)})

    # Stats for reporting
    stats_psh = analyze_psh_statistics(psh_df)

    # Evaluate combinations
    global DEFAULT_BATTERY_DOD
    DEFAULT_BATTERY_DOD = float(np.clip(args.dod, 0.5, 0.8))
    panel, battery, sim_stats = find_optimal_combination(
        psh_df,
        SENARCH_SOLAR_OPTIONS,
        SENARCH_BATTERY_OPTIONS,
        battery_voltage=float(args.battery_voltage),
        daily_consumption_wh_batt_with_margin=float(daily_batt_wh_with_margin),
        reliability_target=float(args.reliability),
        system_derate=float(args.derate),
        tilt_factor=float(args.tilt_factor),
        panel_degradation_per_year=float(args.panel_degradation),
        self_discharge_per_month=float(args.self_discharge),
        initial_soc_frac=float(args.initial_soc),
        burn_in_days=int(args.burn_in_days),
        max_charge_c_rate=float(args.max_charge_c_rate),
    )

    # ------------------------------
    # OUTPUT
    # ------------------------------
    print("\n" + "=" * 60)
    print("=== Solar-Battery Sizing Recommendation ===")
    print("=" * 60)
    print(f"🌍 Location: {args.city if args.city else f'{lat:.4f}, {lon:.4f}'}")
    print(f"📅 Weather window: last {args.years} full years")
    if used_fallback:
        print("⚠️ Fallback PSH used: 2.0 kWh/m²/day (Open-Meteo fetch failed)")
    print(f"⚡ Load (5V) avg current: {avg_current_A:.3f} A")
    print(f"⚡ Load (5V) energy: {load_wh_per_day:.2f} Wh/day")
    print(f"🔌 Battery-side energy (incl. DC/DC): {daily_batt_wh:.2f} Wh/day (with {args.safety:.2f}x: {daily_batt_wh_with_margin:.2f} Wh/day)")
    print(f"☀️ Worst-two-months avg PSH: {stats_psh['worst_two_avg_psh']:.2f} kWh/m²/day")
    print(f"🌥️ P95 low-irradiance streak: {int(stats_psh['p95_streak_days'])} days (max {int(stats_psh['max_streak_days'])})")
    print(f"📐 Tilt factor: {float(args.tilt_factor):.2f} | Panel degradation: {float(args.panel_degradation)*100:.2f}%/yr | Self-discharge: {float(args.self_discharge)*100:.1f}%/mo")

    if panel and battery:
        total_weight = panel["weight"] + battery["weight"]
        usable_cap_wh = battery["Ah"] * float(args.battery_voltage) * DEFAULT_BATTERY_DOD
        print("\n" + "=" * 60)
        print("=== Optimal SenArch Hardware (meets reliability target) ===")
        print("=" * 60)
        print(f"🔆 Solar panel: {panel['Wp']} Wp | Weight: {panel['weight']} kg | Size: {panel['size']} mm")
        print(f"🔋 Battery: {battery['Ah']} Ah @ {float(args.battery_voltage):.0f} V AGM | Weight: {battery['weight']} kg | Size: {battery['size']} mm")
        print(f"📦 Total system weight: {total_weight} kg")
        print(f"💾 Usable battery energy (@ DoD {DEFAULT_BATTERY_DOD:.0%}): {usable_cap_wh:.0f} Wh")
        print(f"✅ Simulated uptime: {sim_stats['uptime']*100:.2f}% ({int(sim_stats['total_days']-sim_stats['fail_days'])}/{int(sim_stats['total_days'])} days)")
        print(f"📈 Avg daily balance: {sim_stats['avg_daily_balance_wh']:.1f} Wh | P5: {sim_stats['p5_daily_balance_wh']:.1f} Wh")
    else:
        print("\n" + "=" * 60)
        print("=== No Catalog Combo Meets Target (best attempt) ===")
        print("=" * 60)
        print(f"Target uptime: {args.reliability*100:.2f}% | Best simulated: {sim_stats['uptime']*100:.2f}%")
        print("Consider larger panel/battery, lower safety, or different site/tilt.")

    print("\n✅ Calculation complete.")


if __name__ == "__main__":
    main()