"""
Physics-grounded synthetic dataset generator for a 2.0L Euro 6 turbocharged diesel engine.
Generates raw OBD-II/dynamometer operating parameters and corresponding CO2, NOx, and CO
exhaust emissions, including realistic sensor noise, ~1.5% missing packet dropouts,
and 2.0% sensor glitch outliers to demonstrate end-to-end data cleaning.
"""

import os
import numpy as np
import pandas as pd


def generate_engine_dataset(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Operating regime distribution: 18% idle, 47% urban/cruise, 23% highway/high-load, 12% cold-start
    regimes = rng.choice(
        ["idle", "cruise", "high_load", "cold_start"],
        size=n_samples,
        p=[0.18, 0.47, 0.23, 0.12],
    )

    rpm = np.zeros(n_samples)
    load = np.zeros(n_samples)
    coolant = np.zeros(n_samples)

    for i, r in enumerate(regimes):
        if r == "idle":
            rpm[i] = rng.normal(900, 120)
            load[i] = rng.normal(18, 6)
            coolant[i] = rng.normal(86, 5)
        elif r == "cruise":
            rpm[i] = rng.normal(2050, 420)
            load[i] = rng.normal(48, 15)
            coolant[i] = rng.normal(90, 3.5)
        elif r == "high_load":
            rpm[i] = rng.normal(3250, 520)
            load[i] = rng.normal(83, 10)
            coolant[i] = rng.normal(94, 3.5)
        else:  # cold_start
            rpm[i] = rng.normal(1700, 550)
            load[i] = rng.normal(45, 22)
            coolant[i] = rng.uniform(20, 62)

    rpm = np.clip(rpm, 750, 4500)
    load = np.clip(load, 8, 100)
    coolant = np.clip(coolant, 20, 104)

    intake_temp = np.clip(rng.normal(24, 10, n_samples) + 0.08 * (coolant - 70), 2, 58)

    boost = np.clip(
        1.0 + 1.38 * (load / 100.0) ** 1.15 * (0.45 + 0.55 * (rpm / 4500.0))
        + rng.normal(0, 0.07, n_samples),
        0.98,
        2.65,
    )

    egr_base = 42.0 * (1.0 - (load / 115.0) ** 1.3) * np.where(coolant < 50, 0.45, 1.0)
    egr = np.clip(egr_base + rng.normal(0, 4.5, n_samples), 0.0, 48.0)

    afr_lambda = np.clip(
        2.95 - 1.72 * (load / 100.0) ** 0.9 - 0.008 * egr + rng.normal(0, 0.11, n_samples),
        1.05,
        3.40,
    )

    inj_timing = np.clip(
        2.0 + 0.0031 * rpm + 0.045 * load + rng.normal(0, 1.1, n_samples),
        0.5,
        18.5,
    )

    base_fuel = 0.45 + 16.2 * (rpm / 4500.0) * (load / 100.0) ** 0.92
    cold_penalty = np.where(coolant < 70, 1.0 + 0.14 * np.maximum(0.0, 70.0 - coolant) / 50.0, 1.0)
    fuel_flow = np.clip(base_fuel * cold_penalty + rng.normal(0, 0.25, n_samples), 0.45, 19.5)

    # 1. CO2 (g/km): stoichiometric diesel ~3160 g CO2 / kg fuel divided by effective speed
    eff_speed_kmh = np.clip(12.0 + 0.036 * rpm + 0.18 * load, 15.0, 165.0)
    co2_g_km = (
        (fuel_flow * 3160.0) / eff_speed_kmh
        + 0.12 * (load - 50.0)
        + 0.000018 * (rpm - 2000.0) ** 2
        + rng.normal(0, 4.2, n_samples)
    )
    co2_g_km = np.clip(co2_g_km, 75.0, 380.0)

    # 2. NOx (mg/km): Zeldovich thermal mechanism + SCR light-off threshold at 75C
    t_comb_idx = (
        0.44 * (load / 100.0)
        + 0.24 * (boost - 1.0) / 1.6
        + 0.20 * (inj_timing / 18.0)
        + 0.12 * (intake_temp / 55.0)
        - 0.36 * (egr / 45.0)
    )
    raw_nox = 52.0 * np.exp(3.15 * t_comb_idx) * (1.0 + 0.18 * (rpm / 4500.0))

    scr_eff = np.where(
        coolant >= 75.0,
        0.74 - 0.16 * np.maximum(0.0, (load - 78.0) / 22.0),
        0.12 + 0.62 * np.clip((coolant - 25.0) / 50.0, 0.0, 1.0),
    )
    nox_tailpipe = raw_nox * (1.0 - scr_eff)
    transient_noise_std = np.where((coolant < 55.0) & (load > 65.0), 18.5, 5.2)
    nox_mg_km = np.clip(nox_tailpipe + rng.normal(0, transient_noise_std), 12.0, 420.0)

    # 3. CO (mg/km): rich spike + cold oxidation catalyst + EGR interaction
    rich_spike = 460.0 * np.exp(-5.0 * (afr_lambda - 1.05))
    cold_delta = np.maximum(0.0, 65.0 - coolant) / 45.0
    cold_cat_factor = 1.0 + 1.95 * (cold_delta ** 1.4)
    egr_co_interaction = 0.055 * (egr ** 1.6) * (load / 100.0)
    co_mg_km = (
        (65.0 + rich_spike + egr_co_interaction) * cold_cat_factor
        + rng.normal(0, 18.0, n_samples)
    )
    co_mg_km = np.clip(co_mg_km, 25.0, 1450.0)

    euro6_exceedance = ((nox_mg_km > 80.0) | (co_mg_km > 500.0)).astype(int)

    df = pd.DataFrame({
        "regime": regimes,
        "rpm": np.round(rpm, 1),
        "engine_load_pct": np.round(load, 2),
        "coolant_temp_c": np.round(coolant, 2),
        "intake_air_temp_c": np.round(intake_temp, 2),
        "boost_pressure_bar": np.round(boost, 3),
        "egr_rate_pct": np.round(egr, 2),
        "air_fuel_ratio": np.round(afr_lambda, 3),
        "injection_timing_btdc": np.round(inj_timing, 2),
        "fuel_flow_kgh": np.round(fuel_flow, 3),
        "co2_g_km": np.round(co2_g_km, 2),
        "nox_mg_km": np.round(nox_mg_km, 2),
        "co_mg_km": np.round(co_mg_km, 2),
        "euro6_exceedance": euro6_exceedance,
    })

    df_raw = df.copy()
    miss_cols = ["egr_rate_pct", "boost_pressure_bar", "intake_air_temp_c", "air_fuel_ratio"]
    for col in miss_cols:
        mask = rng.random(n_samples) < 0.015
        df_raw.loc[mask, col] = np.nan

    n_outliers = int(0.02 * n_samples)
    out_idx = rng.choice(n_samples, size=n_outliers, replace=False)
    for k, idx in enumerate(out_idx):
        mod = k % 4
        if mod == 0:
            df_raw.loc[idx, "coolant_temp_c"] = rng.choice([-40.0, 215.0])
        elif mod == 1:
            df_raw.loc[idx, "rpm"] = rng.uniform(8500, 14000)
        elif mod == 2:
            df_raw.loc[idx, "nox_mg_km"] = rng.uniform(850, 1600)
        else:
            df_raw.loc[idx, "boost_pressure_bar"] = rng.uniform(4.5, 6.5)

    return df_raw


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df_raw = generate_engine_dataset(n_samples=3000, seed=42)
    out_path = os.path.join("data", "engine_emissions_raw.csv")
    df_raw.to_csv(out_path, index=False)
    print(f"Generated {len(df_raw)} records -> {out_path}")
