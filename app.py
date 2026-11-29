"""
Streamlit demonstracinė grafinė sąsaja (UI) semestro projektui:
"Išmetamųjų teršalų prognozavimas pagal variklio parametrus" (Grupė I-ATE-5)

Paleidimas:
    streamlit run app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Išmetamųjų teršalų prognozavimas (I-ATE-5)",
    page_icon="🚗",
    layout="wide",
)

MODEL_PATH = os.path.join("models", "emissions_bundle.pkl")


@st.cache_resource
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def build_features(row_dict: dict) -> pd.DataFrame:
    df = pd.DataFrame([row_dict])
    df["power_index"] = (df["rpm"] * df["engine_load_pct"]) / 1000.0
    df["thermal_load_proxy"] = df["engine_load_pct"] * df["boost_pressure_bar"] / (df["egr_rate_pct"] + 5.0)
    df["cold_deficit_c"] = np.maximum(0.0, 75.0 - df["coolant_temp_c"])
    df["fuel_per_krpm"] = df["fuel_flow_kgh"] / (df["rpm"] / 1000.0)
    return df


def main():
    st.title("Išmetamųjų teršalų (CO₂, NOx, CO) prognozavimo sistema")
    st.caption(
        "AI semestro projektas | Grupė I-ATE-5: M. Mirončikas, O. Berchenko, M. Dikšaitis, G. Dzevaltauskas, R. Blažaitis"
    )

    bundle = load_bundle()
    if bundle is None:
        st.error(
            "Modelių failas `models/emissions_bundle.pkl` nerastas. "
            "Pirmiausia paleiskite:\n\n"
            "`python code/generate_data.py && python code/train_and_evaluate.py`"
        )
        return

    st.sidebar.header("Variklio parametrai (OBD-II įvestis)")
    preset = st.sidebar.selectbox(
        "Greitas režimo pasirinkimas:",
        ["Rankinis nustatymas", "Laisvoji eiga (šiltas)", "Miesto / užmiesčio kruizas", "Magistralė (didelė apkrova)", "Šaltas užvedimas (25 °C)"],
    )

    defaults = {
        "rpm": 2100.0, "load": 48.0, "coolant": 90.0, "intake": 24.0,
        "boost": 1.55, "egr": 25.0, "afr": 2.05, "timing": 10.5, "fuel": 5.2
    }
    if preset == "Laisvoji eiga (šiltas)":
        defaults = dict(rpm=850.0, load=16.0, coolant=88.0, intake=26.0, boost=1.05, egr=36.0, afr=2.70, timing=5.2, fuel=0.95)
    elif preset == "Miesto / užmiesčio kruizas":
        defaults = dict(rpm=2050.0, load=48.0, coolant=90.0, intake=24.0, boost=1.55, egr=26.0, afr=2.05, timing=10.5, fuel=5.1)
    elif preset == "Magistralė (didelė apkrova)":
        defaults = dict(rpm=3400.0, load=88.0, coolant=95.0, intake=32.0, boost=2.30, egr=6.0, afr=1.35, timing=16.2, fuel=13.4)
    elif preset == "Šaltas užvedimas (25 °C)":
        defaults = dict(rpm=1800.0, load=62.0, coolant=28.0, intake=10.0, boost=1.55, egr=9.0, afr=1.65, timing=10.0, fuel=5.9)

    rpm = st.sidebar.slider("Variklio sūkiai (RPM)", 750.0, 4500.0, defaults["rpm"], 50.0)
    load = st.sidebar.slider("Variklio apkrova (%)", 8.0, 100.0, defaults["load"], 1.0)
    coolant = st.sidebar.slider("Aušinimo skysčio temperatūra (°C)", 20.0, 104.0, defaults["coolant"], 1.0)
    intake = st.sidebar.slider("Įsiurbiamo oro temperatūra (°C)", 2.0, 58.0, defaults["intake"], 1.0)
    boost = st.sidebar.slider("Turbokompresoriaus slėgis (bar abs.)", 0.98, 2.65, defaults["boost"], 0.02)
    egr = st.sidebar.slider("EGR vožtuvo atidarymas (%)", 0.0, 48.0, defaults["egr"], 1.0)
    afr = st.sidebar.slider("Oro/kuro santykis Lambda (λ)", 1.05, 3.40, defaults["afr"], 0.05)
    timing = st.sidebar.slider("Įpurškimo kampas (°BTDC)", 0.5, 18.5, defaults["timing"], 0.5)
    fuel = st.sidebar.slider("Kuro sąnaudos (kg/h)", 0.45, 19.5, defaults["fuel"], 0.1)

    user_input = {
        "rpm": rpm,
        "engine_load_pct": load,
        "coolant_temp_c": coolant,
        "intake_air_temp_c": intake,
        "boost_pressure_bar": boost,
        "egr_rate_pct": egr,
        "air_fuel_ratio": afr,
        "injection_timing_btdc": timing,
        "fuel_flow_kgh": fuel,
    }

    X_in = build_features(user_input)[bundle["feature_names"]]
    co2_pred = float(bundle["models"]["co2_g_km"].predict(X_in)[0])
    nox_pred = float(bundle["models"]["nox_mg_km"].predict(X_in)[0])
    co_pred = float(bundle["models"]["co_mg_km"].predict(X_in)[0])
    exceeds = (nox_pred > 80.0) or (co_pred > 500.0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CO₂ emisija", f"{co2_pred:.1f} g/km")
    c2.metric("NOx emisija", f"{nox_pred:.1f} mg/km", delta=f"{nox_pred - 80.0:+.1f} vs Euro 6d (80)", delta_color="inverse")
    c3.metric("CO emisija", f"{co_pred:.1f} mg/km", delta=f"{co_pred - 500.0:+.1f} vs Euro 6d (500)", delta_color="inverse")
    if exceeds:
        c4.error("EURO 6d: VIRŠIJA RIBĄ")
    else:
        c4.success("EURO 6d: ATITINKA NORMĄ")

    st.divider()
    st.subheader("XAI paaiškinamumas: kiekvieno parametro įtaka dabartinei NOx prognozei")
    st.write(
        "Lokali jautrumo analizė rodo, kiek pasikeistų NOx prognozė, jei atskiras parametras "
        "būtų pakeistas į medianinę (tipinę) vertę, kitiems parametrams nekintant."
    )

    medians = bundle["feature_medians"]
    lt_map = {
        "rpm": "Sūkiai (RPM)", "engine_load_pct": "Apkrova (%)", "coolant_temp_c": "Aušinimo t. (°C)",
        "intake_air_temp_c": "Įsiurb. oro t.", "boost_pressure_bar": "Turboslėgis (bar)",
        "egr_rate_pct": "EGR (%)", "air_fuel_ratio": "Lambda (λ)",
        "injection_timing_btdc": "Įpurškimo kampas", "fuel_flow_kgh": "Kuro sąnaudos"
    }

    impacts = {}
    for k in bundle["base_features"]:
        alt = dict(user_input)
        alt[k] = medians[k]
        X_alt = build_features(alt)[bundle["feature_names"]]
        alt_nox = float(bundle["models"]["nox_mg_km"].predict(X_alt)[0])
        impacts[lt_map[k]] = nox_pred - alt_nox

    imp_s = pd.Series(impacts).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    colors = ["#0E7C7B" if v < 0 else "#C83E3B" for v in imp_s.values]
    ax.barh(imp_s.index, imp_s.values, color=colors)
    ax.axvline(0, color="#0F2942", linewidth=1.1)
    ax.set_xlabel("Įtaka NOx emisijai lyginant su medianiniu režimu (mg/km)")
    ax.set_title("Raudona = didina NOx | Žalia = mažina NOx")
    ax.grid(axis="x", alpha=0.3)
    st.pyplot(fig)

    st.info(
        "Pastaba (Saugos ir etikos ribojimas): ši sistema yra tik informacinis / diagnostinis įrankis. "
        "Ji tiesiogiai nevaldo variklio valdymo bloko (ECU) ir nekeičia įpurškimo žemėlapių."
    )


if __name__ == "__main__":
    main()
