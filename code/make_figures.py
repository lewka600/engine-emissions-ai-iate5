"""
Generates 5 publication-grade figures (Lithuanian labels) for the semester project report.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "figure.dpi": 220,
})

NAVY = "#0F2942"
TEAL = "#0E7C7B"
AMBER = "#D97706"
CORAL = "#C83E3B"
SLATE = "#64748B"

LT_LABELS = {
    "rpm": "Sūkiai (RPM)",
    "engine_load_pct": "Apkrova (%)",
    "coolant_temp_c": "Aušinimo t. (°C)",
    "intake_air_temp_c": "Įsiurb. oro t. (°C)",
    "boost_pressure_bar": "Turboslėgis (bar)",
    "egr_rate_pct": "EGR (%)",
    "air_fuel_ratio": "Lambda (λ)",
    "injection_timing_btdc": "Įpurškimo kampas (°)",
    "fuel_flow_kgh": "Kuro sąnaudos (kg/h)",
    "power_index": "Galios indeksas",
    "thermal_load_proxy": "Terminė apkrova",
    "cold_deficit_c": "Šalto variklio deficitas",
    "fuel_per_krpm": "Kuras / 1000 RPM",
    "co2_g_km": "CO₂ (g/km)",
    "nox_mg_km": "NOx (mg/km)",
    "co_mg_km": "CO (mg/km)",
}


def main():
    os.makedirs("figures", exist_ok=True)
    df_clean = pd.read_csv(os.path.join("data", "engine_emissions_clean.csv"))
    df_pred = pd.read_csv(os.path.join("data", "test_predictions.csv"))
    with open(os.path.join("data", "metrics_summary.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # FIGURE 1
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    cols = [
        "rpm", "engine_load_pct", "coolant_temp_c", "boost_pressure_bar",
        "egr_rate_pct", "air_fuel_ratio", "injection_timing_btdc", "fuel_flow_kgh",
        "co2_g_km", "nox_mg_km", "co_mg_km"
    ]
    corr = df_clean[cols].corr()
    labels_short = [LT_LABELS[c].split(" (")[0] for c in cols]
    sns.heatmap(
        corr, ax=axes[0], annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.78},
        xticklabels=labels_short, yticklabels=labels_short, annot_kws={"size": 7.5}
    )
    axes[0].set_title("1a pav. Variklio parametrų ir teršalų koreliacijų matrica")
    axes[0].tick_params(axis="x", rotation=42, labelsize=8.5)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8.5)

    reg_order = ["idle", "cruise", "high_load", "cold_start"]
    reg_names = ["Laisvoji eiga", "Kruizas", "Didelė apkrova", "Šaltas užvedimas"]
    palette = [SLATE, TEAL, CORAL, AMBER]
    sns.boxplot(
        data=df_clean, x="regime", y="nox_mg_km", order=reg_order,
        palette=palette, ax=axes[1], width=0.55, fliersize=2.5
    )
    axes[1].axhline(80.0, color=CORAL, linestyle="--", linewidth=1.6, label="Euro 6d riba (80 mg/km)")
    axes[1].set_xticklabels(reg_names, rotation=15)
    axes[1].set_xlabel("Variklio darbo režimas")
    axes[1].set_ylabel("NOx emisija (mg/km)")
    axes[1].set_title("1b pav. NOx pasiskirstymas pagal darbo režimus")
    axes[1].legend(loc="upper left", frameon=True)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig1_eda_correlations.png", dpi=220, bbox_inches="tight")
    plt.close()

    # FIGURE 2
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    ax = axes[0]
    y_true = df_pred["nox_mg_km"]
    y_base = df_pred["nox_mg_km_pred_baseline"]
    y_prop = df_pred["nox_mg_km_pred_proposed"]
    r2_b = metrics["targets"]["nox_mg_km"]["Baseline_LinearRegression"]["test"]["r2"]
    r2_p = metrics["targets"]["nox_mg_km"]["Proposed_HistGradientBoosting"]["test"]["r2"]
    ax.scatter(y_true, y_base, alpha=0.35, s=18, color=AMBER, label=f"Bazinis (LR): R²={r2_b:.3f}")
    ax.scatter(y_true, y_prop, alpha=0.55, s=18, color=TEAL, label=f"Siūlomas (HGB): R²={r2_p:.3f}")
    lim = [0, max(y_true.max(), y_prop.max()) * 1.04]
    ax.plot(lim, lim, "--", color=NAVY, linewidth=1.4, label="Ideali prognozė (y = x)")
    ax.axvline(80, color=CORAL, linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axhline(80, color=CORAL, linestyle=":", linewidth=1.2, alpha=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Faktinė NOx emisija (mg/km)")
    ax.set_ylabel("Prognozuota NOx emisija (mg/km)")
    ax.set_title("2a pav. NOx prognozė: Bazinis vs. Siūlomas modelis")
    ax.legend(loc="upper left", fontsize=8.8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    y_true_co = df_pred["co_mg_km"]
    y_base_co = df_pred["co_mg_km_pred_baseline"]
    y_prop_co = df_pred["co_mg_km_pred_proposed"]
    r2_cb = metrics["targets"]["co_mg_km"]["Baseline_LinearRegression"]["test"]["r2"]
    r2_cp = metrics["targets"]["co_mg_km"]["Proposed_HistGradientBoosting"]["test"]["r2"]
    ax.scatter(y_true_co, y_base_co, alpha=0.35, s=18, color=AMBER, label=f"Bazinis (LR): R²={r2_cb:.3f}")
    ax.scatter(y_true_co, y_prop_co, alpha=0.55, s=18, color=TEAL, label=f"Siūlomas (HGB): R²={r2_cp:.3f}")
    lim_co = [0, max(y_true_co.max(), y_prop_co.max()) * 1.04]
    ax.plot(lim_co, lim_co, "--", color=NAVY, linewidth=1.4, label="Ideali prognozė (y = x)")
    ax.set_xlim(lim_co)
    ax.set_ylim(lim_co)
    ax.set_xlabel("Faktinė CO emisija (mg/km)")
    ax.set_ylabel("Prognozuota CO emisija (mg/km)")
    ax.set_title("2b pav. CO prognozė (nelinijinis šalto/riebaus mišinio efektas)")
    ax.legend(loc="upper left", fontsize=8.8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig2_baseline_vs_proposed.png", dpi=220, bbox_inches="tight")
    plt.close()

    # FIGURE 3
    sweep = pd.DataFrame(metrics["depth_sweep_nox"])
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.plot(sweep["max_depth"], sweep["dt_train_rmse"], "o--", color=CORAL, alpha=0.55, label="Decision Tree — Mokymo RMSE (persimokymas)")
    ax.plot(sweep["max_depth"], sweep["dt_test_rmse"], "o-", color=CORAL, linewidth=2.0, label="Decision Tree — Testavimo RMSE")
    ax.plot(sweep["max_depth"], sweep["hgb_train_rmse"], "s--", color=TEAL, alpha=0.55, label="HistGradientBoosting — Mokymo RMSE")
    ax.plot(sweep["max_depth"], sweep["hgb_test_rmse"], "s-", color=NAVY, linewidth=2.3, label="HistGradientBoosting — Testavimo RMSE")
    ax.axvline(6, color=AMBER, linestyle=":", linewidth=1.8, label="Optimalus gylis (max_depth = 6)")
    ax.set_xlabel("Medžio maksimalus gylis (max_depth)")
    ax.set_ylabel("NOx RMSE (mg/km)")
    ax.set_title("3 pav. Hiperparametrų analizė ir nesėkmės dokumentavimas: Decision Tree vs. HGB")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig3_tuning_and_failure.png", dpi=220, bbox_inches="tight")
    plt.close()

    # FIGURE 4
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})
    imp_nox = metrics["xai_permutation_importance"]["nox_mg_km"]
    imp_df = pd.DataFrame([
        {"feature": LT_LABELS.get(k, k), "mean": v["mean"], "std": v["std"]}
        for k, v in imp_nox.items()
    ]).sort_values("mean", ascending=True).tail(8)

    axes[0].barh(imp_df["feature"], imp_df["mean"], xerr=imp_df["std"], color=NAVY, alpha=0.9, capsize=3)
    axes[0].set_xlabel("Permutacinė svarba (R² sumažėjimas maišant požymį)")
    axes[0].set_title("4a pav. XAI: Požymių svarba NOx prognozei (HGB)")
    axes[0].grid(axis="x", alpha=0.3)

    pdp = metrics["pdp_nox"]
    ax2 = axes[1]
    ax2.plot(pdp["load_grid"], pdp["load_avg"], color=CORAL, linewidth=2.4, label="Variklio apkrova (%) → didina NOx")
    ax2.plot(pdp["coolant_grid"], pdp["coolant_avg"], color=TEAL, linewidth=2.4, linestyle="--", label="Aušinimo t. (°C) → SCR aktyvacija >70 °C")
    ax2.axvline(75, color=SLATE, linestyle=":", linewidth=1.4, label="SCR darbinė riba (~75 °C)")
    ax2.set_xlabel("Parametro reikšmė (Apkrova % / Aušinimo t. °C)")
    ax2.set_ylabel("Vidutinė dalinė NOx prognozė (mg/km)")
    ax2.set_title("4b pav. XAI dalinė priklausomybė (PDP): fizikinė validacija")
    ax2.legend(loc="upper right", fontsize=8.3)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig4_xai_importance_pdp.png", dpi=220, bbox_inches="tight")
    plt.close()

    # FIGURE 5
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    reg_keys = ["idle", "cruise", "high_load", "cold_start", "cold_start_high_load_edge"]
    reg_labels = ["Laisvoji\neiga", "Kruizas", "Didelė\napkrova", "Šaltas\nužvedimas", "Ribinis:\nŠaltas+Apkrova"]
    base_vals = [metrics["regime_errors"][k]["baseline_nox_rmse"] for k in reg_keys]
    prop_vals = [metrics["regime_errors"][k]["proposed_nox_rmse"] for k in reg_keys]

    x = np.arange(len(reg_keys))
    w = 0.36
    axes[0].bar(x - w/2, base_vals, w, color=AMBER, label="Bazinis (Linear Regression)")
    axes[0].bar(x + w/2, prop_vals, w, color=TEAL, label="Siūlomas (HistGradientBoosting)")
    for i, (bv, pv) in enumerate(zip(base_vals, prop_vals)):
        axes[0].text(i - w/2, bv + 0.8, f"{bv:.1f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(i + w/2, pv + 0.8, f"{pv:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(reg_labels, fontsize=8.8)
    axes[0].set_ylabel("NOx RMSE (mg/km)")
    axes[0].set_title("5a pav. Paklaidų analizė pagal darbo režimus (nesėkmės ribos)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    cm = np.array(metrics["euro6_classification"]["Proposed_HistGradientBoosting"]["confusion_matrix"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1],
        xticklabels=["Atitinka Euro 6", "Viršija Euro 6"],
        yticklabels=["Faktiškai atitinka", "Faktiškai viršija"],
        annot_kws={"size": 13, "weight": "bold"}
    )
    f1_val = metrics["euro6_classification"]["Proposed_HistGradientBoosting"]["f1"]
    acc_val = metrics["euro6_classification"]["Proposed_HistGradientBoosting"]["accuracy"]
    axes[1].set_xlabel("Prognozuota klasė")
    axes[1].set_ylabel("Faktinė klasė")
    axes[1].set_title(f"5b pav. Euro 6d konfuzijos matrica (Acc={acc_val*100:.1f}%, F1={f1_val:.3f})")

    plt.tight_layout()
    plt.savefig("figures/fig5_regimes_and_euro6_cm.png", dpi=220, bbox_inches="tight")
    plt.close()

    print("All 5 figures generated.")


if __name__ == "__main__":
    main()
