"""
House Price Prediction — Regression & Feature Engineering Pipeline
Trains & compares Linear Regression, Random Forest Regressor, and XGBoost Regressor.
Generates evaluation metrics, location/area impact analysis, and diagnostic plots.
"""

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import engineer_features, get_feature_columns

DATA_PATH = ROOT / "data" / "housing_data.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

# ── Theme ────────────────────────────────────────────────────────────────────
BG_DARK = "#0F1117"
BG_CARD = "#1A1D27"
TEXT_COLOR = "#E2E8F0"
GRID_COLOR = "#2D3250"
PALETTE = {
    "Linear Regression": "#4ECDC4",
    "Random Forest":     "#FFEAA7",
    "XGBoost":           "#FF6B6B",
}


def style_ax(ax, fig):
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.grid(True, linestyle="--", alpha=0.25, color=GRID_COLOR)


def load_and_prepare():
    if not DATA_PATH.exists():
        from generate_data import generate_housing_dataset
        df = generate_housing_dataset()
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)

    df_feat = engineer_features(df)
    feature_cols = get_feature_columns(df_feat)

    X = df_feat[feature_cols]
    y = df_feat["house_price"]
    print(f"Loaded {len(df):,} properties | {len(feature_cols)} engineered features")
    return df, X, y, feature_cols


def build_models():
    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=180,
                max_depth=16,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "XGBoost": Pipeline([
            ("model", XGBRegressor(
                n_estimators=250,
                max_depth=6,
                learning_rate=0.07,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }


def train_and_evaluate(X, y, feature_cols):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    models = build_models()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    results = {}
    metrics_out = {}

    print("\n" + "=" * 68)
    print(f"{'Regression Model Benchmark (Test N=' + str(len(y_test)) + ')':^68}")
    print("=" * 68)

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        rmse = float(root_mean_squared_error(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))
        mape = float(mean_absolute_percentage_error(y_test, y_pred) * 100)
        cv_r2 = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1).mean())

        results[name] = {
            "pipe": pipe,
            "y_pred": y_pred,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "mape": mape,
            "cv_r2": cv_r2,
        }
        metrics_out[name] = {
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
            "r2": round(r2, 4),
            "cv_r2": round(cv_r2, 4),
            "mape_pct": round(mape, 2),
        }

        joblib.dump(pipe, MODEL_DIR / f"{name.lower().replace(' ', '_')}.pkl")

        print(f"[{name}]")
        print(f"  R² Score (Test / 5-CV): {r2:.4f} / {cv_r2:.4f}")
        print(f"  RMSE:                   ₹{rmse:,.0f} (₹{rmse/1e5:.2f}L)")
        print(f"  MAE:                    ₹{mae:,.0f} (₹{mae/1e5:.2f}L)")
        print(f"  MAPE:                   {mape:.2f}%")
        print("-" * 68)

    joblib.dump(feature_cols, MODEL_DIR / "feature_columns.pkl")
    return results, y_test, metrics_out


def plot_actual_vs_predicted(results, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(16, 5))
    fig.patch.set_facecolor(BG_DARK)

    sample_idx = np.random.choice(len(y_test), size=min(1200, len(y_test)), replace=False)
    y_true_s = y_test.iloc[sample_idx].values / 1e5

    for ax, (name, r) in zip(axes, results.items()):
        style_ax(ax, fig)
        y_pred_s = r["y_pred"][sample_idx] / 1e5
        ax.scatter(y_true_s, y_pred_s, alpha=0.45, s=14, color=PALETTE[name], edgecolors="none")
        lims = [min(y_true_s.min(), y_pred_s.min()), max(y_true_s.max(), y_pred_s.max())]
        ax.plot(lims, lims, "w--", lw=1.3, alpha=0.6, label="Ideal Fit")
        ax.set_title(f"{name}\nR² = {r['r2']:.4f} | RMSE = ₹{r['rmse']/1e5:.2f}L", color=TEXT_COLOR, fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual Price (₹ Lakhs)", color=TEXT_COLOR)
        ax.set_ylabel("Predicted Price (₹ Lakhs)", color=TEXT_COLOR)
        ax.legend(facecolor=BG_CARD, labelcolor=TEXT_COLOR, fontsize=8)

    plt.suptitle("Actual vs Predicted Nashik House Prices", color=TEXT_COLOR, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "actual_vs_predicted.png", dpi=150, facecolor=BG_DARK, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved actual_vs_predicted.png")


def plot_location_area_effect(df):
    df_plot = df.copy()
    df_plot["price_per_sqft"] = df_plot["house_price"] / df_plot["living_area_sqft"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.patch.set_facecolor(BG_DARK)

    # Left: Price per sqft by location
    style_ax(axes[0], fig)
    order = df_plot.groupby("location")["price_per_sqft"].median().sort_values(ascending=True).index
    medians = df_plot.groupby("location")["price_per_sqft"].median().reindex(order)
    colors = sns.color_palette("coolwarm", len(order))
    bars = axes[0].barh(order, medians.values, color=colors, alpha=0.9)
    for bar, val in zip(bars, medians.values):
        axes[0].text(val + 80, bar.get_y() + bar.get_height() / 2, f"₹{val:,.0f}/sqft",
                     va="center", color=TEXT_COLOR, fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(0, medians.max() * 1.24)
    axes[0].set_title("Effect of Nashik Locality: Median ₹/SqFt", color=TEXT_COLOR, fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Median Price per SqFt (₹)", color=TEXT_COLOR)

    # Right: Area vs Price trendlines across top/mid/low Nashik localities
    style_ax(axes[1], fig)
    focus_locs = ["College Road", "Gangapur Road", "Indira Nagar", "Adgaon"]
    loc_colors = ["#FF6B6B", "#FFEAA7", "#4ECDC4", "#94A3B8"]
    for loc, col in zip(focus_locs, loc_colors):
        sub = df_plot[df_plot["location"] == loc].sample(min(400, (df_plot["location"] == loc).sum()), random_state=42)
        axes[1].scatter(sub["living_area_sqft"], sub["house_price"] / 1e5, alpha=0.35, s=14, color=col, label=loc)
        z = np.polyfit(sub["living_area_sqft"], sub["house_price"] / 1e5, 1)
        xs = np.linspace(sub["living_area_sqft"].min(), sub["living_area_sqft"].max(), 50)
        axes[1].plot(xs, np.polyval(z, xs), color=col, lw=2.2)

    axes[1].set_title("Effect of Area × Locality on Nashik House Price", color=TEXT_COLOR, fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Living Area (SqFt)", color=TEXT_COLOR)
    axes[1].set_ylabel("House Price (₹ Lakhs)", color=TEXT_COLOR)
    axes[1].legend(facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "location_area_effect.png", dpi=150, facecolor=BG_DARK, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved location_area_effect.png")


def plot_feature_importance(results, feature_cols):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor(BG_DARK)

    for ax, name in zip(axes, ["Random Forest", "XGBoost"]):
        style_ax(ax, fig)
        est = results[name]["pipe"].named_steps["model"]
        imp = est.feature_importances_
        idx = np.argsort(imp)[-12:]
        labels = [feature_cols[i].replace("_", " ").title() for i in idx]
        ax.barh(labels, imp[idx], color=PALETTE[name], alpha=0.88)
        ax.set_title(f"{name} — Top 12 Features", color=TEXT_COLOR, fontsize=11, fontweight="bold")
        ax.set_xlabel("Relative Importance", color=TEXT_COLOR)

    plt.suptitle("Feature Engineering & Property Importance", color=TEXT_COLOR, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "feature_importance.png", dpi=150, facecolor=BG_DARK, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved feature_importance.png")


def plot_model_comparison(results):
    names = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(BG_DARK)

    # R2 comparison
    style_ax(axes[0], fig)
    r2_vals = [results[n]["r2"] for n in names]
    bars0 = axes[0].bar(names, r2_vals, color=[PALETTE[n] for n in names], width=0.5)
    for b, v in zip(bars0, r2_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", color=TEXT_COLOR, fontweight="bold")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("R² Score Comparison (Higher = Better)", color=TEXT_COLOR, fontsize=11, fontweight="bold")
    axes[0].set_ylabel("R² Score", color=TEXT_COLOR)

    # RMSE & MAE comparison
    style_ax(axes[1], fig)
    x = np.arange(len(names))
    w = 0.35
    rmse_vals = [results[n]["rmse"] / 1e5 for n in names]
    mae_vals = [results[n]["mae"] / 1e5 for n in names]
    b1 = axes[1].bar(x - w / 2, rmse_vals, w, label="RMSE (₹ Lakhs)", color="#FF6B6B", alpha=0.9)
    b2 = axes[1].bar(x + w / 2, mae_vals, w, label="MAE (₹ Lakhs)", color="#4ECDC4", alpha=0.9)
    for b in list(b1) + list(b2):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"₹{b.get_height():.2f}L",
                     ha="center", color=TEXT_COLOR, fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, color=TEXT_COLOR)
    axes[1].set_ylim(0, max(rmse_vals) * 1.25)
    axes[1].set_title("Prediction Error Comparison (Lower = Better)", color=TEXT_COLOR, fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Error (₹ Lakhs)", color=TEXT_COLOR)
    axes[1].legend(facecolor=BG_CARD, labelcolor=TEXT_COLOR)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "model_comparison.png", dpi=150, facecolor=BG_DARK, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved model_comparison.png")


def main():
    print("=" * 68)
    print("  House Price Prediction — Regression & Feature Engineering")
    print("=" * 68)

    df, X, y, feature_cols = load_and_prepare()
    results, y_test, metrics_out = train_and_evaluate(X, y, feature_cols)

    print("\n── Generating Visualisations ──")
    plot_actual_vs_predicted(results, y_test)
    plot_location_area_effect(df)
    plot_feature_importance(results, feature_cols)
    plot_model_comparison(results)

    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\n✓ Metrics saved → {metrics_path}")

    best = max(metrics_out, key=lambda k: metrics_out[k]["r2"])
    print(f"🏆 Best Model by R²: {best} (R² = {metrics_out[best]['r2']:.4f}, RMSE = ₹{metrics_out[best]['rmse']:,.0f})")


if __name__ == "__main__":
    main()
