"""
House Price Prediction — Inference CLI
Predicts market value of a property using Linear Regression, Random Forest, and XGBoost.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import engineer_features

MODEL_DIR = ROOT / "models"

SAMPLE_PROPERTY = {
    "location": "Gangapur Road",
    "property_type": "Row House",
    "living_area_sqft": 1850,
    "lot_size_sqft": 2400,
    "bedrooms": 3,
    "bathrooms": 3.0,
    "stories": 2,
    "year_built": 2018,
    "property_age": 8,
    "renovated": 0,
    "garage_spaces": 2,
    "has_pool": 0,
    "condition_score": 4,
    "school_rating": 8.6,
    "distance_to_transit_km": 1.6,
}


def predict_property(prop: dict):
    feature_cols_path = MODEL_DIR / "feature_columns.pkl"
    if not feature_cols_path.exists():
        print("Models not found. Run 'python src/train_models.py' first.")
        return

    feature_cols = joblib.load(feature_cols_path)
    df_raw = pd.DataFrame([prop])
    df_feat = engineer_features(df_raw)

    for col in feature_cols:
        if col not in df_feat.columns:
            df_feat[col] = 0.0
    X = df_feat[feature_cols]

    print("\n" + "=" * 66)
    print("  🏠 Nashik House Price Valuation — Property Profile")
    print("=" * 66)
    print(f"  Locality:       {prop['location']}, Nashik ({prop['property_type']})")
    print(f"  Living Area:    {prop['living_area_sqft']:,} sqft | Plot: {prop['lot_size_sqft']:,} sqft")
    print(f"  Layout:         {prop['bedrooms']} Bed / {prop['bathrooms']} Bath / {prop['stories']} Stories")
    print(f"  Age / Cond.:    {prop['property_age']} yrs old | Condition {prop['condition_score']}/5")
    print(f"  Neighborhood:   School {prop['school_rating']}/10 | Transit {prop['distance_to_transit_km']} km")
    print("-" * 66)

    preds = {}
    for model_name in ["Linear Regression", "Random Forest", "XGBoost"]:
        model_path = MODEL_DIR / f"{model_name.lower().replace(' ', '_')}.pkl"
        if model_path.exists():
            pipe = joblib.load(model_path)
            price = float(pipe.predict(X)[0])
            preds[model_name] = price
            ppsf = price / max(prop["living_area_sqft"], 1)
            print(f"  {model_name:<20}  ₹{price/1e5:>6.2f} Lakhs (₹{price:>10,.0f})  [₹{ppsf:,.0f}/sqft]")

    if preds:
        avg_val = sum(preds.values()) / len(preds)
        print("-" * 66)
        print(f"  Ensemble Mean Valuation:  ₹{avg_val/1e5:.2f} Lakhs (₹{avg_val:,.0f})")
    print("=" * 66 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Nashik house price for a property")
    parser.add_argument("--json", type=str, help="Path to property JSON file")
    args = parser.parse_args()

    if args.json:
        with open(args.json) as f:
            prop_data = json.load(f)
    else:
        prop_data = SAMPLE_PROPERTY
        print("ℹ  Using built-in sample Nashik property (Gangapur Road, 1,850 sqft).")

    predict_property(prop_data)
