"""
Nashik House Price Prediction — Shared Feature Engineering Module
Transforms raw property attributes into engineered regression features.
"""

import numpy as np
import pandas as pd

EXPECTED_LOCATIONS = [
    "Adgaon",
    "College Road",
    "Gangapur Road",
    "Indira Nagar",
    "Nashik Road",
    "Pathardi Phata",
    "Satpur",
]

EXPECTED_PROPERTY_TYPES = [
    "Apartment",
    "Bungalow",
    "Row House",
    "Villa",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific real-estate features and align one-hot columns."""
    out = df.copy()

    # Area & spatial ratios
    total_rooms = (out["bedrooms"] + out["bathrooms"]).replace(0, 1)
    out["sqft_per_room"] = out["living_area_sqft"] / total_rooms
    out["lot_to_living_ratio"] = out["lot_size_sqft"] / out["living_area_sqft"].replace(0, 1)
    out["log_living_area"] = np.log1p(out["living_area_sqft"])
    out["log_lot_size"] = np.log1p(out["lot_size_sqft"])
    out["log_transit_dist"] = np.log1p(out["distance_to_transit_km"])

    # Age & quality interactions
    out["effective_age"] = out["property_age"] * (1.0 - 0.45 * out["renovated"])
    out["quality_index"] = out["condition_score"] + 0.8 * out["renovated"] + 0.5 * out["has_pool"]
    out["amenity_score"] = out["garage_spaces"] + 2 * out["has_pool"] + out["bathrooms"]

    # One-hot encode categorical variables consistently
    out = pd.get_dummies(out, columns=["location", "property_type"], dtype=float)

    for loc in EXPECTED_LOCATIONS:
        col = f"location_{loc}"
        if col not in out.columns:
            out[col] = 0.0
        # Explicit locality x area interaction to help linear models capture locality-specific ₹/sqft
        out[f"area_x_{col}"] = out["living_area_sqft"] * out[col]

    for ptype in EXPECTED_PROPERTY_TYPES:
        col = f"property_type_{ptype}"
        if col not in out.columns:
            out[col] = 0.0

    return out


def get_feature_columns(df_encoded: pd.DataFrame) -> list[str]:
    """Return ordered list of model input columns."""
    excluded = {"property_id", "house_price"}
    return sorted([c for c in df_encoded.columns if c not in excluded])
