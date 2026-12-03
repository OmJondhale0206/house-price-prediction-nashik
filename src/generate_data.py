"""
Nashik House Price Prediction — Synthetic Real Estate Dataset Generator
Generates 12,000 realistic residential property records across Nashik localities
with INR (₹) pricing driven by locality, area, and property features.
"""

from pathlib import Path
import numpy as np
import pandas as pd

np.random.seed(42)

# Realistic Nashik localities with approximate base ₹/sqft rates
LOCATIONS = {
    "College Road":    {"base_ppsf": 7800, "prob": 0.14, "school_base": 8.8, "transit_base": 0.8},
    "Gangapur Road":   {"base_ppsf": 7200, "prob": 0.18, "school_base": 8.6, "transit_base": 1.6},
    "Indira Nagar":    {"base_ppsf": 5800, "prob": 0.20, "school_base": 8.2, "transit_base": 2.2},
    "Pathardi Phata":  {"base_ppsf": 5200, "prob": 0.16, "school_base": 7.7, "transit_base": 2.8},
    "Nashik Road":     {"base_ppsf": 4900, "prob": 0.14, "school_base": 7.5, "transit_base": 0.9},
    "Satpur":          {"base_ppsf": 4200, "prob": 0.10, "school_base": 6.8, "transit_base": 3.4},
    "Adgaon":          {"base_ppsf": 3700, "prob": 0.08, "school_base": 7.1, "transit_base": 6.5},
}


def generate_housing_dataset(n_properties: int = 12_000) -> pd.DataFrame:
    """Generate a synthetic Nashik housing dataset with realistic locality & area pricing."""
    loc_names = list(LOCATIONS.keys())
    loc_probs = [LOCATIONS[k]["prob"] for k in loc_names]
    location = np.random.choice(loc_names, size=n_properties, p=loc_probs)

    property_type = np.random.choice(
        ["Apartment", "Row House", "Bungalow", "Villa"],
        size=n_properties,
        p=[0.54, 0.22, 0.16, 0.08],
    )

    # Living / built-up area (sqft) by property type
    base_area = np.where(
        property_type == "Apartment", np.random.normal(1150, 310, n_properties),
        np.where(
            property_type == "Row House", np.random.normal(1650, 340, n_properties),
            np.where(
                property_type == "Villa", np.random.normal(3200, 650, n_properties),
                np.random.normal(2450, 520, n_properties),
            ),
        ),
    )
    living_area_sqft = np.clip(base_area, 550, 6000).round(0).astype(int)

    # Plot / lot size (0 for apartments; larger for Bungalow/Villa/outskirts)
    lot_multiplier = np.where(
        property_type == "Apartment", 0.0,
        np.where(property_type == "Row House", 1.2, np.random.uniform(1.6, 3.2, n_properties)),
    )
    outskirt_bonus = np.where(np.isin(location, ["Adgaon", "Pathardi Phata"]), 900, 0)
    lot_size_sqft = np.where(
        property_type == "Apartment",
        0,
        (living_area_sqft * lot_multiplier + outskirt_bonus + np.random.normal(0, 250, n_properties)).clip(800, 18000),
    ).round(0).astype(int)

    bedrooms = np.clip(np.round(living_area_sqft / 520 + np.random.normal(0, 0.45, n_properties)), 1, 6).astype(int)
    bathrooms = np.clip(np.round((bedrooms * 0.85 + np.random.normal(0.1, 0.35, n_properties)) * 2) / 2, 1.0, 6.0)
    stories = np.where(property_type == "Apartment", 1, np.random.choice([1, 2, 3], size=n_properties, p=[0.35, 0.52, 0.13]))

    year_built = np.random.randint(1980, 2026, size=n_properties)
    property_age = 2026 - year_built
    renovated = np.where((property_age > 15) & (np.random.rand(n_properties) < 0.35), 1, 0)

    garage_spaces = np.where(
        property_type == "Apartment",
        np.random.choice([0, 1, 2], size=n_properties, p=[0.20, 0.65, 0.15]),
        np.random.choice([1, 2, 3], size=n_properties, p=[0.35, 0.50, 0.15]),
    )
    has_pool = np.where(
        np.isin(property_type, ["Bungalow", "Villa"]) & (living_area_sqft > 2200),
        np.random.choice([0, 1], size=n_properties, p=[0.80, 0.20]),
        0,
    )
    condition_score = np.clip(
        np.round(3.6 - 0.022 * property_age + 1.1 * renovated + np.random.normal(0, 0.7, n_properties)),
        1, 5,
    ).astype(int)

    ppsf_base = np.array([LOCATIONS[loc]["base_ppsf"] for loc in location], dtype=float)
    school_rating = np.clip(
        np.array([LOCATIONS[loc]["school_base"] for loc in location]) + np.random.normal(0, 0.7, n_properties),
        1.0, 10.0,
    ).round(1)
    distance_to_transit_km = np.clip(
        np.array([LOCATIONS[loc]["transit_base"] for loc in location]) + np.random.exponential(0.9, n_properties),
        0.2, 18.0,
    ).round(2)

    # ── Price Generation in INR (₹) ──────────────────────────────────────────
    type_factor = np.where(
        property_type == "Villa", 1.18,
        np.where(property_type == "Bungalow", 1.10,
                 np.where(property_type == "Row House", 1.00, 0.94)),
    )

    area_component = ppsf_base * (living_area_sqft ** 0.975) * 1.18 * type_factor
    lot_component = 220.0 * np.sqrt(lot_size_sqft) * (ppsf_base / 5000.0)
    room_component = 2_20_000 * bedrooms + 1_80_000 * bathrooms + 1_50_000 * garage_spaces
    quality_component = (
        4_50_000 * (condition_score - 3)
        + 5_50_000 * renovated
        + 9_00_000 * has_pool
        + 2_40_000 * (school_rating - 7.5)
        - 1_80_000 * np.log1p(distance_to_transit_km)
        - 42_000 * property_age * (1 - 0.45 * renovated)
    )

    raw_price = area_component + lot_component + room_component + quality_component
    noise = np.random.normal(0, 0.05 * np.maximum(raw_price, 25_00_000))
    house_price = np.clip(raw_price + noise, 18_00_000, 8_50_00_000).round(-3).astype(int)

    df = pd.DataFrame({
        "property_id":            [f"NSK{str(i).zfill(5)}" for i in range(1, n_properties + 1)],
        "location":               location,
        "property_type":          property_type,
        "living_area_sqft":       living_area_sqft,
        "lot_size_sqft":          lot_size_sqft,
        "bedrooms":               bedrooms,
        "bathrooms":              bathrooms,
        "stories":                stories,
        "year_built":             year_built,
        "property_age":           property_age,
        "renovated":              renovated,
        "garage_spaces":          garage_spaces,
        "has_pool":               has_pool,
        "condition_score":        condition_score,
        "school_rating":          school_rating,
        "distance_to_transit_km": distance_to_transit_km,
        "house_price":            house_price,
    })

    return df


if __name__ == "__main__":
    out_dir = Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "housing_data.csv"

    df = generate_housing_dataset()
    df.to_csv(out_path, index=False)

    print(f"Nashik dataset saved → {out_path} ({len(df):,} properties)")
    print(f"Price range: ₹{df['house_price'].min()/1e5:.1f}L – ₹{df['house_price'].max()/1e5:.1f}L | Median: ₹{df['house_price'].median()/1e5:.2f}L")
    print("\nMedian Price by Nashik Locality:")
    print(df.groupby("location")["house_price"].median().sort_values(ascending=False).apply(lambda x: f"₹{x/1e5:.2f} Lakhs (₹{x:,.0f})"))
