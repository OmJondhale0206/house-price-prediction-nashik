# 🏠 Nashik House Price Prediction System

> **Regression • Feature Engineering**  
> Predict house prices across Nashik localities using property features · Study the effect of locality and area · Compare Linear Regression, Random Forest, and XGBoost.

---

## 📁 Project Structure

```
house-price-prediction/
├── src/
│   ├── generate_data.py    # Synthetic 12,000-property real-estate dataset
│   ├── features.py         # Shared domain feature engineering module
│   ├── train_models.py     # Linear Regression, Random Forest & XGBoost pipeline
│   ├── predict.py          # Single-property valuation CLI
│   └── dashboard.py        # Interactive Dash / Plotly location & area explorer
├── data/housing_data.csv
├── models/*.pkl
├── outputs/
│   ├── metrics.json
│   └── plots/
├── run_all.py
└── requirements.txt
```

---

## ⚡ Quick Start

```bash
pip install -r requirements.txt
python run_all.py
# Open http://127.0.0.1:8050
```

Or run individual scripts:
```bash
python src/generate_data.py
python src/train_models.py
python src/predict.py
python src/dashboard.py
```

---

## 🔧 Engineered Features

- `sqft_per_room` — average room spaciousness
- `lot_to_living_ratio` — yard-to-building footprint ratio
- `log_living_area` & `log_lot_size` — captures diminishing marginal $/sqft
- `effective_age` — property age discounted when renovated
- `quality_index` & `amenity_score` — composite condition/renovation/pool/garage scores
- `area_x_location_*` — location × living area interaction terms
