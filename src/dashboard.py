"""
House Price Prediction — Interactive Real Estate Analytics Dashboard
Run: python src/dashboard.py
Open: http://127.0.0.1:8050
"""

import json
from pathlib import Path

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html

ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "housing_data.csv"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

BG_DARK = "#0F1117"
BG_CARD = "#1A1D27"
ACCENT1 = "#4ECDC4"
ACCENT2 = "#FF6B6B"
ACCENT3 = "#FFEAA7"
TEXT_COLOR = "#E2E8F0"
BORDER = "#2D3250"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG_CARD,
    plot_bgcolor=BG_CARD,
    font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
    margin=dict(l=40, r=20, t=50, b=40),
)

df = pd.read_csv(DATA_PATH)
df["price_per_sqft"] = (df["house_price"] / df["living_area_sqft"]).round(2)

metrics = {}
if METRICS_PATH.exists():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)


def kpi_card(title, value, sub="", color=ACCENT1):
    return html.Div([
        html.P(title, style={"color": "#94A3B8", "fontSize": "11px", "marginBottom": "4px", "textTransform": "uppercase", "letterSpacing": "0.8px"}),
        html.H3(value, style={"color": color, "margin": "0", "fontSize": "26px", "fontWeight": "700"}),
        html.P(sub, style={"color": "#94A3B8", "fontSize": "11px", "margin": "2px 0 0 0"}),
    ], style={
        "backgroundColor": BG_CARD,
        "border": f"1px solid {BORDER}",
        "borderRadius": "10px",
        "padding": "18px 20px",
        "flex": "1",
        "minWidth": "165px",
    })


def chart_card(children, title=""):
    return html.Div([
        html.H4(title, style={"color": TEXT_COLOR, "fontSize": "14px", "fontWeight": "600", "marginBottom": "12px"}) if title else None,
        children,
    ], style={
        "backgroundColor": BG_CARD,
        "border": f"1px solid {BORDER}",
        "borderRadius": "10px",
        "padding": "18px",
        "marginBottom": "18px",
    })


def build_metrics_table():
    if not metrics:
        return html.P("Run src/train_models.py first to populate model metrics.", style={"color": "#94A3B8"})
    best_model = max(metrics, key=lambda k: metrics[k]["r2"])
    rows = []
    for name, m in metrics.items():
        badge = " 🏆" if name == best_model else ""
        rows.append(html.Tr([
            html.Td(f"{name}{badge}", style={"color": TEXT_COLOR, "fontWeight": "600", "padding": "10px 12px"}),
            html.Td(f"{m['r2']:.4f}", style={"color": ACCENT1, "textAlign": "center", "fontWeight": "700"}),
            html.Td(f"{m['cv_r2']:.4f}", style={"color": ACCENT3, "textAlign": "center"}),
            html.Td(f"₹{m['rmse']/1e5:.2f}L", style={"color": ACCENT2, "textAlign": "center"}),
            html.Td(f"₹{m['mae']/1e5:.2f}L", style={"color": TEXT_COLOR, "textAlign": "center"}),
            html.Td(f"{m['mape_pct']:.2f}%", style={"color": TEXT_COLOR, "textAlign": "center"}),
        ], style={"borderBottom": f"1px solid {BORDER}"}))

    return html.Table([
        html.Thead(html.Tr([
            html.Th(col, style={"color": "#94A3B8", "padding": "8px 12px", "fontSize": "11px",
                                "textTransform": "uppercase", "borderBottom": f"2px solid {BORDER}",
                                "textAlign": "left" if col == "Model" else "center"})
            for col in ["Model", "R² (Test)", "R² (5-CV)", "RMSE", "MAE", "MAPE"]
        ])),
        html.Tbody(rows),
    ], style={"width": "100%", "borderCollapse": "collapse"})


app = Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap",
    ],
    title="Nashik House Price Prediction Dashboard",
)

# Static summary charts
loc_summary = df.groupby("location")[["house_price", "price_per_sqft"]].median().reset_index().sort_values("price_per_sqft")
fig_loc_ppsf = px.bar(
    loc_summary, x="price_per_sqft", y="location", orientation="h",
    color="price_per_sqft", color_continuous_scale=["#4ECDC4", "#FFEAA7", "#FF6B6B"],
    title="Nashik Locality Effect: Median Price per SqFt (₹)",
    labels={"price_per_sqft": "Median ₹/SqFt", "location": "Locality"},
)
fig_loc_ppsf.update_layout(**PLOTLY_LAYOUT)
fig_loc_ppsf.update_coloraxes(showscale=False)

ptype_summary = df.groupby("property_type")["house_price"].median().reset_index().sort_values("house_price")
fig_ptype = px.bar(
    ptype_summary, x="property_type", y="house_price",
    color="property_type", title="Median Price by Property Type (₹)",
    labels={"house_price": "Median Price (₹)", "property_type": "Property Type"},
)
fig_ptype.update_layout(**PLOTLY_LAYOUT, showlegend=False)

app.layout = html.Div([
    html.Div([
        html.H1("🏠 Nashik House Price Prediction & Locality Analytics", style={"color": ACCENT1, "fontSize": "26px", "fontWeight": "700", "margin": "0"}),
        html.P("Nashik Real Estate · Regression & Feature Engineering · Linear Regression · Random Forest · XGBoost",
               style={"color": "#94A3B8", "fontSize": "13px", "margin": "4px 0 0 0"}),
    ], style={"backgroundColor": BG_CARD, "border": f"1px solid {BORDER}", "borderRadius": "10px", "padding": "20px 28px", "marginBottom": "20px"}),

    html.Div([
        kpi_card("Properties Analyzed", f"{len(df):,}", "12,000 Nashik listings", ACCENT1),
        kpi_card("Median House Price", f"₹{df['house_price'].median()/1e5:.1f}L", f"Range: ₹{df['house_price'].min()/1e5:.1f}L–₹{df['house_price'].max()/1e5:.1f}L", ACCENT3),
        kpi_card("Median ₹/SqFt", f"₹{df['price_per_sqft'].median():,.0f}", "Across 7 Nashik localities", ACCENT1),
        kpi_card("Top Locality", "College Road", f"₹{df[df['location']=='College Road']['price_per_sqft'].median():,.0f}/sqft median", ACCENT2),
        kpi_card("Best Model R²", f"{max([m['r2'] for m in metrics.values()], default=0):.4f}", "Evaluated on 20% holdout", "#96CEB4"),
    ], style={"display": "flex", "gap": "14px", "marginBottom": "20px", "flexWrap": "wrap"}),

    html.Div([
        html.Div([
            html.H5("🔍 Filters", style={"color": ACCENT1, "marginBottom": "14px"}),
            html.Label("Location", style={"color": "#94A3B8", "fontSize": "12px"}),
            dcc.Checklist(
                id="filter-location",
                options=[{"label": f"  {loc}", "value": loc} for loc in sorted(df["location"].unique())],
                value=sorted(df["location"].unique()),
                style={"color": TEXT_COLOR, "fontSize": "12px", "marginBottom": "16px"},
            ),
            html.Label("Property Type", style={"color": "#94A3B8", "fontSize": "12px"}),
            dcc.Checklist(
                id="filter-ptype",
                options=[{"label": f"  {p}", "value": p} for p in sorted(df["property_type"].unique())],
                value=sorted(df["property_type"].unique()),
                style={"color": TEXT_COLOR, "fontSize": "12px", "marginBottom": "16px"},
            ),
            html.Label("Living Area (SqFt)", style={"color": "#94A3B8", "fontSize": "12px"}),
            dcc.RangeSlider(
                id="filter-area",
                min=500, max=6500, step=250, value=[500, 6500],
                marks={500: "500", 2500: "2.5k", 4500: "4.5k", 6500: "6.5k"},
                tooltip={"placement": "bottom"},
            ),
        ], style={"width": "240px", "flexShrink": "0", "backgroundColor": BG_CARD, "border": f"1px solid {BORDER}", "borderRadius": "10px", "padding": "18px"}),

        html.Div([
            html.Div([
                chart_card(dcc.Graph(id="scatter-area-price", config={"displayModeBar": False}, style={"height": "340px"})),
                chart_card(dcc.Graph(id="hist-price-dist", config={"displayModeBar": False}, style={"height": "340px"})),
            ], style={"display": "grid", "gridTemplateColumns": "1.3fr 1fr", "gap": "18px"}),

            html.Div([
                chart_card(dcc.Graph(figure=fig_loc_ppsf, config={"displayModeBar": False}, style={"height": "310px"})),
                chart_card(dcc.Graph(figure=fig_ptype, config={"displayModeBar": False}, style={"height": "310px"})),
            ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "18px"}),

            chart_card(build_metrics_table(), title="📊 Regression Model Comparison (Linear Regression vs Random Forest vs XGBoost)"),
        ], style={"flex": "1", "minWidth": "0"}),
    ], style={"display": "flex", "gap": "18px", "alignItems": "flex-start"}),
], style={"backgroundColor": BG_DARK, "minHeight": "100vh", "padding": "22px", "fontFamily": "Inter, sans-serif"})


@app.callback(
    Output("scatter-area-price", "figure"),
    Output("hist-price-dist", "figure"),
    Input("filter-location", "value"),
    Input("filter-ptype", "value"),
    Input("filter-area", "value"),
)
def update_charts(locations, ptypes, area_range):
    dff = df[
        df["location"].isin(locations)
        & df["property_type"].isin(ptypes)
        & df["living_area_sqft"].between(area_range[0], area_range[1])
    ]
    sample = dff.sample(min(1800, len(dff)), random_state=42)

    fig_scatter = px.scatter(
        sample, x="living_area_sqft", y="house_price", color="location",
        opacity=0.65,
        title=f"Area vs House Price by Nashik Locality (n={len(dff):,})",
        labels={"living_area_sqft": "Living Area (SqFt)", "house_price": "House Price (₹)"},
        hover_data=["property_type", "bedrooms", "bathrooms", "school_rating"],
    )
    fig_scatter.update_layout(**PLOTLY_LAYOUT)

    fig_hist = px.histogram(
        dff, x="house_price", nbins=35, color_discrete_sequence=[ACCENT1],
        title="Nashik House Price Distribution (Filtered)",
        labels={"house_price": "House Price (₹)"},
    )
    fig_hist.update_layout(**PLOTLY_LAYOUT)
    return fig_scatter, fig_hist


if __name__ == "__main__":
    print("\n🚀 Launching House Price Dashboard → http://127.0.0.1:8050\n")
    app.run(debug=False, port=8050)
