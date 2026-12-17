"""AutoWorth AI — Streamlit Web Application.

Provides four pages backed by the frozen XGBoost regression pipeline and shared
prediction/recommendation logic in car_recommendation.py without retraining.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns
import streamlit as st

import car_recommendation as cr

st.set_page_config(
    page_title="AutoWorth AI — Used Car Price Prediction & Recommender",
    page_icon="🚗",
    layout="wide",
)

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# Custom CSS & Inline SVG Assets
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Global background & typography */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .block-container {
        padding-top: 4.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #EEF2F7;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] .stRadio > label {
        font-weight: 600;
        color: #334155;
        font-size: 0.9rem;
    }

    /* Top breadcrumb bar */
    .top-bar {
        display: flex;
        align-items: center;
        gap: 10px;
        padding-bottom: 14px;
        margin-bottom: 20px;
        border-bottom: 1px solid #E2E8F0;
    }
    .top-bar-brand {
        font-weight: 700;
        font-size: 1rem;
        color: #0F172A;
    }
    .top-bar-pill {
        background-color: #F1F5F9;
        color: #475569;
        border: 1px solid #E2E8F0;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* Hero card */
    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 28px 32px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 24px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 8px 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #475569;
        margin: 0;
        line-height: 1.5;
    }

    /* KPI / Stat cards */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px 18px;
        height: 100%;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .kpi-card-highlight {
        background-color: #F0F6FF;
        border: 1px solid #DBEAFE;
        border-radius: 12px;
        padding: 18px 18px;
        height: 100%;
        box-shadow: 0 1px 2px rgba(37, 99, 235, 0.05);
    }
    .kpi-label {
        font-size: 0.86rem;
        color: #475569;
        font-weight: 500;
        margin-bottom: 6px;
        white-space: nowrap;
    }
    .kpi-value {
        font-size: clamp(1.35rem, 1.9vw, 1.75rem);
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
        margin-bottom: 8px;
        white-space: nowrap;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Pills & Badges */
    .pill-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 6px;
    }
    .pill {
        display: inline-block;
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        color: #1E293B;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .pill-blue {
        display: inline-block;
        background-color: #E0ECFF;
        color: #1E40AF;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .pill-gray {
        display: inline-block;
        background-color: #F1F5F9;
        border: 1px solid #E2E8F0;
        color: #334155;
        padding: 4px 11px;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .pill-green {
        display: inline-block;
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Supported brands strip */
    .brand-strip {
        background-color: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 16px;
        margin: 18px 0 22px 0;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        font-size: 0.85rem;
        color: #475569;
    }

    /* Feature cards container */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 12px !important;
        border: 1px solid #E2E8F0 !important;
        padding: 6px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .feature-icon {
        margin-bottom: 12px;
    }
    .feature-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 8px;
    }
    .feature-desc {
        font-size: 0.92rem;
        color: #475569;
        line-height: 1.5;
        min-height: 54px;
        margin-bottom: 12px;
    }

    /* Primary & secondary buttons */
    div.stButton > button[kind="primary"] {
        background-color: #2563EB;
        border: 1px solid #2563EB;
        color: #FFFFFF;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0.55rem 0.75rem;
        white-space: nowrap;
        transition: all 0.15s ease;
    }
    div.stButton > button[kind="primary"] p,
    div.stButton > button[kind="secondary"] p {
        white-space: nowrap;
        font-size: 0.88rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
        border-color: #1D4ED8;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        color: #0F172A;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0.55rem 0.75rem;
        white-space: nowrap;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #94A3B8;
        background-color: #F8FAFC;
    }

    /* Prediction result card */
    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 14px;
        padding: 24px 28px;
        margin: 18px 0 22px 0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
    }
    .result-label {
        font-size: 1rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 6px;
    }
    .result-price-row {
        display: flex;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 14px;
        margin-bottom: 12px;
    }
    .result-price {
        font-size: 2.75rem;
        font-weight: 800;
        color: #1D4ED8;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .result-note-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px 14px;
        margin-top: 14px;
        font-size: 0.84rem;
        color: #475569;
    }

    /* Sidebar footer */
    .sidebar-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #CBD5E1;
        font-size: 0.82rem;
        color: #334155;
    }
    .sidebar-footer-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 2px;
    }

    /* Section title in performance */
    .chart-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 8px;
    }
</style>
"""

HERO_CAR_SVG = """
<svg width="190" height="96" viewBox="0 0 220 110" fill="none" xmlns="http://www.w3.org/2000/svg">
  <ellipse cx="110" cy="96" rx="88" ry="8" fill="#DBEAFE"/>
  <path d="M34 66C34 59 42 52 54 49L78 30C86 24 98 21 114 21H148C163 21 174 27 183 38L195 52C202 55 206 60 206 67V78C206 82 202 85 197 85H186C184 74 175 67 164 67C153 67 144 74 142 85H86C84 74 75 67 64 67C53 67 44 74 42 85H36C31 85 28 82 28 77V70C28 67 30 66 34 66Z" fill="#FFFFFF" stroke="#2563EB" stroke-width="2.5"/>
  <path d="M82 35L64 49H122V28H106C96 28 88 30 82 35Z" fill="#DBEAFE" stroke="#2563EB" stroke-width="2"/>
  <path d="M128 28V49H176L166 36C160 30 153 28 143 28H128Z" fill="#BFDBFE" stroke="#2563EB" stroke-width="2"/>
  <circle cx="64" cy="84" r="14" fill="#1E3A8A" stroke="#2563EB" stroke-width="2.5"/>
  <circle cx="64" cy="84" r="6" fill="#E0ECFF"/>
  <circle cx="164" cy="84" r="14" fill="#1E3A8A" stroke="#2563EB" stroke-width="2.5"/>
  <circle cx="164" cy="84" r="6" fill="#E0ECFF"/>
  <rect x="33" y="59" width="14" height="5" rx="2.5" fill="#60A5FA"/>
  <rect x="192" y="60" width="10" height="5" rx="2.5" fill="#93C5FD"/>
  <line x1="88" y1="63" x2="140" y2="63" stroke="#93C5FD" stroke-width="2" stroke-linecap="round"/>
</svg>
"""

ICON_PREDICTION_SVG = """
<svg width="42" height="42" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M16 14C16 9.58 20.48 6 26 6C31.52 6 36 9.58 36 14" stroke="#1E3A8A" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M26 14L31 10" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round"/>
  <rect x="7" y="23" width="28" height="11" rx="4" fill="#DBEAFE" stroke="#1E3A8A" stroke-width="2.2"/>
  <path d="M11 23L15 16H27L31 23" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="13" cy="34" r="3.5" fill="#FFFFFF" stroke="#1E3A8A" stroke-width="2.2"/>
  <circle cx="29" cy="34" r="3.5" fill="#FFFFFF" stroke="#1E3A8A" stroke-width="2.2"/>
</svg>
"""

ICON_RECOMMEND_SVG = """
<svg width="42" height="42" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="8" y="8" width="24" height="30" rx="4" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="2.2"/>
  <rect x="15" y="5" width="10" height="6" rx="2" fill="#DBEAFE" stroke="#1E3A8A" stroke-width="2"/>
  <path d="M13 18L15 20L19 16" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="22" y1="18" x2="27" y2="18" stroke="#1E3A8A" stroke-width="2" stroke-linecap="round"/>
  <path d="M13 25L15 27L19 23" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="22" y1="25" x2="27" y2="25" stroke="#1E3A8A" stroke-width="2" stroke-linecap="round"/>
  <circle cx="31" cy="31" r="6" fill="#FFFFFF" stroke="#1E3A8A" stroke-width="2.2"/>
  <line x1="35.5" y1="35.5" x2="40" y2="40" stroke="#2563EB" stroke-width="2.6" stroke-linecap="round"/>
</svg>
"""

ICON_PERFORMANCE_SVG = """
<svg width="42" height="42" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M8 38H40" stroke="#1E3A8A" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M8 10V38" stroke="#1E3A8A" stroke-width="2.2" stroke-linecap="round"/>
  <rect x="13" y="25" width="5" height="13" rx="1.5" fill="#BFDBFE" stroke="#1E3A8A" stroke-width="1.8"/>
  <rect x="22" y="20" width="5" height="18" rx="1.5" fill="#93C5FD" stroke="#1E3A8A" stroke-width="1.8"/>
  <rect x="31" y="15" width="5" height="23" rx="1.5" fill="#60A5FA" stroke="#1E3A8A" stroke-width="1.8"/>
  <path d="M13 19L22 14L28 17L37 9" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="37" cy="9" r="2.2" fill="#2563EB"/>
</svg>
"""


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained XGBoost model...")
def get_cached_model():
    return cr.load_model_and_config()


@st.cache_data(show_spinner="Loading Training reference ranges...")
def get_cached_training_reference():
    return cr.load_training_reference()


@st.cache_data(show_spinner="Loading vehicle catalog...")
def get_cached_catalog():
    catalog = cr.load_catalog()
    options = cr.get_filter_options(catalog)
    return catalog, options


@st.cache_data(show_spinner="Loading evaluation metrics...")
def get_cached_evaluation():
    return cr.load_evaluation_artifacts()


def navigate_to(page_name):
    st.session_state["current_page"] = page_name


def render_top_bar(badge_text: str):
    st.markdown(
        f"""
        <div class="top-bar">
            <span class="top-bar-brand">AutoWorth AI 🚗</span>
            <span class="top-bar-pill">{badge_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Home
# ---------------------------------------------------------------------------
def render_home(catalog, options):
    render_top_bar("UK Used Car Valuation & Recommender")

    # Hero Banner
    st.markdown(
        f"""
        <div class="hero-card">
            <div>
                <h1 class="hero-title">AutoWorth AI</h1>
                <p class="hero-subtitle">
                    Used Car Price Prediction &amp; Budget-Aware Recommendation (UK Historical Listings).
                </p>
            </div>
            <div>{HERO_CAR_SVG}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3 KPI Cards
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Catalog Cars</div>
                <div class="kpi-value">{len(catalog):,}</div>
                <div class="kpi-sub">Verified historical listings</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card-highlight">
                <div class="kpi-label">Supported Brands</div>
                <div class="kpi-value">{len(options['raw_brands'])}</div>
                <div class="kpi-sub">Major UK car manufacturers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Supported Models</div>
                <div class="kpi-value">{len(options['raw_models'])}</div>
                <div class="kpi-sub">Covering years {options['year_min']}–{options['year_max']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Supported Brands Strip
    strip_pills = "".join(f'<span class="pill">{b}</span>' for b in options["raw_brands"])
    st.markdown(
        f"""
        <div class="brand-strip">
            <strong>Supported ({len(options['raw_brands'])}):</strong>
            {strip_pills}
            <span style="color:#CBD5E1; margin: 0 4px;">|</span>
            <span><strong>Years:</strong> {options['year_min']}–{options['year_max']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3 Feature Cards
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="feature-icon">{ICON_PREDICTION_SVG}</div>
                <div class="feature-title">Car Price Prediction</div>
                <div class="feature-desc">
                    Estimate a car's listing price from its specifications using our trained XGBoost model.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "Open Car Price Prediction →",
                on_click=navigate_to,
                args=("Car Price Prediction",),
                type="primary",
                use_container_width=True,
            )

    with f2:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="feature-icon">{ICON_RECOMMEND_SVG}</div>
                <div class="feature-title">Car Recommendation</div>
                <div class="feature-desc">
                    Find vehicles matching your budget and preferences across UK historical listings.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "Open Car Recommendation →",
                on_click=navigate_to,
                args=("Car Recommendation",),
                type="primary",
                use_container_width=True,
            )

    with f3:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="feature-icon">{ICON_PERFORMANCE_SVG}</div>
                <div class="feature-title">Model Performance</div>
                <div class="feature-desc">
                    View evaluation metrics, benchmarks, and model performance charts.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "Open Model Performance →",
                on_click=navigate_to,
                args=("Model Performance",),
                use_container_width=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(
        f"Based on historical UK advertised vehicle prices. Model trained on {len(catalog):,} deduplicated entries."
    )


# ---------------------------------------------------------------------------
# Page 2: Car Price Prediction
# ---------------------------------------------------------------------------
def render_prediction(train_ref, pipe, eval_data=None):
    render_top_bar("Car Price Prediction")

    st.title("Car Price Prediction 🚗")
    st.caption("Enter the vehicle specifications below to estimate its historical UK price in GBP (£).")

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        brand = st.selectbox("Brand", train_ref["raw_brands"])
        brand_models = train_ref["models_by_brand"][brand]
        model = st.selectbox("Car Model", brand_models)
        year = st.number_input(
            "Manufacturing Year",
            min_value=train_ref["year_min"],
            max_value=train_ref["year_max"],
            value=min(2018, train_ref["year_max"]),
            step=1,
            format="%d",
        )

    model_defaults = train_ref.get("default_spec_by_model", {}).get((brand, model), {})
    def_trans = model_defaults.get("transmission", train_ref["raw_transmissions"][0])
    def_fuel = model_defaults.get("fuelType", train_ref["raw_fuel_types"][0])
    trans_idx = (
        train_ref["raw_transmissions"].index(def_trans)
        if def_trans in train_ref["raw_transmissions"]
        else 0
    )
    fuel_idx = (
        train_ref["raw_fuel_types"].index(def_fuel)
        if def_fuel in train_ref["raw_fuel_types"]
        else 0
    )

    with col2:
        transmission = st.selectbox(
            "Transmission",
            train_ref["raw_transmissions"],
            index=trans_idx,
            key=f"pred_trans_{brand}_{model}",
        )
        mileage = st.number_input(
            "Mileage (miles)",
            min_value=1,
            max_value=1000000,
            value=20000,
            step=500,
            format="%d",
        )
        fuel_type = st.selectbox(
            "Fuel Type",
            train_ref["raw_fuel_types"],
            index=fuel_idx,
            key=f"pred_fuel_{brand}_{model}",
        )

    with col3:
        tax = st.number_input(
            "Annual Road Tax (£ GBP)",
            min_value=0,
            max_value=5000,
            value=145,
            step=5,
            format="%d",
        )
        mpg = st.number_input(
            "Fuel Economy (MPG)",
            min_value=0.1,
            max_value=1000.0,
            value=55.0,
            step=0.5,
            format="%.1f",
        )
        is_unknown_eng = st.session_state.get("pred_unknown_eng_cb", False)
        engine_input = st.number_input(
            "Engine Size (Litres, L)",
            min_value=0.0,
            max_value=10.0,
            value=1.2,
            step=0.1,
            format="%.1f",
            disabled=is_unknown_eng,
        )
        unknown_eng = st.checkbox(
            "Unknown Engine Size",
            value=False,
            key="pred_unknown_eng_cb",
            help="Send NaN for native XGBoost missing-value handling.",
        )

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    if st.button("⚡ Predict Price", type="primary"):
        try:
            eng_val = None if unknown_eng else engine_input
            validated, details = cr.validate_prediction_inputs(
                brand=brand,
                model=model,
                year=year,
                transmission=transmission,
                mileage=mileage,
                fuel_type=fuel_type,
                tax=tax,
                mpg=mpg,
                engine_size=eng_val,
                options=train_ref,
                return_details=True,
            )
            est_price = cr.predict_car_price(validated, pipe)

            for note in details["notices"]:
                st.info(note)
            combo_notes = [
                w for w in details["warnings"] if "not observed together in the Training dataset" in w
            ]
            numeric_warnings = [w for w in details["warnings"] if w not in combo_notes]
            for warn in numeric_warnings:
                st.warning(warn)

            # Optional MAE confidence badge from evaluation artifacts
            mae_badge_html = ""
            if eval_data and "final_test_metrics" in eval_data:
                test_mae = eval_data["final_test_metrics"]["test_metrics"]["mae"]
                mae_badge_html = (
                    f'<div style="margin-bottom: 12px;">'
                    f'<span class="pill-green">✓ Model Test MAE: ±£{test_mae:,.0f}</span>'
                    f"</div>"
                )

            eng_display = "Unknown Engine" if unknown_eng else f"{engine_input:.1f}L"
            spec_pills = "".join(
                f'<span class="pill-gray">{txt}</span>'
                for txt in [
                    f"{brand} {model}",
                    f"{year}",
                    f"{mileage:,} mi",
                    eng_display,
                    transmission,
                    fuel_type,
                    f"{mpg:.1f} MPG",
                    f"Road Tax £{tax}",
                ]
            )

            extra_notes = (
                " ".join(f"Note: {n}" for n in combo_notes) + " "
                if combo_notes
                else "Specific combination evaluated against historical UK training data. "
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Estimated Car Price</div>
                    <div class="result-price-row">
                        <span class="result-price">£{est_price:,.0f}</span>
                        <span class="pill-gray">Unrounded estimate: £{est_price:,.2f}</span>
                    </div>
                    {mae_badge_html}
                    <div class="pill-wrap">{spec_pills}</div>
                    <div class="result-note-box">
                        {extra_notes}Estimated from historical UK advertised vehicle prices, not a guaranteed current market valuation.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except ValueError as exc:
            st.error(f"Input Validation Error: {exc}")

    with st.expander("Supported Ranges & Input Notes"):
        st.write(
            f"**Training Reference Ranges:** Year `{train_ref['year_min']}–{train_ref['year_max']}` | "
            f"Mileage `{train_ref['mileage_min']:,}–{train_ref['mileage_max']:,} miles` | "
            f"Tax `£{train_ref['tax_min']:,}–£{train_ref['tax_max']:,}` | "
            f"MPG `{train_ref['mpg_min']:.1f}–{train_ref['mpg_max']:.1f}` | "
            f"Known Engine `{train_ref['engine_min']:.1f}–{train_ref['engine_max']:.1f}L`"
        )
        st.write(
            "For non-electric vehicles (including Hybrid), an entered engine size of `0.0L` is converted to `NaN` "
            "(unknown displacement). Fully Electric vehicles keep `0.0L`."
        )


# ---------------------------------------------------------------------------
# Page 3: Car Recommendation
# ---------------------------------------------------------------------------
def render_recommendation(catalog, options, pipe):
    render_top_bar("Car Recommendation")

    st.title("Car Recommendation 🔍")
    st.caption("Find matching vehicles ranked safely by estimated value for your budget and preferences.")

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            max_budget = st.number_input(
                "Maximum Budget (£ GBP)", min_value=1, max_value=200000, value=9000, step=250
            )
            brand = st.selectbox("Brand", options["brands"], index=0)
        with c2:
            avail_models = (
                options["models"] if brand == "Any" else ["Any"] + options["models_by_brand"][brand]
            )
            model = st.selectbox("Car Model", avail_models, index=0)
            fuel_type = st.selectbox("Fuel Type", options["fuel_types"], index=0)
        with c3:
            transmission = st.selectbox("Transmission", options["transmissions"], index=0)
            sort_by = st.selectbox("Sorting Method", cr.SORT_OPTIONS, index=0)
        with c4:
            top_n = st.number_input(
                "Number of Cars", min_value=1, max_value=100, value=10, step=1, format="%d"
            )
            show_valuation = st.checkbox("Show ML price estimate details", value=False)

    with st.expander("Optional Filters (Year, Mileage, Engine Size, Manual Review)"):
        o1, o2, o3, o4 = st.columns(4)
        with o1:
            use_year = st.checkbox("Filter minimum year", value=False)
            min_year = st.number_input(
                "Min Year",
                min_value=options["year_min"],
                max_value=options["year_max"],
                value=min(2015, options["year_max"]),
                step=1,
                disabled=not use_year,
            )
        with o2:
            use_mil = st.checkbox("Filter maximum mileage", value=False)
            max_mileage = st.number_input(
                "Max Mileage (miles)",
                min_value=0,
                max_value=options["mileage_max"],
                value=40000,
                step=1000,
                disabled=not use_mil,
            )
        with o3:
            use_emin = st.checkbox("Filter min engine size", value=False)
            min_eng = st.number_input(
                "Min Engine (L)",
                min_value=0.0,
                max_value=6.0,
                value=1.0,
                step=0.1,
                format="%.1f",
                disabled=not use_emin,
            )
        with o4:
            use_emax = st.checkbox("Filter max engine size", value=False)
            max_eng = st.number_input(
                "Max Engine (L)",
                min_value=0.0,
                max_value=6.0,
                value=2.0,
                step=0.1,
                format="%.1f",
                disabled=not use_emax,
            )
        show_manual = st.checkbox("Show listings requiring manual review", value=False)

    try:
        normal_df, review_df, stats = cr.recommend_cars(
            max_budget=max_budget,
            brand=brand,
            model=model,
            fuel_type=fuel_type,
            transmission=transmission,
            min_year=int(min_year) if use_year else None,
            max_mileage=int(max_mileage) if use_mil else None,
            min_engine_size=float(min_eng) if use_emin else None,
            max_engine_size=float(max_eng) if use_emax else None,
            sort_by=sort_by,
            top_n=int(top_n),
            catalog=catalog,
            ml_model=pipe,
            return_summary=True,
        )
    except ValueError as exc:
        st.error(f"Invalid filter configuration: {exc}")
        return

    # Quick summary pills
    st.markdown(
        f"""
        <div class="pill-wrap" style="margin: 12px 0 16px 0;">
            <span class="pill-gray">Total Matches: <strong>{stats['total_matches']:,}</strong></span>
            <span class="pill-blue">Normal Recommendations: <strong>{stats['normal_count']:,}</strong></span>
            <span class="pill-gray">Flagged for Review: <strong>{stats['review_count']:,}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    spec_cols = [
        "Brand",
        "Model",
        "Year",
        "Mileage",
        "Fuel Type",
        "Transmission",
        "Engine Size",
        "MPG",
        "Road Tax",
        "Listed Price",
    ]
    full_cols = spec_cols + ["Predicted Price", "Price Difference", "Price Diff (%)"]
    col_cfg = {
        "Year": st.column_config.NumberColumn("Year", format="%d"),
        "Mileage": st.column_config.NumberColumn("Mileage", format="%d mi"),
        "Engine Size": st.column_config.NumberColumn("Engine (L)", format="%.1f"),
        "MPG": st.column_config.NumberColumn("MPG", format="%.1f"),
        "Road Tax": st.column_config.NumberColumn("Road Tax", format="£%d"),
        "Listed Price": st.column_config.NumberColumn("Price (£)", format="£%d"),
        "Predicted Price": st.column_config.NumberColumn("Est. Price (£)", format="£%.2f"),
        "Price Difference": st.column_config.NumberColumn("Diff (£)", format="£%.2f"),
        "Price Diff (%)": st.column_config.NumberColumn("Diff (%)", format="%.2f%%"),
    }

    if stats["total_matches"] == 0:
        st.info("No vehicles match your selected budget and preferences. Try raising your budget or relaxing filters.")
    elif normal_df.empty:
        st.warning(
            f"0 Normal recommendations found within your criteria; {stats['review_count']:,} listing(s) were flagged "
            "for Manual Review (`|diff| >= £3,000` or `>= 25%`) and are not promoted as top picks."
        )
    else:
        st.subheader(
            f"Recommended Cars ({stats['displayed_normal']} shown of {stats['normal_count']:,} matching)"
        )
        view_df = normal_df[full_cols if show_valuation else spec_cols]
        st.dataframe(view_df, use_container_width=True, hide_index=True, column_config=col_cfg)

    if show_manual:
        st.subheader("Manual Review Listings")
        if review_df.empty:
            st.write("No matching vehicles triggered the Manual Review threshold.")
        else:
            st.warning(
                f"Showing {stats['displayed_review']} of {stats['review_count']:,} flagged listing(s) "
                "(heuristic check: |Price Difference| >= £3,000 or >= 25%)."
            )
            rev_view = review_df[full_cols if show_valuation else spec_cols]
            st.dataframe(rev_view, use_container_width=True, hide_index=True, column_config=col_cfg)

    st.caption(
        f"Based on historical UK advertised listings ({len(catalog):,} deduplicated vehicles), not live dealer inventory."
    )


# ---------------------------------------------------------------------------
# Page 4: Model Performance
# ---------------------------------------------------------------------------
def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(axis="both", linestyle="-", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)


def render_performance(eval_data, pipe, model_config):
    render_top_bar("Model Performance")

    st.title("Model Performance & Evaluation Summary 📊")
    metrics_json = eval_data["final_test_metrics"]
    tm = metrics_json["test_metrics"]

    # Configuration & Sample Pills
    st.markdown(
        f"""
        <div class="pill-wrap" style="margin-bottom: 18px;">
            <span class="pill-gray">Selected Configuration: <strong>{metrics_json['selected_configuration']}</strong></span>
            <span class="pill-gray">Untouched Test Samples: <strong>{metrics_json['test_samples']:,}</strong>
                ({metrics_json['unique_spec_groups']:,} unique spec groups)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 Main KPI Cards
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    kpi_items = [
        (c1, "Test R²", f"{tm['r2']:.4f}", "Variance explained"),
        (c2, "Test MAE", f"£{tm['mae']:,.2f}", "Mean Absolute Error"),
        (c3, "Test MedAE", f"£{tm['medae']:,.2f}", "Median Absolute Error"),
        (c4, "Test RMSE", f"£{tm['rmse']:,.2f}", "Root Mean Squared Error"),
    ]
    for col, label, val, sub in kpi_items:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Secondary Metric Pills
    st.markdown(
        f"""
        <div class="pill-wrap" style="margin: 14px 0 22px 0;">
            <span class="pill-gray">Test MAPE: <strong>{tm['mape']:.2f}%</strong></span>
            <span class="pill-gray">Within £1,000: <strong>{tm['within_1000_pct']:.2f}%</strong></span>
            <span class="pill-gray">MAE - MedAE Gap: <strong>£{tm['mae_medae_gap']:,.2f}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    test_preds = eval_data["test_predictions"]
    bm_df = eval_data["model_benchmark"].copy()
    part_df = pd.DataFrame(metrics_json["partition_comparison"])
    part_clean = part_df[part_df["R²"].notna()].copy()

    # Row 1: Actual vs Predicted & Feature Importance
    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Actual vs Predicted Test Prices</div>', unsafe_allow_html=True)
            fig1, ax1 = plt.subplots(figsize=(6, 4.0))
            ax1.scatter(
                test_preds["actual_price"],
                test_preds["predicted_price"],
                alpha=0.25,
                s=12,
                color="#3B82F6",
                edgecolors="none",
            )
            mx = max(test_preds["actual_price"].max(), test_preds["predicted_price"].max())
            ax1.plot([0, mx], [0, mx], "--", color="#EF4444", lw=1.6, label="Perfect Prediction")
            ax1.set_xlabel("Actual Price (GBP)", fontsize=9.5, color="#334155")
            ax1.set_ylabel("Predicted Price (GBP)", fontsize=9.5, color="#334155")
            ax1.xaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}"))
            ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}"))
            ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)
            _style_axis(ax1)
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Feature Importance (XGBoost Gain)</div>', unsafe_allow_html=True)
            ordered_names = model_config["numerical_columns"] + model_config["categorical_columns"]
            gains = pipe.named_steps["model"].get_booster().get_score(importance_type="gain")
            imp_df = pd.DataFrame(
                [
                    {"Feature": ordered_names[i], "Gain": gains.get(f"f{i}", 0.0)}
                    for i in range(len(ordered_names))
                ]
            ).sort_values("Gain", ascending=False)

            fig2, ax2 = plt.subplots(figsize=(6, 4.0))
            sns.barplot(data=imp_df, x="Gain", y="Feature", color="#14B8A6", ax=ax2)
            ax2.set_ylabel("")
            ax2.set_xlabel("Gain", fontsize=9.5, color="#334155")
            _style_axis(ax2)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    # Row 2: Benchmark Comparison & Partition MAE Comparison Chart
    col_b1, col_b2 = st.columns(2, gap="medium")
    with col_b1:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-title">Benchmark Comparison (Validation MAE)</div>',
                unsafe_allow_html=True,
            )
            bm_sorted = bm_df.sort_values("Validation MAE", ascending=True)
            colors = [
                "#2563EB" if i == 0 else "#94A3B8" for i in range(len(bm_sorted))
            ]
            fig3, ax3 = plt.subplots(figsize=(6, 4.0))
            bars = ax3.barh(bm_sorted["Model"], bm_sorted["Validation MAE"], color=colors, height=0.6)
            ax3.invert_yaxis()
            ax3.set_xlabel("Validation MAE (GBP)", fontsize=9.5, color="#334155")
            ax3.xaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}"))
            for bar in bars:
                w = bar.get_width()
                ax3.text(
                    w + (bm_sorted["Validation MAE"].max() * 0.015),
                    bar.get_y() + bar.get_height() / 2,
                    f"£{w:,.0f}",
                    va="center",
                    fontsize=8.5,
                    color="#334155",
                    fontweight="600",
                )
            ax3.set_xlim(0, bm_sorted["Validation MAE"].max() * 1.18)
            _style_axis(ax3)
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

    with col_b2:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-title">Training vs CV vs Validation vs Test MAE</div>',
                unsafe_allow_html=True,
            )
            fig4, ax4 = plt.subplots(figsize=(6, 4.0))
            sns.barplot(data=part_clean, x="Partition", y="MAE (£)", color="#3B82F6", ax=ax4)
            ax4.set_ylabel("MAE (GBP)", fontsize=9.5, color="#334155")
            ax4.set_xlabel("")
            ax4.tick_params(axis="x", rotation=12)
            ax4.yaxis.set_major_formatter(mtick.StrMethodFormatter("£{x:,.0f}"))
            _style_axis(ax4)
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)

    # Row 3: Full-Width Partition Metrics Summary
    with st.container(border=True):
        st.markdown('<div class="chart-title">Partition Metrics Summary</div>', unsafe_allow_html=True)
        st.dataframe(part_clean.round(4), use_container_width=True, hide_index=True)
        st.caption(
            f"All metrics reflect all {metrics_json['test_samples']:,} untouched Test vehicles without removing difficult or extreme-error cases."
        )


# ---------------------------------------------------------------------------
# Main App Router
# ---------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        pipe, model_config = get_cached_model()
        train_ref = get_cached_training_reference()
        catalog, options = get_cached_catalog()
        eval_data = get_cached_evaluation()
    except FileNotFoundError as exc:
        st.error(f"Startup Error — Missing required project file: {exc}")
        st.info("Ensure the `data/`, `models/`, and `results/` folders exist relative to `app.py`.")
        st.stop()

    pages = ["Home", "Car Price Prediction", "Car Recommendation", "Model Performance"]
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Home"

    st.sidebar.markdown("## AutoWorth AI 🚗")
    st.sidebar.caption("UK Used Car Valuation & Recommender")
    selected = st.sidebar.radio("Navigation", pages, key="current_page")

    st.sidebar.markdown(
        f"""
        <div class="sidebar-footer">
            <strong>Powered by XGBoost Pipeline</strong>
            <div class="sidebar-footer-sub">v1.2.0 | Streamlit {st.__version__}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if selected == "Home":
        render_home(catalog, options)
    elif selected == "Car Price Prediction":
        render_prediction(train_ref, pipe, eval_data=eval_data)
    elif selected == "Car Recommendation":
        render_recommendation(catalog, options, pipe)
    else:
        render_performance(eval_data, pipe, model_config)


if __name__ == "__main__":
    main()
