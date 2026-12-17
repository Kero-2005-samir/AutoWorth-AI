"""AutoWorth AI — Streamlit Web Application.

Provides four pages backed by the frozen XGBoost regression pipeline and shared
prediction/recommendation logic in car_recommendation.py without retraining.
"""

import matplotlib.pyplot as plt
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


def render_home(catalog, options, eval_data):
    st.title("AutoWorth AI — Intelligent Used Car Valuation & Recommender")
    st.markdown(
        "An end-to-end machine learning system for predicting historical **UK used car listing prices (GBP)** "
        "and surfacing safe, budget-aware vehicle recommendations."
    )

    test_m = eval_data["final_test_metrics"]["test_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Catalog Listings", f"{len(catalog):,}")
    c2.metric("Supported Brands", f"{len(options['raw_brands'])}")
    c3.metric("Supported Models", f"{len(options['raw_models'])}")
    c4.metric("Test R² / MAE", f"{test_m['r2']:.4f} | £{test_m['mae']:,.0f}")

    st.subheader("Supported Brands & Data Scope")
    st.info(
        f"**Brands ({len(options['raw_brands'])}):** {', '.join(options['raw_brands'])}  \n"
        f"**Years:** {options['year_min']}–{options['year_max']} | "
        f"**Price Range:** £{options['price_min']:,}–£{options['price_max']:,} (GBP)"
    )

    st.subheader("Main Application Features")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            "**1. Car Price Prediction**  \n"
            "Estimate historical GBP listing value from 9 vehicle attributes using our frozen `XGBoost` pipeline "
            "with dynamic Training-range validation and native `NaN` support."
        )
        st.button("Open Car Price Prediction", on_click=navigate_to, args=("Car Price Prediction",), type="primary")
    with f2:
        st.markdown(
            "**2. Car Recommendation**  \n"
            f"Filter `{len(catalog):,}` deduplicated listings by budget & specs, rank by value, and guard against unusual pricing "
            "with `Normal` / `Manual Review` separation."
        )
        st.button("Open Car Recommendation", on_click=navigate_to, args=("Car Recommendation",), type="primary")
    with f3:
        st.markdown(
            "**3. Model Performance**  \n"
            "Inspect untouched Test Set metrics, `Train | CV | Validation | Test` comparisons, model benchmarks, "
            "and feature importance."
        )
        st.button("Open Model Performance", on_click=navigate_to, args=("Model Performance",))


def render_prediction(train_ref, pipe):
    st.title("Car Price Prediction")
    st.markdown(
        "Enter the vehicle's nine specifications below to compute a historical listing estimate using the "
        "**frozen XGBoost Regressor (`T03 + Raw Price Target, Native NaN`)**."
    )
    st.caption(
        f"**Training Set Reference Ranges:** Year `{train_ref['year_min']}–{train_ref['year_max']}` | "
        f"Mileage `{train_ref['mileage_min']:,}–{train_ref['mileage_max']:,} miles` | "
        f"Road Tax `£{train_ref['tax_min']:,}–£{train_ref['tax_max']:,}` | "
        f"MPG `{train_ref['mpg_min']:.1f}–{train_ref['mpg_max']:.1f}` | "
        f"Known Engine Size `{train_ref['engine_min']:.1f}–{train_ref['engine_max']:.1f}L`"
    )

    col1, col2, col3 = st.columns(3)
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
    with col2:
        transmission = st.selectbox("Transmission", train_ref["raw_transmissions"])
        mileage = st.number_input(
            "Mileage (miles)",
            min_value=1,
            max_value=1000000,
            value=20000,
            step=500,
            format="%d",
        )
        fuel_type = st.selectbox("Fuel Type", train_ref["raw_fuel_types"])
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
        unknown_eng = st.checkbox("Unknown Engine Size (send NaN for native XGBoost handling)", value=False)
        engine_input = st.number_input(
            "Engine Size (Litres, L)",
            min_value=0.0,
            max_value=10.0,
            value=1.2,
            step=0.1,
            format="%.1f",
            disabled=unknown_eng,
        )

    st.caption(
        "Note: For non-electric vehicles (including Hybrid), an entered engine size of `0.0L` is automatically "
        "treated as unknown (`NaN`) rather than a valid combustion displacement. Fully Electric vehicles retain `0.0L`."
    )

    if st.button("Predict Price", type="primary"):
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
            for warn in details["warnings"]:
                st.warning(warn)

            st.success("Prediction generated successfully.")
            st.metric("Estimated Car Price", f"£{est_price:,.0f}", help=f"Unrounded estimate: £{est_price:,.2f}")
            st.caption(
                "This predicted price is an estimate based on historical UK advertised vehicle prices, "
                "not a guaranteed current market valuation or transaction price."
            )
        except ValueError as exc:
            st.error(f"Input Validation Error: {exc}")


def render_recommendation(catalog, options, pipe):
    st.title("Car Recommendation System")
    st.markdown(
        "Combine **content filtering** with **XGBoost price estimation** across historical listings. "
        "**`Normal`** matches appear first; listings where `|Price Difference| >= £3,000` or `|Price Diff (%)| >= 25%` "
        "are flagged as **`Manual Review`** (a heuristic safeguard, not a statistical confidence interval)."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_budget = st.number_input("Maximum Budget (£ GBP)", min_value=1, max_value=200000, value=9000, step=250)
        brand = st.selectbox("Brand", options["brands"], index=0)
    with c2:
        avail_models = options["models"] if brand == "Any" else ["Any"] + options["models_by_brand"][brand]
        model = st.selectbox("Car Model", avail_models, index=0)
        fuel_type = st.selectbox("Fuel Type", options["fuel_types"], index=0)
    with c3:
        transmission = st.selectbox("Transmission", options["transmissions"], index=0)
        sort_by = st.selectbox("Sorting Method", cr.SORT_OPTIONS, index=0)
    with c4:
        top_n = st.number_input("Number of Recommendations", min_value=1, max_value=100, value=10, step=1, format="%d")
        show_manual = st.checkbox("Show listings requiring manual review", value=False)

    with st.expander("Optional Technical Filters (Year, Mileage, Engine Size)"):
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
            max_mileage = st.number_input("Max Mileage (miles)", min_value=0, max_value=options["mileage_max"], value=40000, step=1000, disabled=not use_mil)
        with o3:
            use_emin = st.checkbox("Filter min engine size", value=False)
            min_eng = st.number_input("Min Engine (L)", min_value=0.0, max_value=6.0, value=1.0, step=0.1, format="%.1f", disabled=not use_emin)
        with o4:
            use_emax = st.checkbox("Filter max engine size", value=False)
            max_eng = st.number_input("Max Engine (L)", min_value=0.0, max_value=6.0, value=2.0, step=0.1, format="%.1f", disabled=not use_emax)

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

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Matching Cars", f"{stats['total_matches']:,}")
    m2.metric("Normal Listings", f"{stats['normal_count']:,}")
    m3.metric("Manual Review Flagged", f"{stats['review_count']:,}")
    m4.metric("Displayed Top Normal", f"{stats['displayed_normal']}")

    if stats["total_matches"] == 0:
        st.info("No vehicles match your selected budget and preferences. Try raising your budget or relaxing filters.")
    elif normal_df.empty:
        st.warning(
            f"0 Normal recommendations found within your criteria; {stats['review_count']:,} listing(s) were flagged "
            "for Manual Review (`|diff| >= £3,000` or `>= 25%`) and are not promoted as top picks."
        )
    else:
        st.subheader(f"Top {stats['displayed_normal']} Normal Recommendations (of {stats['normal_count']:,} matching Normal cars)")
        st.dataframe(normal_df, use_container_width=True, hide_index=True)

    if show_manual:
        st.subheader("Separate Manual Review Listings")
        if review_df.empty:
            st.write("No matching vehicles triggered the Manual Review threshold.")
        else:
            st.warning(
                f"Showing {stats['displayed_review']} of {stats['review_count']:,} flagged listing(s). "
                "Positive price difference indicates listed price is below the model estimate—not a guaranteed bargain or quality check."
            )
            st.dataframe(review_df, use_container_width=True, hide_index=True)

    st.caption(
        f"All listings come from historical UK advertised records ({len(catalog):,} deduplicated vehicles), not live dealer inventory."
    )


def render_performance(eval_data, pipe, model_config):
    st.title("Model Performance & Evaluation Summary")
    metrics_json = eval_data["final_test_metrics"]
    tm = metrics_json["test_metrics"]

    st.markdown(
        f"**Selected Configuration:** `{metrics_json['selected_configuration']}` | "
        f"**Untouched Test Samples:** `{metrics_json['test_samples']:,}` (`{metrics_json['unique_spec_groups']:,}` unique vehicle spec groups)"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test R²", f"{tm['r2']:.6f}")
    c2.metric("Test MAE", f"£{tm['mae']:,.2f}")
    c3.metric("Test MedAE", f"£{tm['medae']:,.2f}")
    c4.metric("Test RMSE", f"£{tm['rmse']:,.2f}")

    c5, c6, c7, _ = st.columns(4)
    c5.metric("Test MAPE", f"{tm['mape']:.2f}%")
    c6.metric("MAE - MedAE Gap", f"£{tm['mae_medae_gap']:,.2f}")
    c7.metric("Within £1,000", f"{tm['within_1000_pct']:.2f}%")

    test_preds = eval_data["test_predictions"]
    bm_df = eval_data["model_benchmark"]
    part_df = pd.DataFrame(metrics_json["partition_comparison"])
    part_clean = part_df[part_df["R²"].notna()].copy()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Actual vs Predicted Test Prices")
        fig1, ax1 = plt.subplots(figsize=(6, 4.2))
        ax1.scatter(test_preds["actual_price"], test_preds["predicted_price"], alpha=0.2, s=8, color="steelblue")
        mx = max(test_preds["actual_price"].max(), test_preds["predicted_price"].max())
        ax1.plot([0, mx], [0, mx], "r--", lw=1.4, label="Perfect Prediction")
        ax1.set_xlabel("Actual Price (GBP)")
        ax1.set_ylabel("Predicted Price (GBP)")
        ax1.legend()
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_right:
        st.subheader("Feature Importance (XGBoost Gain)")
        ordered_names = model_config["numerical_columns"] + model_config["categorical_columns"]
        gains = pipe.named_steps["model"].get_booster().get_score(importance_type="gain")
        imp_df = pd.DataFrame(
            [{"Feature": ordered_names[i], "Gain": gains.get(f"f{i}", 0.0)} for i in range(len(ordered_names))]
        ).sort_values("Gain", ascending=False)
        fig2, ax2 = plt.subplots(figsize=(6, 4.2))
        sns.barplot(data=imp_df, x="Gain", y="Feature", color="teal", ax=ax2)
        ax2.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.subheader("Benchmark Comparison (Validation MAE)")
        fig3, ax3 = plt.subplots(figsize=(6, 4.2))
        sns.barplot(data=bm_df, x="Validation MAE", y="Model", color="steelblue", ax=ax3)
        ax3.set_xlabel("Validation MAE (GBP)")
        ax3.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    with col_b2:
        st.subheader("Training vs CV vs Validation vs Test MAE")
        fig4, ax4 = plt.subplots(figsize=(6, 4.2))
        sns.barplot(data=part_clean, x="Partition", y="MAE (£)", color="slateblue", ax=ax4)
        ax4.set_ylabel("MAE (GBP)")
        ax4.set_xlabel("")
        ax4.tick_params(axis="x", rotation=15)
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

    st.subheader("Partition Metrics Summary")
    st.dataframe(part_clean.round(4), use_container_width=True, hide_index=True)
    st.caption(
        f"All metrics reflect all {metrics_json['test_samples']:,} untouched Test vehicles without removing difficult or extreme-error cases."
    )


def main():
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

    st.sidebar.title("AutoWorth AI")
    st.sidebar.caption("UK Used Car Valuation & Recommender")
    selected = st.sidebar.radio("Navigation", pages, key="current_page")

    if selected == "Home":
        render_home(catalog, options, eval_data)
    elif selected == "Car Price Prediction":
        render_prediction(train_ref, pipe)
    elif selected == "Car Recommendation":
        render_recommendation(catalog, options, pipe)
    else:
        render_performance(eval_data, pipe, model_config)


if __name__ == "__main__":
    main()
