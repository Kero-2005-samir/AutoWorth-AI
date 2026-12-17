"""Shared car price prediction and recommendation helpers for AutoWorth AI.

Used identically by notebooks/06_car_recommendation.ipynb and app.py so that
input validation, out-of-distribution warnings, filtering, Manual Review
safeguards, and sorting stay consistent across notebooks and Streamlit.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_BASE_DIR = Path(__file__).resolve().parent

FEATURES = [
    "brand",
    "model",
    "year",
    "transmission",
    "mileage",
    "fuelType",
    "tax",
    "mpg",
    "engineSize",
]

SORT_OPTIONS = [
    "Best Estimated Value",
    "Lowest Listed Price",
    "Lowest Mileage",
    "Newest Vehicles",
    "Closest to Budget",
]

DISPLAY_COLUMNS = [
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
    "Predicted Price",
    "Price Difference",
    "Price Diff (%)",
    "Review Flag",
]

EXTREME_MPG_LOW = 15.0
EXTREME_MPG_HIGH = 150.0
MANUAL_REVIEW_DIFF_GBP = 3000.0
MANUAL_REVIEW_PCT = 25.0


def resolve_base_dir(base_dir=None):
    """Return project root Path using portable relative lookup."""
    if base_dir is not None:
        return Path(base_dir)
    if (DEFAULT_BASE_DIR / "data").exists() and (DEFAULT_BASE_DIR / "models").exists():
        return DEFAULT_BASE_DIR
    return Path("..") if Path("../data").exists() else Path(".")


def load_training_data(base_dir=None):
    """Load the cleaned Training split used as reference for ranges and categories."""
    base = resolve_base_dir(base_dir)
    path = base / "data/train_cleaned.csv"
    if not path.exists():
        raise FileNotFoundError(f"Required Training dataset not found: {path}")
    return pd.read_csv(path)


def load_catalog(base_dir=None):
    """Load and combine cleaned splits into the read-only recommendation catalog."""
    base = resolve_base_dir(base_dir)
    parts = ["train_cleaned.csv", "validation_cleaned.csv", "test_cleaned.csv"]
    frames = []
    for name in parts:
        path = base / "data" / name
        if not path.exists():
            raise FileNotFoundError(f"Required dataset file not found: {path}")
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def load_model_and_config(base_dir=None):
    """Load frozen XGBoost pipeline and its saved JSON configuration."""
    base = resolve_base_dir(base_dir)
    model_path = base / "models/xgboost_pipeline.joblib"
    cfg_path = base / "models/model_config.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model artifact not found: {model_path}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Model configuration file not found: {cfg_path}")
    pipe = joblib.load(model_path)
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    return pipe, config


def load_evaluation_artifacts(base_dir=None):
    """Load saved evaluation metrics, test predictions, and benchmark tables."""
    base = resolve_base_dir(base_dir)
    req_files = {
        "final_test_metrics": base / "results/final_test_metrics.json",
        "test_predictions": base / "results/test_predictions.csv",
        "model_benchmark": base / "results/model_benchmark.csv",
        "training_results": base / "results/training_results.csv",
    }
    for key, path in req_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Required evaluation artifact ({key}) not found: {path}")

    return {
        "final_test_metrics": json.loads(req_files["final_test_metrics"].read_text(encoding="utf-8")),
        "test_predictions": pd.read_csv(req_files["test_predictions"]),
        "model_benchmark": pd.read_csv(req_files["model_benchmark"]),
        "training_results": pd.read_csv(req_files["training_results"]),
    }


def get_filter_options(ref_df):
    """Dynamically calculate supported categories, brand-model links, and observed numeric ranges."""
    brands = sorted(ref_df["brand"].dropna().astype(str).unique().tolist())
    models = sorted(ref_df["model"].dropna().astype(str).unique().tolist())
    fuels = sorted(ref_df["fuelType"].dropna().astype(str).unique().tolist())
    transmissions = sorted(ref_df["transmission"].dropna().astype(str).unique().tolist())
    models_by_brand = {
        b: sorted(ref_df.loc[ref_df["brand"] == b, "model"].dropna().astype(str).unique().tolist())
        for b in brands
    }
    eng_non_null = ref_df["engineSize"].dropna()
    observed_model_fuel = set(zip(ref_df["brand"], ref_df["model"], ref_df["fuelType"]))
    observed_model_trans = set(zip(ref_df["brand"], ref_df["model"], ref_df["transmission"]))
    observed_full_cat = set(zip(ref_df["brand"], ref_df["model"], ref_df["transmission"], ref_df["fuelType"]))
    default_spec_by_model = {}
    for (b_name, m_name), grp in ref_df.groupby(["brand", "model"]):
        default_spec_by_model[(str(b_name), str(m_name))] = {
            "transmission": str(grp["transmission"].mode().iloc[0]),
            "fuelType": str(grp["fuelType"].mode().iloc[0]),
        }

    return {
        "brands": ["Any"] + brands,
        "models": ["Any"] + models,
        "fuel_types": ["Any"] + fuels,
        "transmissions": ["Any"] + transmissions,
        "raw_brands": brands,
        "raw_models": models,
        "raw_fuel_types": fuels,
        "raw_transmissions": transmissions,
        "models_by_brand": models_by_brand,
        "default_spec_by_model": default_spec_by_model,
        "observed_model_fuel": observed_model_fuel,
        "observed_model_trans": observed_model_trans,
        "observed_full_cat": observed_full_cat,
        "year_min": int(ref_df["year"].min()),
        "year_max": int(ref_df["year"].max()),
        "mileage_min": int(ref_df["mileage"].min()),
        "mileage_max": int(ref_df["mileage"].max()),
        "tax_min": int(ref_df["tax"].min()),
        "tax_max": int(ref_df["tax"].max()),
        "mpg_min": float(ref_df["mpg"].min()),
        "mpg_max": float(ref_df["mpg"].max()),
        "engine_min": float(eng_non_null.min()),
        "engine_max": float(eng_non_null.max()),
        "price_min": int(ref_df["price"].min()),
        "price_max": int(ref_df["price"].max()),
    }


def load_training_reference(base_dir=None):
    """Convenience loader computing reference ranges and categories from train_cleaned.csv."""
    return get_filter_options(load_training_data(base_dir))


def _check_real_number(val, name):
    """Strictly require a finite real int/float, rejecting bool, str, complex, NaN, and inf."""
    if isinstance(val, (bool, np.bool_, complex, str)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {type(val).__name__}.")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite (cannot be NaN or infinity).")
    return num


def _check_whole_year(val, year_min, year_max, name="year"):
    """Validate that manufacturing year is a finite whole integer within Training bounds."""
    num = _check_real_number(val, name)
    if num != int(num):
        raise ValueError(f"{name} must be a whole integer year (no decimals).")
    yr = int(num)
    if not (int(year_min) <= yr <= int(year_max)):
        raise ValueError(
            f"{name} {yr} is outside the supported Training dataset range ({int(year_min)}–{int(year_max)})."
        )
    return yr


def classify_price_gap(predicted_price, listed_price):
    """Classify listings using unrounded absolute difference >= £3,000 or >= 25%.

    These thresholds are heuristic safeguards rather than statistical confidence
    intervals. Values are rounded only when constructing display tables.
    """
    pred_arr = np.asarray(predicted_price, dtype=np.float64)
    list_arr = np.asarray(listed_price, dtype=np.float64)
    raw_diff = pred_arr - list_arr
    raw_pct = np.where(list_arr > 0.0, (raw_diff / list_arr) * 100.0, np.nan)
    is_review = (np.abs(raw_diff) >= MANUAL_REVIEW_DIFF_GBP) | (np.abs(raw_pct) >= MANUAL_REVIEW_PCT)
    flags = np.where(is_review, "Manual Review", "Normal")
    return raw_diff, raw_pct, flags


def validate_prediction_inputs(
    brand,
    model,
    year,
    transmission,
    mileage,
    fuel_type,
    tax,
    mpg,
    engine_size=None,
    options=None,
    return_details=False,
):
    """Validate single-vehicle features dynamically against Training ranges and return warnings/notices.

    - Rejects invalid physical values (mileage <= 0, tax < 0, mpg <= 0, negative engine size),
      unsupported/incompatible brand-model categories, fractional/out-of-range years, NaN/inf in
      required numeric fields, booleans, strings, and complex numbers.
    - Converts invalid non-electric (including Hybrid) engineSize == 0.0 to NaN and notifies caller.
    - Preserves valid zero engineSize for fully Electric vehicles and legitimate zero road tax.
    - Emits out-of-distribution, extreme MPG, and unseen-combination warnings without capping inputs.
    """
    if options is None:
        options = load_training_reference()

    for field_name, val in [
        ("brand", brand),
        ("model", model),
        ("transmission", transmission),
        ("fuel_type", fuel_type),
    ]:
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")

    brand_c, model_c, trans_c, fuel_c = brand.strip(), model.strip(), transmission.strip(), fuel_type.strip()
    if brand_c not in options["raw_brands"]:
        raise ValueError(f"Unsupported brand '{brand_c}'. Supported brands: {options['raw_brands']}.")
    if model_c not in options["raw_models"]:
        raise ValueError(f"Unsupported model '{model_c}'.")
    if model_c not in options["models_by_brand"].get(brand_c, []):
        raise ValueError(f"Incompatible combination: model '{model_c}' does not belong to brand '{brand_c}'.")
    if trans_c not in options["raw_transmissions"]:
        raise ValueError(f"Unsupported transmission '{trans_c}'.")
    if fuel_c not in options["raw_fuel_types"]:
        raise ValueError(f"Unsupported fuelType '{fuel_c}'.")

    yr = _check_whole_year(year, options["year_min"], options["year_max"], "year")

    mil = _check_real_number(mileage, "mileage")
    if mil <= 0:
        raise ValueError("Mileage must be greater than zero (mileage > 0 miles).")

    tx = _check_real_number(tax, "tax")
    if tx < 0:
        raise ValueError("Road tax cannot be negative (must be >= £0).")

    mp = _check_real_number(mpg, "mpg")
    if mp <= 0:
        raise ValueError("MPG must be greater than zero (mpg > 0).")

    notices = []
    warnings = []
    ood_fields = []

    if engine_size is None:
        eng = np.nan
        notices.append("Unknown engine size represented as NaN for native XGBoost missing-value handling.")
    elif isinstance(engine_size, (bool, np.bool_, complex, str)) or not isinstance(
        engine_size, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"engine_size must be None, NaN, or a real number, got {type(engine_size).__name__}.")
    elif math.isnan(float(engine_size)):
        eng = np.nan
        notices.append("Unknown engine size represented as NaN for native XGBoost missing-value handling.")
    else:
        eng = _check_real_number(engine_size, "engine_size")
        if eng < 0:
            raise ValueError("Engine size cannot be negative.")
        if eng == 0.0:
            if fuel_c == "Electric":
                notices.append("Zero engine size (0.0L) preserved for Electric vehicle.")
            else:
                eng = np.nan
                notices.append(
                    f"Zero engine size entered for non-electric vehicle ('{fuel_c}'); "
                    "converted to unknown engine size (NaN) before prediction."
                )

    # Check numerical ranges observed during Training (no automatic capping)
    if mil < options["mileage_min"] or mil > options["mileage_max"]:
        ood_fields.append(f"Mileage ({mil:,.0f} miles; Training range: {options['mileage_min']:,}–{options['mileage_max']:,} miles)")
    if tx < options["tax_min"] or tx > options["tax_max"]:
        ood_fields.append(f"Road Tax (£{tx:,.0f}; Training range: £{options['tax_min']:,}–£{options['tax_max']:,})")
    if mp < EXTREME_MPG_LOW or mp > EXTREME_MPG_HIGH:
        warnings.append(
            f"Unusual MPG ({mp:.1f}) falls outside standard 15–150 MPG bounds (allowed for rare variants/hybrids)."
        )
    if mp < options["mpg_min"] or mp > options["mpg_max"]:
        ood_fields.append(f"MPG ({mp:.1f}; Training range: {options['mpg_min']:.1f}–{options['mpg_max']:.1f})")
    if not math.isnan(eng) and (eng < options["engine_min"] or eng > options["engine_max"]):
        ood_fields.append(f"Engine Size ({eng:.1f}L; Training range: {options['engine_min']:.1f}–{options['engine_max']:.1f}L)")

    if ood_fields:
        warnings.append(
            "Some vehicle specifications are outside the ranges observed during model training "
            "[" + "; ".join(ood_fields) + "]. The estimated price may be less reliable."
        )

    if (brand_c, model_c, trans_c, fuel_c) not in options.get("observed_full_cat", set()):
        warnings.append(
            f"Combination ({brand_c} {model_c}, {trans_c}, {fuel_c}) was not observed together in the "
            "Training dataset. It is still permitted, though the estimate may be less reliable."
        )

    features_dict = {
        "brand": brand_c,
        "model": model_c,
        "year": yr,
        "transmission": trans_c,
        "mileage": mil,
        "fuelType": fuel_c,
        "tax": tx,
        "mpg": mp,
        "engineSize": eng,
    }
    if return_details:
        return features_dict, {"warnings": warnings, "notices": notices}
    return features_dict


def predict_car_price(features_dict, ml_model):
    """Predict vehicle price in GBP from validated 9 features and verify valid finite > 0 output."""
    row_df = pd.DataFrame([features_dict], columns=FEATURES)
    raw = np.asarray(ml_model.predict(row_df), dtype=np.float64)
    if raw.size != 1 or not math.isfinite(float(raw[0])) or float(raw[0]) <= 0.0:
        raise ValueError("Model returned an invalid non-finite or non-positive price prediction.")
    return float(raw[0])


def validate_inputs(
    max_budget,
    brand="Any",
    model="Any",
    fuel_type="Any",
    transmission="Any",
    min_year=None,
    max_mileage=None,
    min_engine_size=None,
    max_engine_size=None,
    sort_by="Best Estimated Value",
    top_n=10,
    options=None,
):
    """Strictly validate recommendation filter inputs for notebook and Streamlit usage."""
    if options is None:
        options = load_training_reference()

    budget = _check_real_number(max_budget, "max_budget")
    if budget <= 0:
        raise ValueError("max_budget must be positive (> 0 GBP).")

    if isinstance(top_n, (bool, np.bool_, complex, str)) or not isinstance(top_n, (int, np.integer)):
        raise ValueError("top_n must be a positive integer (>= 1).")
    if int(top_n) < 1:
        raise ValueError("top_n must be at least 1.")

    if sort_by not in SORT_OPTIONS:
        raise ValueError(f"sort_by must be one of {SORT_OPTIONS}.")

    for name, val in [("brand", brand), ("model", model), ("fuel_type", fuel_type), ("transmission", transmission)]:
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Invalid {name}='{val}'.")

    checks = [
        ("brand", brand, options["brands"]),
        ("model", model, options["models"]),
        ("fuel_type", fuel_type, options["fuel_types"]),
        ("transmission", transmission, options["transmissions"]),
    ]
    for name, val, allowed in checks:
        if val not in allowed:
            raise ValueError(f"Invalid {name}='{val}'.")
    if brand != "Any" and model != "Any" and model not in options["models_by_brand"].get(brand, []):
        raise ValueError(f"Incompatible combination: model '{model}' does not belong to brand '{brand}'.")

    if min_year is not None:
        _check_whole_year(min_year, options["year_min"], options["year_max"], "min_year")
    if max_mileage is not None and _check_real_number(max_mileage, "max_mileage") < 0:
        raise ValueError("max_mileage cannot be negative.")

    lo_eng = _check_real_number(min_engine_size, "min_engine_size") if min_engine_size is not None else None
    hi_eng = _check_real_number(max_engine_size, "max_engine_size") if max_engine_size is not None else None
    if lo_eng is not None and lo_eng < 0:
        raise ValueError("min_engine_size cannot be negative.")
    if hi_eng is not None and hi_eng < 0:
        raise ValueError("max_engine_size cannot be negative.")
    if lo_eng is not None and hi_eng is not None and lo_eng > hi_eng:
        raise ValueError("min_engine_size cannot exceed max_engine_size.")


def _empty_result():
    return pd.DataFrame(columns=DISPLAY_COLUMNS)


def recommend_cars(
    max_budget,
    brand="Any",
    model="Any",
    fuel_type="Any",
    transmission="Any",
    min_year=None,
    max_mileage=None,
    min_engine_size=None,
    max_engine_size=None,
    sort_by="Best Estimated Value",
    top_n=10,
    catalog=None,
    ml_model=None,
    return_review=False,
    return_summary=False,
):
    """Filter vehicles, predict fair prices, apply Normal-first ranking, and format results."""
    if catalog is None:
        catalog = load_catalog()
    if ml_model is None:
        ml_model, _ = load_model_and_config()

    options = get_filter_options(catalog)
    validate_inputs(
        max_budget=max_budget,
        brand=brand,
        model=model,
        fuel_type=fuel_type,
        transmission=transmission,
        min_year=min_year,
        max_mileage=max_mileage,
        min_engine_size=min_engine_size,
        max_engine_size=max_engine_size,
        sort_by=sort_by,
        top_n=top_n,
        options=options,
    )
    top_n = int(top_n)
    budget = float(max_budget)

    mask = catalog["price"] <= budget
    if brand != "Any":
        mask &= catalog["brand"] == brand
    if model != "Any":
        mask &= catalog["model"] == model
    if fuel_type != "Any":
        mask &= catalog["fuelType"] == fuel_type
    if transmission != "Any":
        mask &= catalog["transmission"] == transmission
    if min_year is not None:
        mask &= catalog["year"] >= int(min_year)
    if max_mileage is not None:
        mask &= catalog["mileage"] <= float(max_mileage)
    if min_engine_size is not None:
        mask &= catalog["engineSize"].notna() & (catalog["engineSize"] >= float(min_engine_size))
    if max_engine_size is not None:
        mask &= catalog["engineSize"].notna() & (catalog["engineSize"] <= float(max_engine_size))

    matches = catalog.loc[mask].copy()
    if matches.empty:
        summary = {
            "total_matches": 0,
            "normal_count": 0,
            "review_count": 0,
            "displayed_normal": 0,
            "displayed_review": 0,
        }
        if return_summary:
            return _empty_result(), _empty_result(), summary
        return (_empty_result(), _empty_result()) if return_review else _empty_result()

    preds = np.asarray(ml_model.predict(matches[FEATURES]), dtype=np.float64)
    if not (np.all(np.isfinite(preds)) and np.all(preds > 0)):
        raise ValueError("Model produced invalid non-finite or non-positive predictions.")

    raw_diff, raw_pct, flags = classify_price_gap(preds, matches["price"].to_numpy(dtype=np.float64))
    matches["_raw_pred"] = preds
    matches["_raw_diff"] = raw_diff
    matches["_raw_pct"] = raw_pct
    matches["_budget_gap"] = np.abs(budget - matches["price"].to_numpy(dtype=np.float64))
    matches["Review Flag"] = flags

    sort_map = {
        "Best Estimated Value": (["_raw_diff", "price", "mileage"], [False, True, True]),
        "Lowest Listed Price": (["price", "mileage"], [True, True]),
        "Lowest Mileage": (["mileage", "price"], [True, True]),
        "Newest Vehicles": (["year", "price"], [False, True]),
        "Closest to Budget": (["_budget_gap", "_raw_diff"], [True, False]),
    }
    by_cols, asc = sort_map[sort_by]

    normal_sorted = matches[matches["Review Flag"] == "Normal"].sort_values(by_cols, ascending=asc)
    review_sorted = matches[matches["Review Flag"] == "Manual Review"].sort_values(by_cols, ascending=asc)

    def _format_display(frame):
        out = frame.head(top_n).copy()
        out["Predicted Price"] = np.round(out["_raw_pred"], 2)
        out["Price Difference"] = np.round(out["_raw_diff"], 2)
        out["Price Diff (%)"] = np.round(out["_raw_pct"], 2)
        out = out.rename(
            columns={
                "brand": "Brand",
                "model": "Model",
                "year": "Year",
                "mileage": "Mileage",
                "fuelType": "Fuel Type",
                "transmission": "Transmission",
                "engineSize": "Engine Size",
                "mpg": "MPG",
                "tax": "Road Tax",
                "price": "Listed Price",
            }
        )
        return out[DISPLAY_COLUMNS].reset_index(drop=True)

    normal_df = _format_display(normal_sorted)
    review_df = _format_display(review_sorted)
    summary = {
        "total_matches": len(matches),
        "normal_count": len(normal_sorted),
        "review_count": len(review_sorted),
        "displayed_normal": len(normal_df),
        "displayed_review": len(review_df),
    }

    if return_summary:
        return normal_df, review_df, summary
    return (normal_df, review_df) if return_review else normal_df
