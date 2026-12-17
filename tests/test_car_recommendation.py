"""Unit and integration tests for AutoWorth AI validation, prediction, and recommendation."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import car_recommendation as cr


@pytest.fixture(scope="module")
def app_resources():
    train_ref = cr.load_training_reference()
    catalog = cr.load_catalog()
    pipe, cfg = cr.load_model_and_config()
    return train_ref, catalog, pipe, cfg


def test_dynamic_training_ranges(app_resources):
    train_ref, _, _, _ = app_resources
    assert train_ref["year_min"] == 1997
    assert train_ref["year_max"] == 2020
    assert train_ref["mileage_min"] > 0
    assert train_ref["tax_min"] == 0
    assert train_ref["mpg_min"] > 0
    assert train_ref["engine_min"] > 0


def test_valid_predictions_and_year_boundaries(app_resources):
    train_ref, _, pipe, _ = app_resources

    # Minimum and maximum supported manufacturing years + valid zero road tax
    for yr in [train_ref["year_min"], 2018, train_ref["year_max"]]:
        feats, details = cr.validate_prediction_inputs(
            brand="Ford", model="Fiesta", year=yr, transmission="Manual",
            mileage=25000, fuel_type="Petrol", tax=0, mpg=55.0, engine_size=1.0,
            options=train_ref, return_details=True,
        )
        pred = cr.predict_car_price(feats, pipe)
        assert math.isfinite(pred) and pred > 0
        assert details["warnings"] == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"year": 1996},
        {"year": 2021},
        {"year": 2025},
        {"year": 2018.5},
        {"year": True},
        {"year": 2018 + 0j},
        {"year": float("nan")},
        {"year": float("inf")},
        {"mileage": -100},
        {"mileage": 0},
        {"mileage": True},
        {"mileage": "15000"},
        {"mileage": 15000 + 2j},
        {"mileage": float("nan")},
        {"mileage": float("inf")},
        {"tax": -10},
        {"tax": True},
        {"tax": 145 + 1j},
        {"tax": float("nan")},
        {"tax": float("-inf")},
        {"mpg": -5.0},
        {"mpg": 0.0},
        {"mpg": False},
        {"mpg": 55.0 + 1j},
        {"mpg": float("nan")},
        {"mpg": float("inf")},
        {"engine_size": -1.2},
        {"engine_size": True},
        {"engine_size": "1.0"},
        {"engine_size": 1.0 + 0.5j},
        {"engine_size": float("inf")},
        {"engine_size": float("-inf")},
        {"brand": "Toyota", "model": "Fiesta"},
        {"brand": "Ford", "model": "Polo"},
        {"brand": "BMW", "model": "Fiesta"},
        {"brand": ""},
        {"model": "UnknownModel"},
        {"transmission": "CVT"},
        {"fuel_type": "Hydrogen"},
    ],
)
def test_prediction_validation_rejects_invalid_inputs(app_resources, overrides):
    train_ref, _, _, _ = app_resources
    base = dict(
        brand="Ford", model="Fiesta", year=2018, transmission="Manual",
        mileage=20000, fuel_type="Petrol", tax=145, mpg=55.0, engine_size=1.0,
    )
    base.update(overrides)
    with pytest.raises(ValueError):
        cr.validate_prediction_inputs(**base, options=train_ref)


def test_engine_size_rules_electric_petrol_hybrid_and_nan(app_resources):
    train_ref, _, pipe, _ = app_resources

    # Electric with 0.0L -> kept as 0.0L and valid
    f_ev, d_ev = cr.validate_prediction_inputs(
        brand="Ford", model="Mondeo", year=2016, transmission="Automatic",
        mileage=12000, fuel_type="Electric", tax=0, mpg=67.3, engine_size=0.0,
        options=train_ref, return_details=True,
    )
    assert f_ev["engineSize"] == 0.0
    assert any("preserved for Electric" in n for n in d_ev["notices"])
    p_ev = cr.predict_car_price(f_ev, pipe)
    assert math.isfinite(p_ev) and p_ev > 0

    # Petrol and Hybrid with 0.0L -> converted to NaN with explicit notice
    for ft, mdl in [("Petrol", "Fiesta"), ("Hybrid", "Mondeo")]:
        f_ne, d_ne = cr.validate_prediction_inputs(
            brand="Ford", model=mdl, year=2018, transmission="Manual" if ft == "Petrol" else "Automatic",
            mileage=18000, fuel_type=ft, tax=140, mpg=55.0, engine_size=0.0,
            options=train_ref, return_details=True,
        )
        assert math.isnan(f_ne["engineSize"])
        assert any("converted to unknown engine size (NaN)" in n for n in d_ne["notices"])
        p_ne = cr.predict_car_price(f_ne, pipe)
        assert math.isfinite(p_ne) and p_ne > 0

    # Explicit None and float("nan") -> represented as NaN cleanly
    f_none = cr.validate_prediction_inputs(
        brand="Ford", model="Fiesta", year=2018, transmission="Manual",
        mileage=15000, fuel_type="Petrol", tax=145, mpg=55.0, engine_size=None, options=train_ref,
    )
    f_nan = cr.validate_prediction_inputs(
        brand="Ford", model="Fiesta", year=2018, transmission="Manual",
        mileage=15000, fuel_type="Petrol", tax=145, mpg=55.0, engine_size=float("nan"), options=train_ref,
    )
    assert math.isnan(f_none["engineSize"]) and math.isnan(f_nan["engineSize"])
    assert cr.predict_car_price(f_none, pipe) == cr.predict_car_price(f_nan, pipe)


def test_out_of_distribution_and_extreme_mpg_warnings(app_resources):
    train_ref, _, pipe, _ = app_resources

    # Extreme MPG (< 15 or > 150) allowed with warning; mileage/tax/engine outside Training range also warn without capping
    f_ood, d_ood = cr.validate_prediction_inputs(
        brand="Toyota", model="Prius", year=2018, transmission="Automatic",
        mileage=320000, fuel_type="Hybrid", tax=700, mpg=210.0, engine_size=5.8,
        options=train_ref, return_details=True,
    )
    assert f_ood["mileage"] == 320000 and f_ood["tax"] == 700 and f_ood["mpg"] == 210.0 and f_ood["engineSize"] == 5.8
    assert any("15–150 MPG" in w for w in d_ood["warnings"])
    assert any("outside the ranges observed during model training" in w for w in d_ood["warnings"])
    p_ood = cr.predict_car_price(f_ood, pipe)
    assert math.isfinite(p_ood) and p_ood > 0

    # Low extreme MPG (< 15) allowed with warning
    f_low, d_low = cr.validate_prediction_inputs(
        brand="Ford", model="Focus", year=2018, transmission="Manual",
        mileage=15000, fuel_type="Petrol", tax=145, mpg=12.0, engine_size=2.0,
        options=train_ref, return_details=True,
    )
    assert f_low["mpg"] == 12.0
    assert any("15–150 MPG" in w for w in d_low["warnings"])

    # Unseen category combination allowed with informational warning
    _, d_unseen = cr.validate_prediction_inputs(
        brand="Ford", model="Fiesta", year=2018, transmission="Automatic",
        mileage=15000, fuel_type="Electric", tax=0, mpg=67.3, engine_size=0.0,
        options=train_ref, return_details=True,
    )
    assert any("not observed together in the Training dataset" in w for w in d_unseen["warnings"])


def test_invalid_model_predictions_rejected():
    class BrokenModel:
        def __init__(self, out_val):
            self.out_val = out_val

        def predict(self, df):
            return np.array([self.out_val] * len(df), dtype=np.float64)

    sample = {
        "brand": "Ford", "model": "Fiesta", "year": 2018, "transmission": "Manual",
        "mileage": 15000, "fuelType": "Petrol", "tax": 145, "mpg": 55.0, "engineSize": 1.0,
    }
    for bad in [float("nan"), float("inf"), 0.0, -500.0]:
        with pytest.raises(ValueError):
            cr.predict_car_price(sample, BrokenModel(bad))


def test_classify_price_gap_boundaries_and_unrounded():
    _, _, flags = cr.classify_price_gap(
        [23000.0, 17000.0, 22999.99, 17000.01],
        [20000.0, 20000.0, 20000.00, 20000.00],
    )
    assert list(flags) == ["Manual Review", "Manual Review", "Normal", "Normal"]

    _, _, pct_flags = cr.classify_price_gap(
        [10000.0, 6000.0, 9999.0, 6001.0],
        [8000.0, 8000.0, 8000.0, 8000.0],
    )
    assert list(pct_flags) == ["Manual Review", "Manual Review", "Normal", "Normal"]

    _, _, unrounded_flags = cr.classify_price_gap([12499.996, 12500.0], [10000.0, 10000.0])
    assert list(unrounded_flags) == ["Normal", "Manual Review"]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"max_budget": 0},
        {"max_budget": -500},
        {"max_budget": True},
        {"max_budget": "9000"},
        {"max_budget": 9000 + 5j},
        {"max_budget": float("nan")},
        {"max_budget": float("inf")},
        {"max_budget": 9000, "brand": "Toyota", "model": "Fiesta"},
        {"max_budget": 9000, "top_n": 0},
        {"max_budget": 9000, "top_n": True},
        {"max_budget": 9000, "top_n": 2.5},
        {"max_budget": 9000, "min_year": 2021},
        {"max_budget": 9000, "min_year": 1996},
        {"max_budget": 9000, "min_year": 2015.5},
        {"max_budget": 9000, "max_mileage": -1},
        {"max_budget": 9000, "min_engine_size": 2.0, "max_engine_size": 1.0},
    ],
)
def test_recommendation_validate_inputs_rejects_bad(app_resources, bad_kwargs):
    _, catalog, pipe, _ = app_resources
    with pytest.raises(ValueError):
        cr.recommend_cars(**bad_kwargs, catalog=catalog, ml_model=pipe)


def test_recommendation_scenarios_preserved(app_resources):
    _, catalog, pipe, _ = app_resources

    t1_n, _, s1 = cr.recommend_cars(
        max_budget=9000, brand="Any", fuel_type="Hybrid", transmission="Automatic",
        top_n=10, catalog=catalog, ml_model=pipe, return_summary=True,
    )
    assert s1["total_matches"] == 57 and s1["normal_count"] == 56 and s1["review_count"] == 1
    assert (t1_n["Review Flag"] == "Normal").all()

    t5_n, t5_r, s5 = cr.recommend_cars(
        max_budget=2000, brand="Hyundai", fuel_type="Hybrid", transmission="Automatic",
        catalog=catalog, ml_model=pipe, return_summary=True,
    )
    assert t5_n.empty and t5_r.empty and s5["total_matches"] == 0

    zm_n, zm_r, s_zm = cr.recommend_cars(
        max_budget=1350, brand="Volkswagen", model="Beetle",
        catalog=catalog, ml_model=pipe, return_summary=True,
    )
    assert zm_n.empty and len(zm_r) == 3 and s_zm["normal_count"] == 0

    for mode in cr.SORT_OPTIONS:
        df_s = cr.recommend_cars(
            max_budget=12000, brand="Toyota", min_year=2017, max_mileage=30000,
            min_engine_size=1.0, max_engine_size=1.8, sort_by=mode, top_n=5,
            catalog=catalog, ml_model=pipe,
        )
        assert not df_s.empty and (df_s["Listed Price"] <= 12000).all()


def test_saved_artifacts_exist_and_metrics_match():
    base = cr.resolve_base_dir()
    artifacts = cr.load_evaluation_artifacts(base)
    metrics = artifacts["final_test_metrics"]["test_metrics"]
    assert metrics["r2"] == pytest.approx(0.957481, abs=1e-4)
    assert metrics["mae"] == pytest.approx(771.271734, abs=1.0)
    assert len(artifacts["test_predictions"]) == 9198
