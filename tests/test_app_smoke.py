"""Smoke tests verifying all four Streamlit pages and interactive validation controls."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_all_four_pages_render_and_validate():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("AutoWorth AI" in t.value for t in at.title)

    # Page 2: Car Price Prediction -> dynamic year bounds [1997, 2020], Brand->Model cascade, NaN & OOD warnings
    at.sidebar.radio[0].set_value("Car Price Prediction").run()
    assert not at.exception
    year_input = [n for n in at.number_input if n.label == "Manufacturing Year"][0]
    assert year_input.min == 1997 and year_input.max == 2020

    at.selectbox[0].set_value("Toyota").run()
    assert "Yaris" in at.selectbox[1].options and "Fiesta" not in at.selectbox[1].options
    at.selectbox[1].set_value("Yaris").run()
    [b for b in at.button if b.label == "Predict Price"][0].click().run()
    assert not at.exception
    assert len(at.warning) == 0
    assert any(m.label == "Estimated Car Price" and m.value.startswith("£") for m in at.metric)

    # Test Unknown Engine Size (NaN) checkbox + Extreme MPG/OOD warning rendering
    mpg_input = [n for n in at.number_input if "Fuel Economy" in n.label][0]
    mpg_input.set_value(200.0).run()
    nan_cb = [cb for cb in at.checkbox if "Unknown Engine Size" in cb.label][0]
    nan_cb.check().run()
    [b for b in at.button if b.label == "Predict Price"][0].click().run()
    assert not at.exception
    assert any("Unknown engine size represented as NaN" in info.value for info in at.info)
    assert any("15–150 MPG" in w.value for w in at.warning)

    # Page 3: Car Recommendation -> clean specs+price table by default, optional details & Manual Review toggle
    at.sidebar.radio[0].set_value("Car Recommendation").run()
    assert not at.exception
    assert any("Recommended Cars" in sh.value for sh in at.subheader)
    assert len(at.dataframe) >= 1
    assert list(at.dataframe[0].value.columns) == [
        "Brand", "Model", "Year", "Mileage", "Fuel Type", "Transmission", "Engine Size", "MPG", "Road Tax", "Listed Price"
    ]
    review_cb = [cb for cb in at.checkbox if "Show listings requiring manual review" in cb.label][0]
    review_cb.check().run()
    assert not at.exception

    at.number_input[0].set_value(1350).run()
    at.selectbox[0].set_value("Volkswagen").run()
    at.selectbox[1].set_value("Beetle").run()
    assert not at.exception
    assert any("0 Normal recommendations found" in w.value for w in at.warning)

    # Page 4: Model Performance -> dynamically loaded Test metrics and charts
    at.sidebar.radio[0].set_value("Model Performance").run()
    assert not at.exception
    assert any(m.label == "Test R²" and m.value == "0.957481" for m in at.metric)
    assert any(m.label == "Test MAE" and m.value == "£771.27" for m in at.metric)
