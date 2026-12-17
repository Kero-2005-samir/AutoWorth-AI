# AutoWorth AI — Used Car Price Prediction & Recommendation System

## 1. Project Overview & Objectives
**AutoWorth AI** is an end-to-end traditional Machine Learning project built to estimate historical UK advertised used car listing prices (in GBP) and provide safe, budget-aware vehicle recommendations through both Jupyter notebooks and a four-page **Streamlit** web application.

- **Objectives:**
  - Validate signal strength and data quality before modeling.
  - Prevent specification-group data leakage across Training, Validation, Test, and CV folds.
  - Compare traditional tabular regression algorithms and controlled preprocessing strategies.
  - Deliver an interactive four-page Streamlit UI backed by shared, unit-tested recommendation logic (`car_recommendation.py`) and containerize it with Docker.

---

## 2. Dataset Description & Attribution
- **Supported Car Brands (`6`):** `Ford`, `Hyundai`, `Skoda`, `Toyota`, `Vauxhall`, `Volkswagen` (`70` car models).
- **Predictors (`9`):** `brand`, `model`, `year`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, `engineSize`.
- **Target:** `price` (historical UK advertised listing price in GBP).
- **Record Counts:** `62,064` raw filtered records -> `963` exact duplicates removed -> `61,101` deduplicated listings (`Training: 42,719` | `Validation Set: 9,184` | `Test Set: 9,198`, `0` specification-group overlap).
- **Source & Redistribution Note:** Derived from public historical UK used car listing datasets (commonly compiled on Kaggle for academic research). Copyright and redistribution rights remain with the original dataset compilers. If source CSV files (`data/used_cars_filtered.csv` and read-only split reference `data/used_cars.csv`) are excluded from a public mirror, obtain the original UK used car listings CSVs from Kaggle, place them under `data/`, and execute notebooks `00` -> `06` sequentially to regenerate all cleaned splits, models, and results.

---

## 3. Methodology Summary
- **Data Cleaning (`NB01`):** Removed `963` exact duplicates across all 10 original columns, preserved distinct vehicles sharing identical specs with different prices, verified physical bounds (`mileage <= 0`, extreme `(mpg < 15) | (mpg > 150)` = `150` listings retained), retained `5,206` legitimate `tax == 0` listings, and converted `155` invalid non-electric `engineSize == 0.0` values to `NaN`.
- **Preprocessing (`NB03`):** Tested Missingness (`Native NaN` vs `Median`), Outliers (`O00–O04b`), Encoding (`OrdinalEncoder + enable_categorical` vs `OneHotEncoder`), and Target (`Raw GBP` vs `log1p`). Keeping valid statistical outliers (`O00`) with **`Native NaN`**, **`OrdinalEncoder`**, and **Raw GBP** optimization achieved the best 5-fold CV MAE.
- **Selected Model (`NB04`):** `XGBoost Regressor` (`T03 + Raw Price Target, Native NaN`) with `objective="reg:absoluteerror"`, `n_estimators=1000`, `learning_rate=0.03`, `max_depth=8`, `subsample=0.8`, `colsample_bytree=0.8`, `enable_categorical=True`, `random_state=42`.
- **Final Test Evaluation (`NB05`):**
  - **R²:** `0.957481`
  - **MAE:** `£771.271734`
  - **MedAE:** `£539.011230`
  - **RMSE:** `£1,124.266883`
  - **MAPE:** `6.409316%`
  - **MAE - MedAE Gap:** `£232.260503`
  - **CV MAE / CV MAPE:** `£790.3454` / `6.493432%`
- **Recommendation Logic (`NB06` & `car_recommendation.py`):** Filters listings by user budget and attributes, predicts fair prices with the frozen pipeline, and applies the **Manual Review** heuristic safeguard on unrounded estimates (`|price_difference| >= £3,000` or `|price_difference_pct| >= 25%`), always prioritizing `Normal` vehicles ahead of flagged rows.
- **Prediction Input Validation (`car_recommendation.py` & `app.py`):** Dynamically bounds `year` (`1997–2020`), rejects invalid `mileage <= 0`, `tax < 0`, `mpg <= 0`, `engineSize < 0`, incompatible `(brand, model)` pairs, `NaN`/`inf`/booleans/complex numbers; converts non-electric `engineSize == 0.0` (including Hybrid) to `NaN` with a user notice; preserves Electric `0.0L` and zero road tax; emits warnings without capping for extreme MPG (`< 15` or `> 150`), out-of-training-range inputs, and unseen category combinations; and validates finite positive GBP outputs.

---

## 4. Project Structure
```text
AutoWorth-AI/
├── app.py                        # 4-page Streamlit web app (Home, Prediction, Recommendation, Performance)
├── car_recommendation.py         # Shared filtering, prediction, sorting & validation module
├── Dockerfile                    # Lightweight Python 3.12 runtime container definition
├── .dockerignore
├── .gitignore
├── requirements.txt              # Full notebook reproducibility + app dependencies (Python 3.12.8)
├── requirements-runtime.txt      # Slim runtime dependencies for Streamlit/Docker
├── README.md
├── .streamlit/config.toml        # UI theme settings
├── data/
│   ├── used_cars.csv             # Read-only reference split file
│   ├── used_cars_filtered.csv    # Read-only filtered source file (62,064 rows)
│   ├── split_assignments.csv     # Frozen group split mapping (61,101 rows)
│   ├── train_cleaned.csv         # 42,719 Training rows
│   ├── validation_cleaned.csv    # 9,184 Validation rows
│   └── test_cleaned.csv          # 9,198 Test rows
├── models/
│   ├── xgboost_pipeline.joblib   # Trained Scikit-learn + XGBoost pipeline
│   └── model_config.json         # Approved hyperparameters & metrics
├── notebooks/
│   ├── 00_feasibility_study.ipynb
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_car_recommendation.ipynb
├── reports/
├── results/
├── tests/
│   ├── test_car_recommendation.py
│   └── test_app_smoke.py
└── archive/
```

---

## 5. Setup & Running Locally
Tested on **Python `3.12.8`**.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run Automated Tests
```bash
pytest -v tests/
```

### Execute Notebooks From Scratch
Restart kernels between notebooks and run sequentially inside `notebooks/`:
1. `00_feasibility_study.ipynb`
2. `01_data_cleaning.ipynb`
3. `02_eda.ipynb`
4. `03_preprocessing.ipynb`
5. `04_model_training.ipynb`
6. `05_model_evaluation.ipynb`
7. `06_car_recommendation.ipynb`

### Launch Streamlit Web Application
```bash
streamlit run app.py
```

---

## 6. Docker Execution & Publishing Instructions
Build and run locally on port `8501`:
```bash
docker build -t autoworth-ai:v1 .
docker run -d --name autoworth-ai -p 8501:8501 autoworth-ai:v1
```
Access the running UI at `http://localhost:8501`.

Optional Docker Hub publishing (do not push without authorization):
```bash
docker tag autoworth-ai:v1 YOUR_USERNAME/autoworth-ai:v1
docker push YOUR_USERNAME/autoworth-ai:v1
docker run -p 8501:8501 YOUR_USERNAME/autoworth-ai:v1
```

---

## 7. Project Limitations
- Prices reflect **historical UK advertised vehicle listings**, not current market valuations, retail offers, or final negotiated transaction prices.
- `Manual Review` rules (`>= £3,000` or `>= 25%`) are heuristic safeguards rather than statistical prediction intervals, and recommendations reflect historical listings rather than live dealer inventory.
- `Validation Set` and `Test Set` are partitions of the same historical dataset rather than an independently collected external test sample.
