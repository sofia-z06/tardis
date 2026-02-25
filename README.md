# TARDIS | Predicting the Unpredictable
> SNCF Train Delay Analysis & Prediction - Epitech Project

---

## Project Overview

TARDIS is a data science project built for the SNCF Data Analysis Service. It analyzes historical French train delay data, uncovers patterns and causes, and provides a machine learning model capable of predicting arrival delays in minutes. The results are exposed through an interactive Streamlit dashboard.

---

## Repository Structure

```
tardis/
├── tardis_eda.ipynb          # Step 1 & 2 | Data cleaning, EDA, visualizations
├── tardis_model.ipynb        # Step 3 | Model training and evaluation
├── tardis_dashboard.py       # Step 4 | Interactive Streamlit dashboard
├── project_dataset.csv       # Raw SNCF dataset (semicolon-separated, French locale)
├── cleaned_dataset.csv       # Output of EDA notebook (clean, model-ready)
├── model.pkl                 # Trained Random Forest model
├── encoder.pkl               # LabelEncoders for categorical features
├── features.pkl              # Ordered list of feature names
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` contents:
```
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
streamlit
ruff
```

### Run the notebooks (Steps 1–3)

Open and run in order:
```bash
jupyter notebook tardis_eda.ipynb    # Generates cleaned_dataset.csv
jupyter notebook tardis_model.ipynb  # Generates model.pkl, encoder.pkl, features.pkl
```

### Launch the dashboard (Step 4)

```bash
streamlit run tardis_dashboard.py
```

---

## Step-by-Step Walkthrough

### Step 1 | Data Exploration & Cleaning (`tardis_eda.ipynb`)

**Dataset:** 12,070 rows × 26 columns, semicolon-separated CSV with French decimal commas.

**Key decisions made:**

| Action | Reason |
|---|---|
| Drop 3 comment columns | >90% missing — no analytical value |
| Replace `,` → `.` before float conversion | French locale uses comma as decimal separator |
| Median imputation for numeric NaNs (~2%) | Robust to outliers; avoids skewing distributions |
| Fill `service` NaN with "Unknown" category | Preserves rows without introducing bias |
| Drop rows missing `date`, `gare_depart`, `gare_arrivee` | These are non-recoverable key identifiers |

**Engineered features:**

| Feature | Formula / Source | Purpose |
|---|---|---|
| `annee` | `date.dt.year` | Capture multi-year trends |
| `mois` | `date.dt.month` | Capture monthly seasonality |
| `saison` | Month groups (Dec–Feb = Winter, etc.) | Group months by delay behaviour |
| `taux_ponctualite` | `(prevues - retard_arrivee - annules) / prevues × 100` | Direct punctuality KPI |
| `taux_annulation` | `annules / prevues × 100` | Service reliability indicator |
| `route` | `gare_depart + " → " + gare_arrivee` | Human-readable route identifier |

---

### Step 2 | Data Visualization & Analysis (`tardis_eda.ipynb`, continued)

Three visualizations produced, each with a written interpretation:

1. **Delay Distribution + Seasonal Comparison**: Right-skewed distribution; Summer is the worst season, Spring the most punctual.

2. **Monthly & Annual Delay Trends (2018–2025)**: Delays peaked in 2018, dropped during COVID (2020–21), and have been rising since 2022. Summer spikes are visible every year.

3. **Delay Causes Breakdown**: External causes and infrastructure dominate. External causes spike in Winter; passenger handling increases in Summer.

**Key stats:**
- Average overall arrival delay: ~6 min
- Average delay among delayed trains only: ~20 min
- Average punctuality rate: ~79%

---

### Step 3 | Predictive Modeling (`tardis_model.ipynb`)

**Target variable:** `retard_moy_tous_arrivee` — average arrival delay in minutes (all trains, not just delayed ones).

**Features used:**

| Type | Features |
|---|---|
| Categorical | `gare_depart`, `gare_arrivee`, `service`, `saison` |
| Temporal | `mois`, `annee` |
| Numeric | `duree_moy_trajet`, `nb_circulations_prevues` |
| Cause % | `prct_causes_externes`, `prct_infrastructure`, `prct_gestion_trafic`, `prct_materiel_roulant`, `prct_gestion_gare`, `prct_voyageurs` |

**Preprocessing:** Categorical variables encoded with `LabelEncoder` (suitable for tree-based models that don't assume ordinality in splits).

**Models compared:**

| Model | RMSE (min) | MAE (min) | R² |
|---|---|---|---|
| Baseline (predict mean) | 4.335 | — | — |
| Linear Regression | 3.949 | 2.607 | 0.169 |
| Gradient Boosting | 3.579 | 2.170 | 0.318 |
| **Random Forest** | **3.497** | **2.111** | **0.349** |

**Winner:** Random Forest -> beats the baseline by ~19% on RMSE, best across all three metrics.

**Top predictors (feature importance):** Delay cause percentages (`prct_causes_externes`, `prct_infrastructure`) dominate, followed by `duree_moy_trajet` and route-specific features.

---

### Step 4 | Streamlit Dashboard (`tardis_dashboard.py`)

The dashboard exposes three sections:

1. **Summary Statistics Panel**: Total trips, average delay, punctuality rate, cancellation rate.
2. **Delay Exploration**: Interactive filter by station or season; delay distribution chart and trend over time.
3. **Delay Prediction Interface**: User selects departure station, arrival station, service type, month, season, and route characteristics -> model returns predicted delay in minutes.

---

## Coding Style

This project is formatted with **ruff**:
```bash
ruff format .
ruff check .
```

---

## Authors
```python
def authors():
    print("""
╔══════════════════════════════════════╗
║           T A R D I S                ║
║      Predicting the Unpredictable    ║
╚══════════════════════════════════════╝
""")
    print("  Authors :")
    print("            Sarra Boukadida")
    print("            Sofia Zguiri")
    print("            Kathleen Lacanlale")
    print()
```