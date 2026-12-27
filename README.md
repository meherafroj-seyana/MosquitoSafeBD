# MosquitoSafe BD

**AI-Powered Urban Vector & Health Intelligence for Dhaka**

MosquitoSafe BD is an AI Lab course project: a web dashboard that predicts mosquito-borne disease risk across 100 simulated Dhaka zones and turns each prediction into an action: which hospital to go to, how to get there, which insecticide to use, and where to spray.

> **Disclaimer:** This is an academic proof of concept. The symptom checker is trained on **1,000 real dengue-test patients from Dhaka (Kaggle)**; weather, mosquito, hospital and road data are **synthetic**. The symptom checker is **not a medical diagnosis**. Always consult a doctor.

---

## Table of Contents

- [Why this project](#why-this-project)
- [Features](#features)
- [How it works](#how-it-works)
- [AI methods used](#ai-methods-used)
- [System architecture](#system-architecture)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Running the app](#running-the-app)
- [API reference](#api-reference)
- [Dataset](#dataset)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Team](#team)
- [References](#references)
- [License](#license)

---

## Why this project

- Dengue is a recurring crisis in Bangladesh: **128,237 cases and 400 deaths in 2026** (as of 26 Oct, DGHS), after **321,179 cases** in 2023, the worst year on record.
- In 2023, **67.4% of dengue deaths happened within one day of hospital admission**, which means patients reach care too late.
- There is no zone-level risk view, patients don't know which hospital has free beds and a specialist, and spraying is not planned by risk, even though Dhaka's *Aedes aegypti* is strongly resistant to permethrin.

MosquitoSafe BD brings **prediction → clustering → decision → navigation** together in one tool.

---

## Features

### Citizen
| Feature | What it does | AI behind it |
| --- | --- | --- |
| Symptom Checker | Fever, temperature, fever days, 5 symptoms, age, gender, home type and an optional CBC (platelets, WBC) → chance of dengue and of **low platelets**, plus advice. Warning signs, platelets < 50,000 or a temperature ≥ 41 °C show the route to the nearest suitable hospital | Logistic Regression ×4 (trained on real patients) |
| Emergency Finder | Nearest hospital with a free bed and a specialist, with the route on a map | CSP + A* search |
| Medicine Order | Order oral medication, IV saline or injections from a hospital, then track the order by its number | — |

### Health Official
| Feature | What it does | AI behind it |
| --- | --- | --- |
| Risk Map | All 100 zones (in 36 real Dhaka areas) grouped into Low / Medium / High risk, or coloured by this week's outbreak chance | K-Means (k = 3) |
| Outbreak Predictor | Outbreak probability (cases > 50) per zone and week, a year view, and "what-if" weather sliders | Logistic Regression |
| Insecticide Advisor | Flags zones where mosquitoes resist permethrin and recommends an alternative | KNN (k = 15) |
| Spray Planner | Best spray route through high-risk wards within a time budget, compared with a greedy baseline | Depth-limited path enumeration |

### Hospital Staff
| Feature | What it does |
| --- | --- |
| Capacity Management | Update free beds and specialist availability (the CSP uses them immediately) |
| Inventory Tracking | Track oral medication, IV saline and injections |
| Order Fulfilment | Fulfil or reject citizen orders; fulfilling takes the quantity out of stock |

---

## How it works

```
Select role ──► Input data / location ──► AI processing ──► Graph / map output
```

1. **Predict:** Logistic Regression estimates the outbreak risk per zone, and the chance of dengue and of low platelets per patient.
2. **Cluster:** K-Means groups zones into Low / Medium / High risk.
3. **Decide:** the CSP chooses a hospital with free beds and a specialist; KNN decides whether permethrin will still work.
4. **Navigate:** A* finds the fastest route to the hospital; path enumeration plans the spray route.

---

## AI methods used

| Course concept | Used as | Role in MosquitoSafe BD |
| --- | --- | --- |
| Data preprocessing | `StandardScaler` (in every model pipeline) | Scales every input to mean 0, std 1 |
| Logistic Regression | Outbreak model | P(outbreak: cases > 50) from this week's temperature, rainfall and humidity, the temperature and rainfall **2 weeks earlier** (mosquito breeding + incubation lag), and the zone's urbanisation and water index |
| Logistic Regression | Symptom model | P(dengue) from age, gender, fever days, body temperature, headache, eye pain, muscle pain, rash, joint pain (0–2), developed area and house type. Trained on the **real Kaggle patients**, class-balanced and strongly regularised (C = 0.01) so it favours **recall** without 0% / 100% overconfidence |
| Logistic Regression | Blood-test models | The same inputs + platelet count (and WBC count, if given). Used automatically when the patient enters a CBC result |
| Logistic Regression | Low-platelet model | P(platelets < 100,000) from symptoms alone, for patients without a blood test. Replaces the earlier "severe dengue" model: the real data has no severity label, and low platelets are the main warning sign doctors watch |
| K-Nearest Neighbours | Resistance model (k = 15) | Is a zone's mosquito permethrin-resistant? (urbanisation, water index). k chosen by cross-validation, see [Evaluation](#evaluation) |
| K-Means clustering | Risk grouping (k = 3) | Low / Medium / High zones from mean *Aegypti* and *Albopictus* trap counts |
| Constraint Satisfaction | Hospital assignment | `beds > 0 AND specialist on duty`; relax the specialist rule if nothing matches |
| A* search | Patient route | Fastest path on the road graph. Heuristic = straight-line distance / max road speed, which is **admissible** |
| Path enumeration | Spray planner | Depth-limited search over all simple routes; picks the one covering the most risk within the budget |

Missing symptom-checker inputs get realistic defaults (for example, a fever without a measured temperature counts as 38.7 °C for 3 days), so the model never sees an impossible patient. The result **tells the user which values were assumed**, and warns when the age is outside the training range (8–65).

**Leakage:** the Kaggle file also has NS1, IgM and IgG test results. The dengue label comes from these tests (NS1 alone matches it 98.6% of the time), so they are **never used as inputs**. See the leakage check in [Evaluation](#evaluation).

---

## System architecture

```
┌─────────────────────────────────────────────────────────────┐
│  User Interface Layer   ─  Streamlit (app.py)               │
│  Citizen / Health Official / Hospital Staff views           │
├─────────────────────────────────────────────────────────────┤
│  API Layer              ─  FastAPI (api.py)                 │
│  Serves predictions, hospital choice, routes and orders     │
├─────────────────────────────────────────────────────────────┤
│  Logic & AI Layer                                           │
│  ai_models.py    ─ LogReg ×3 · KNN · K-Means · Scaler       │
│  optimization.py ─ CSP · A* / Dijkstra / BFS · spray planner│
├─────────────────────────────────────────────────────────────┤
│  Data Layer                                                 │
│  data_generator.py ─ Kaggle patients + synthetic env + graph│
│  storage.py        ─ hospitals.csv / orders.csv read-write  │
└─────────────────────────────────────────────────────────────┘
```

The dashboard calls the logic layer directly, so it runs without the API. Both read and write the same `data/hospitals.csv` and `data/orders.csv`, so a bed update made in the dashboard is seen by the API at once, and the other way round. Writes are atomic (temporary file + rename), so a reader never sees a half-written file.

Replacing the synthetic data with real data (DGHS, NASA POWER) only requires changes in the data layer.

---

## Project structure

```
mosquitosafe-bd/
├── data_generator.py        # Cleans Kaggle patients; synthetic environment + road graph (seed = 42)
├── ai_models.py             # LogReg (outbreak, symptoms, blood test, low platelets), KNN, K-Means
├── optimization.py          # CSP hospital choice, A*/Dijkstra/BFS, spray planner
├── storage.py               # Shared CSV storage: hospital updates, medicine orders
├── api.py                   # FastAPI endpoints (Pydantic models)
├── app.py                   # Streamlit dashboard (3 role views)
├── evaluate.py              # Model comparisons + metrics + plots
├── data/                    # Generated CSV files (+ orders.csv at run time)
├── results/                 # Evaluation plots, tables, metrics.json, summary.md
├── tests/
│   ├── conftest.py          # Shared fixtures (generates data if missing)
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_optimization.py
│   ├── test_api.py
│   └── test_app.py
├── .github/
│   └── workflows/
│       └── tests.yml        # Runs pytest on every push
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Tech stack

| Category | Tools |
| --- | --- |
| Language | Python 3.10+ (developed on 3.14, CI on 3.12) |
| Web UI | Streamlit, streamlit-folium, Altair |
| API | FastAPI, Pydantic, Uvicorn |
| Machine learning | scikit-learn |
| Data | Pandas, NumPy |
| Graphs & search | NetworkX |
| CSP | python-constraint |
| Visualisation | Matplotlib, Folium, Altair |
| Testing & CI | pytest, httpx, Streamlit AppTest, GitHub Actions |
| Version control | Git, GitHub |

---

## Getting started

### Prerequisites
- Python **3.10 or newer**
- Git

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/mosquitosafe-bd.git
cd mosquitosafe-bd
```

### 2. Create and activate a virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

<details>
<summary><b>requirements.txt</b></summary>

```
streamlit
streamlit-folium
fastapi
uvicorn
pydantic
requests
scikit-learn
pandas
numpy
networkx
python-constraint
matplotlib
folium
pytest
httpx
```
</details>

### 4. Build the datasets
```bash
python data_generator.py
```
This creates the CSV files in `data/`. The fixed seed (42) means everyone gets exactly the same data.

If `data/hospitals.csv` already exists it is **kept**, so staff edits survive a re-run. Use `python data_generator.py --reset` to regenerate it too. `orders.csv` is never touched by the generator.

---

## ▶ Running the app

### Option A: Dashboard only (quickest)
```bash
streamlit run app.py
```
Open **http://localhost:8501**, choose a role in the sidebar, and pick the current week with the slider (default: week 30, the monsoon peak).

### Option B: Dashboard + API
Open two terminals:

```bash
# Terminal 1: start the API
uvicorn api:app --reload
```
```bash
# Terminal 2: start the dashboard
streamlit run app.py
```

- Dashboard: **http://localhost:8501**
- API docs (Swagger, try every endpoint in the browser): **http://localhost:8000/docs**

---

## API reference

All requests and responses use JSON. Invalid input returns **422**, an unknown ID **404**, a request that cannot be applied (e.g. not enough stock) **400**, and "no hospital has a free bed" **409**.

| Method | Endpoint | Request | Response |
| --- | --- | --- | --- |
| `GET` | `/health` | — | `{status}` |
| `POST` | `/predict/symptoms` | `age`, `gender`, `fever`, `fever_days`, `body_temp_c`, `headache`, `eye_pain`, `muscle_pain`, `rash` (0/1), `joint_pain` (0–2), `house_type`, optional `platelet_count`, `wbc_count`, warning signs (`abdominal_pain`, `bleeding`, `persistent_vomiting`), `zone_id`. All fields optional | `{probability, risk_level, method, low_platelet_probability, platelets_measured, warning_signs, urgent, advice, notes, inputs, disclaimer}` |
| `GET` | `/zones` | — | All 100 zones |
| `GET` | `/zones/risk` | — | `[{zone_id, zone_name, ward, cluster, risk_level, aegypti_mean, albopictus_mean}]` |
| `GET` | `/zones/outbreaks?week=` | — | Outbreak probability for every zone |
| `GET` | `/zones/{zone_id}/outbreak?week=` | — | `{zone_id, week, probability, is_outbreak, risk_level}` |
| `GET` | `/zones/{zone_id}/insecticide` | — | `{zone_id, resistant, resistance_probability, recommendation}` |
| `POST` | `/route/hospital` | `{start_node}` (ward 0–35) **or** `{zone_id}` | `{hospital_id, hospital_name, path, path_names, travel_time, relaxed, candidates}` |
| `POST` | `/route/spray` | `{budget, start_node, max_depth, method: "enumeration" \| "greedy"}` | `{path, path_names, sprayed, risk_covered, cost, budget, paths_checked, runtime_ms}` |
| `GET` | `/hospitals` | — | Capacity and stock of every hospital |
| `PUT` | `/hospitals/{id}` | Any of `{beds, has_specialist, oral_stock, saline_stock, injection_stock}` | Updated hospital record |
| `POST` | `/orders` | `{hospital_id, item: "oral" \| "saline" \| "injection", quantity, customer_name, contact}` | New order (status `Pending`) |
| `GET` | `/orders?hospital_id=&status=` | — | List of orders |
| `PUT` | `/orders/{order_id}` | `{status: "Fulfilled" \| "Rejected"}` | Updated order |

**Example**
```bash
curl -X POST http://localhost:8000/predict/symptoms \
  -H "Content-Type: application/json" \
  -d '{"age":25,"gender":"Male","fever":1,"fever_days":4,"body_temp_c":39.5,
       "eye_pain":1,"rash":1,"joint_pain":2,"zone_id":22}'
```
```json
{
  "probability": 0.8854,
  "risk_level": "High",
  "method": "symptoms only",
  "low_platelet_probability": 0.7292,
  "platelets_measured": false,
  "warning_signs": [],
  "urgent": false,
  "advice": "High chance of dengue. See a doctor today and get an NS1 / CBC test.",
  "notes": [],
  "inputs": {"Age": 25.0, "Is_Male": 1.0, "Eye_Pain": 1.0, "Rash": 1.0, "Joint_Pain": 2.0, "...": "..."},
  "disclaimer": "Not a medical diagnosis. Always consult a doctor."
}
```

> Symptoms you leave out count as "no". A fever with **no** other symptoms gives a low chance, which matches the real data: none of the 22 Kaggle patients with fever ≥ 5 days and no other symptom had dengue. Danger signs (warning signs, platelets < 50,000, temperature ≥ 41 °C) always trigger "go to a hospital now", whatever the dengue chance.

---

## Dataset

Version 1.1 mixes **real patient data** with a **synthetic environment**:

- **Real:** `data/kaggle_dataset-Test.csv`, 1,000 patients tested for dengue in 36 Dhaka areas (age, gender, area, house type, symptoms, platelet and WBC counts, NS1/IgM/IgG, outcome; 53.3% positive). `data_generator.py` cleans it (trims text, checks every area and value range) into `patients_kaggle.csv`.
- **Synthetic (seed 42):** weather, cases, mosquito traps, hospitals and roads. They are **tied to the real areas**: the 100 zones sit in the 36 Kaggle areas, a zone's urbanisation comes from the share of patients there in developed areas, its water index from the share in tin-shed houses, and areas with more positive patients get more cases.

| Dataset | Records | Main fields |
| --- | --- | --- |
| `zones.csv` | 100 | Ward (one of 36 Kaggle areas), Ward_Node, Urbanisation_Score, Water_Index, Population_Density, Area_Positivity |
| `weather_cases.csv` | 5,200 (100 zones × 52 weeks) | Temperature_C, Rainfall_mm, Humidity_pct, Actual_Cases, Outbreak |
| `entomology_survey.csv` | 5,200 | Aegypti_Count, Albopictus_Count, Urbanisation_Score, Water_Index, Permethrin_Resistant |
| `patients_kaggle.csv` (**real**) | 1,000 | Age, Gender, Area, House_Type, Developed_Area; Fever_Days, Body_Temp_C, Headache, Eye_Pain, Muscle_Pain, Rash, Joint_Pain (0–2); Platelet_Count, WBC_Count; NS1, IgM, IgG (not used: leakage) → **Has_Disease** |
| `hospitals.csv` | 5 | Available_Beds, Has_Specialist, Graph_Node, stock levels (edited at run time) |
| `graph_nodes.csv` / `graph_edges.csv` | 41 nodes / 75 edges | 36 area wards + 5 hospitals (Shahbagh, Dhanmondi, Mirpur, Motijheel, Khilkhet); edges with Travel_Time_min |
| `orders.csv` | created at run time | Order_ID, Hospital_ID, Item, Quantity, Customer_Name, Status |

**Total: 11,621 rows.** Key statistics: 22.1% outbreak weeks (up to 91% of zones at the monsoon peak, week 30), 40.9% permethrin-resistant samples, 53.3% of real patients with dengue, 40.3% with platelets < 100,000, rainfall–cases correlation 0.71.

**Why still synthetic for the environment?** There is no open, zone-level weekly dataset for Dhaka's weather, cases, mosquito traps and hospital beds. The generation rules follow real patterns: monsoon rain and heat lead to more cases two weeks later, and dense zones with stagnant water have more cases.

**Next step:** real DGHS daily dengue reports and NASA POWER weather for Dhaka in place of the synthetic environment.

---

## Evaluation

Run all comparisons and save the plots to `results/` (about 10 seconds):
```bash
python evaluate.py
```

### Comparative analysis
| Task | What we compare | How we judge |
| --- | --- | --- |
| Outbreak prediction | Logistic Regression vs Linear Regression (threshold at 50) vs always-"safe" baseline | 80/20 split; F1, ROC-AUC |
| Symptom checker (real data) | Logistic Regression vs KNN (k = 15) | Stratified 5-fold CV; recall, F1 |
| Leakage check (real data) | Symptoms vs + platelets vs + full CBC vs + NS1/IgM/IgG | Stratified 5-fold CV; accuracy, recall |
| Resistance model | KNN with k = 1 to 15 vs Logistic Regression | Cross-validated accuracy, F1 |
| Risk zones | K-Means with k = 2 to 6 | Elbow method + silhouette score |
| Patient routing | A* vs Dijkstra vs BFS | Path cost, nodes expanded, runtime (all 1,640 start/goal pairs) |
| Hospital choice | Strict CSP vs relaxed second pass | % of patients assigned (1,000 random capacity scenarios) |
| Spray route | Path enumeration vs greedy nearest high-risk ward | Risk covered within budget, runtime (36 starts × 10 budgets) |

### Metrics
- **Classification:** accuracy, precision, **recall** (main metric for symptoms, because a missed case is the worst error), F1, ROC-AUC, confusion matrix
- **Regression comparison:** MAE, RMSE
- **Clustering:** silhouette score, inertia
- **Search & CSP:** path cost, nodes expanded, runtime, assignment success rate
- **System:** response time

### Results
| Model | Metric | Score |
| --- | --- | --- |
| Outbreak LogReg | ROC-AUC / F1 (test) | 0.983 / 0.881 |
| Symptom LogReg (**real data**) | Recall (5-fold CV) | 0.959 ± 0.016 |
| Blood-test LogReg (**real data**) | Recall (5-fold CV) | 0.976 ± 0.017 |
| Low-platelet LogReg (**real data**) | Recall (5-fold CV) | 0.817 ± 0.042 |
| KNN resistance (k = 15) | Accuracy (5-fold CV) | 0.784 |
| K-Means (k = 3) | Silhouette | 0.498 |
| A* vs Dijkstra | Mean nodes expanded | 15.4 vs 21.5 (same cost, 100% optimal) |
| CSP strict → + relaxed | Patients assigned | 85.6% → 99.6% |
| Spray: enumeration vs greedy | Mean risk covered | 21.5 vs 23.0 |
| System | Response time per request | < 6 ms (mean) |

<details>
<summary><b>Detailed results</b></summary>

**Outbreak prediction (80/20 split)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.947 | 0.875 | 0.887 | 0.881 | 0.983 |
| Linear Regression (cases > 50) | 0.889 | 0.671 | 0.983 | 0.797 | 0.980 |
| Always "no outbreak" baseline | 0.779 | 0.000 | 0.000 | 0.000 | 0.500 |

Linear Regression on case counts: MAE 18.78, RMSE 34.13. The baseline's 78% accuracy shows why accuracy alone is misleading on imbalanced data.

**Symptom checker (1,000 real Kaggle patients, stratified 5-fold CV)**

| Model | Recall | Precision | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.959 ± 0.016 | 0.972 ± 0.010 | 0.965 ± 0.007 | 0.994 ± 0.003 |
| KNN (k = 15) | 0.948 ± 0.013 | 0.971 ± 0.013 | 0.959 ± 0.011 | 0.991 ± 0.005 |

Logistic Regression misses fewer dengue cases (higher recall), which matters most here.

**Leakage check (Logistic Regression, 5-fold CV)**

| Features | Accuracy | Recall | ROC-AUC |
| --- | --- | --- | --- |
| Symptoms only (used for citizens) | 0.963 ± 0.007 | 0.959 ± 0.016 | 0.994 ± 0.003 |
| Symptoms + platelets (used when only platelets are given) | 0.976 ± 0.007 | 0.978 ± 0.019 | 0.998 ± 0.001 |
| Symptoms + platelets + WBC (used with a full CBC) | 0.979 ± 0.005 | 0.976 ± 0.017 | 0.998 ± 0.001 |
| Symptoms + NS1/IgM/IgG (**not used**) | 0.999 ± 0.002 | 0.998 ± 0.004 | 1.000 ± 0.000 |
| NS1 alone (**not used**) | 0.986 ± 0.006 | 0.974 ± 0.011 | 0.987 ± 0.005 |

NS1 alone already "predicts" 98.6% of labels, because the label comes from these tests. A model that used them would look perfect but would be useless to someone who has not been tested yet, so they are left out. The low-platelet model reaches recall 0.817 ± 0.042 and ROC-AUC 0.832 ± 0.031 from symptoms alone.

**Resistance model (5-fold CV)**

KNN with k = 15: accuracy 0.784, F1 0.730. The originally planned k = 5 reaches only 0.769; larger k smooths the noisy resistance labels, so the app uses k = 15. Logistic Regression is slightly higher (0.799), because the true rule in the data is close to linear.

**Patient routing (all 1,640 start/goal pairs)**

| Algorithm | Mean travel time (min) | Mean nodes expanded | Optimal routes |
| --- | --- | --- | --- |
| A* | 26.67 | 15.4 | 100.0% |
| Dijkstra | 26.67 | 21.5 | 100.0% |
| BFS | 31.53 | 21.5 | 30.6% |

A* finds the same optimal routes as Dijkstra with 28% fewer expansions. BFS minimises the number of roads, not travel time.

**Spray planner: the depth-limit trade-off**

On the bigger 36-ward map, path enumeration covers more risk than greedy in 41.7% of cases and ties in 16.1%. Greedy wins in 42.2%, all at large budgets, where the **depth limit (8 road segments), not the budget**, stops the search. Raising the limit at a 300-minute budget (greedy covers 39.6):

| Max depth | Mean risk covered | Mean runtime (ms) | Routes checked |
| --- | --- | --- | --- |
| 6 | 20.6 | 0.7 | 573 |
| 8 | 26.2 | 3.4 | 2,760 |
| 10 | 31.9 | 15 | 12,044 |
| 12 | 36.7 | 62 | 48,427 |

Deeper search covers more risk but costs exponentially more time: the classic completeness-vs-speed trade-off of depth-limited search. The dashboard has a depth slider to show it live.

</details>

| | |
| --- | --- |
| ![Outbreak ROC](results/outbreak_roc_confusion.png) | ![Symptom checker](results/symptom_comparison.png) |
| ![Resistance KNN](results/resistance_knn_k.png) | ![K-Means](results/kmeans_k.png) |
| ![Routing](results/routing_comparison.png) | ![Spray planner](results/spray_comparison.png) |
| ![Leakage check](results/leakage_experiment.png) | |

> The symptom, blood-test and low-platelet scores come from **real patients** (1,000 is still a small sample from one source, so they need confirming on other hospitals' data). The outbreak, resistance and risk-zone scores come from synthetic data and only show that the pipeline works end to end.

---

## Testing

Run all tests (116 tests, about 25 seconds):
```bash
pytest -v
```

What the tests check:
- **Data:** same seed → same data; valid ranges; Kaggle cleaning (1,000 patients, unknown areas rejected); zones and graph use the 36 real areas; real area positivity linked to cases; connected road graph; no road fast enough to break the A* heuristic
- **Models:** quality floors (e.g. outbreak ROC-AUC > 0.95, symptom recall > 0.85); every probability between 0 and 1; NS1/IgM/IgG never used; sensible behaviour (monsoon riskier than winter, warning signs, platelets < 50,000 and temperature ≥ 41 °C → urgent, lower platelets → higher dengue chance, assumed values reported)
- **Optimisation:** the CSP never returns a hospital with 0 beds (100 random scenarios); relaxed pass when no specialist is on duty; the A* path cost equals the Dijkstra and NetworkX cost on all 1,681 pairs; the spray route never goes over the budget
- **API:** every endpoint, input validation, live hospital updates changing the next route, the full order lifecycle
- **Dashboard:** every role view runs for winter and monsoon weeks; click-through of symptom check → hospital route and order → fulfilment

Tests work on temporary copies of the data, so they never change `data/`.

### Continuous integration
`.github/workflows/tests.yml` runs the tests automatically on every push and pull request:

```yaml
name: tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: pip install -r requirements.txt
      - run: python data_generator.py
      - run: pytest -v
```

---

## Roadmap

- [x] Project idea and SRS
- [x] Synthetic data generator + road graph
- [x] AI models (LogReg ×3, KNN, K-Means)
- [x] CSP, A* and spray route planner
- [x] Unit tests + GitHub Actions workflow
- [x] Streamlit dashboard (3 roles)
- [x] FastAPI backend
- [x] Evaluation report and plots
- [ ] Push to GitHub and enable CI
- [ ] **Future:** real DGHS + NASA POWER data
- [ ] **Future:** real Dhaka roads from OpenStreetMap
- [ ] **Future:** Bangla interface and mobile app

---

## Team

| Name | Student ID |
| --- | --- |
| Afroza Khatun | 0112420469 |
| Sultana Akter Promi | 0112410197 |
| Zabir Zakwan | 0112310419 |
| Meher Afroj Seyana | 0112420346 |

**Course:** AI Lab · Section A

---

## References

1. DGHS dengue figures, as reported by newsonair.gov.in, 27 Oct 2026.
2. Hasan et al. (2025). *The 2023 fatal dengue outbreak in Bangladesh highlights a paradigm shift of geographical distribution of cases.* Epidemiology & Infection.
3. Mobin, M. A. & Begum, A. M. (2026). *Modelling climatic and temporal dynamics of dengue transmission in Bangladesh using deep learning models.* PLOS Global Public Health.
4. Dengue early warning system and outbreak prediction tool in Bangladesh using interpretable tree-based ML (2025). *Health Science Reports.*
5. Madewell, Z. J. et al. (2024). *Machine learning for improved dengue diagnosis, Puerto Rico.* medRxiv.
6. Al-Amin, H. M. et al. (2020). *Insecticide resistance status of Aedes aegypti in Bangladesh.* Parasites & Vectors.

---

## License

This project was created for academic purposes as part of the AI Lab course. Released under the [MIT License](LICENSE).
