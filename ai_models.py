import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTBREAK_LAG_WEEKS = 2

OUTBREAK_FEATURES = [
    "Temperature_C", "Rainfall_mm", "Humidity_pct",
    "Temperature_lag2", "Rainfall_lag2",
    "Urbanisation_Score", "Water_Index",
]

SYMPTOMS = ["Headache", "Eye_Pain", "Muscle_Pain", "Rash"]
SYMPTOM_FEATURES = (
    ["Age", "Is_Male", "Fever_Days", "Body_Temp_C"] + SYMPTOMS
    + ["Joint_Pain", "Developed_Area", "House_Tinshed", "House_Other"]
)
BLOOD_TESTS = ["Platelet_Count", "WBC_Count"]
CLINICAL_FEATURES = SYMPTOM_FEATURES + BLOOD_TESTS
PLATELET_FEATURES = SYMPTOM_FEATURES + ["Platelet_Count"]
LEAKY_LAB_TESTS = ["NS1", "IgM", "IgG"]
WARNING_SIGNS = ["Abdominal_Pain", "Bleeding", "Persistent_Vomiting"]
HOUSE_TYPES = ["Building", "Tinshed", "Other"]
JOINT_PAIN_LABELS = ["None", "Moderate", "Severe"]

LOW_PLATELETS = 100_000
CRITICAL_PLATELETS = 50_000
DANGER_TEMP_C = 41.0
TRAINED_AGE_RANGE = (8, 65)
REGULARISATION = 100.0

RESISTANCE_FEATURES = ["Urbanisation_Score", "Water_Index"]
RESISTANCE_K = 15
RISK_FEATURES = ["Aegypti_Count", "Albopictus_Count"]

RISK_LEVELS = ["Low", "Medium", "High"]


def load_data(data_dir=DATA_DIR):
    names = ["zones", "weather_cases", "entomology_survey", "patients_kaggle"]
    missing = [n for n in names if not os.path.exists(os.path.join(data_dir, f"{n}.csv"))]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {data_dir}. Run `python data_generator.py` first."
        )
    return {n: pd.read_csv(os.path.join(data_dir, f"{n}.csv")) for n in names}


def add_weather_lags(weather, zones):
    w = weather.sort_values(["Zone_ID", "Week"]).copy()
    g = w.groupby("Zone_ID")
    for col, new in [("Temperature_C", "Temperature_lag2"), ("Rainfall_mm", "Rainfall_lag2")]:
        w[new] = g[col].shift(OUTBREAK_LAG_WEEKS)
        w[new] = w[new].fillna(g[col].transform("first"))
    return w.merge(zones[["Zone_ID", "Urbanisation_Score", "Water_Index"]], on="Zone_ID")


def classification_metrics(y_true, y_pred, y_prob=None):
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
    return {k: round(float(v), 4) for k, v in out.items()}


def probability_level(p, low=0.30, high=0.60):
    return "Low" if p < low else ("Medium" if p < high else "High")


def _logreg(class_weight=None, alpha=None):
    kw = dict(max_iter=1000, class_weight=class_weight, random_state=SEED)
    if alpha is None:
        return LogisticRegression(**kw)
    try:
        return LogisticRegression(alpha=alpha, **kw)
    except TypeError:
        return LogisticRegression(C=1.0 / alpha, **kw)


def logreg_pipeline(class_weight=None, alpha=None):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", _logreg(class_weight, alpha)),
    ])


def c_to_f(c):
    return c * 9 / 5 + 32


def f_to_c(f):
    return (f - 32) * 5 / 9


@dataclass
class Models:
    outbreak: Pipeline
    symptom: Pipeline
    clinical: Pipeline
    clinical_platelet: Pipeline
    platelet: Pipeline
    resistance: Pipeline
    kmeans: Pipeline
    zone_weather: pd.DataFrame
    zone_env: pd.DataFrame
    zone_risk: pd.DataFrame
    zones: pd.DataFrame
    area_profile: pd.DataFrame
    metrics: dict = field(default_factory=dict)

    def predict_outbreak(self, features):
        X = pd.DataFrame([features])[OUTBREAK_FEATURES]
        return float(self.outbreak.predict_proba(X)[0, 1])

    def zone_outbreak(self, zone_id, week=None):
        zw = self.zone_weather[self.zone_weather["Zone_ID"] == zone_id]
        if zw.empty:
            raise KeyError(f"Unknown zone {zone_id}")
        if week is None:
            week = int(zw["Week"].max())
        row = zw[zw["Week"] == week]
        if row.empty:
            raise KeyError(f"No data for zone {zone_id}, week {week}")
        p = self.predict_outbreak(row.iloc[0][OUTBREAK_FEATURES].to_dict())
        return {
            "zone_id": int(zone_id),
            "week": int(week),
            "probability": round(p, 4),
            "is_outbreak": bool(p >= 0.5),
            "risk_level": probability_level(p),
        }

    def all_zone_outbreaks(self, week):
        rows = self.zone_weather[self.zone_weather["Week"] == week]
        probs = self.outbreak.predict_proba(rows[OUTBREAK_FEATURES])[:, 1]
        out = rows[["Zone_ID", "Week"]].copy()
        out["probability"] = probs.round(4)
        out["is_outbreak"] = probs >= 0.5
        return out.reset_index(drop=True)

    def zone_weekly_cases(self, zone_id, week=None):
        zw = self.zone_weather[self.zone_weather["Zone_ID"] == zone_id]
        if week is None:
            week = int(zw["Week"].max())
        return int(zw.loc[zw["Week"] == week, "Actual_Cases"].iloc[0])

    def area_of_zone(self, zone_id):
        row = self.zones[self.zones["Zone_ID"] == zone_id]
        if row.empty:
            raise KeyError(f"Unknown zone {zone_id}")
        return str(row["Ward"].iloc[0])

    def patient_features(self, answers, zone_id=None):
        given = {k: v for k, v in answers.items() if v is not None}
        a = {"Age": 30, "Is_Male": 0, "Headache": 0, "Eye_Pain": 0, "Muscle_Pain": 0,
             "Rash": 0, "Joint_Pain": 0}
        for key in a:
            if key in given:
                a[key] = given[key]
        if "Gender" in given:
            a["Is_Male"] = int(str(given["Gender"]).lower() == "male")
        a["Joint_Pain"] = int(min(2, max(0, int(a["Joint_Pain"]))))

        assumed = []
        temp = given.get("Body_Temp_C")
        temp = float(temp) if temp else None
        if temp is None and given.get("Body_Temp_F"):
            temp = f_to_c(float(given["Body_Temp_F"]))
        days = int(given.get("Fever_Days") or 0)
        fever = bool(given.get("Fever")) or days > 0 or (temp is not None and temp >= 38.0)
        if temp is None:
            temp = 38.7 if fever else 37.0
            if fever:
                assumed.append(f"body temperature {c_to_f(38.7):.1f} °F")
        if fever and days <= 0:
            days = 3
            assumed.append("3 days of fever")
        elif not fever:
            days = 0
        a["_temp_given"] = temp
        a["Body_Temp_C"] = float(min(42.0, max(35.0, temp)))
        a["Fever_Days"] = int(min(14, days))

        house = given.get("House_Type", "Building")
        if house not in HOUSE_TYPES:
            raise ValueError(f"House_Type must be one of {HOUSE_TYPES}")
        a["House_Tinshed"] = int(house == "Tinshed")
        a["House_Other"] = int(house == "Other")

        if "Developed_Area" in given:
            a["Developed_Area"] = int(bool(given["Developed_Area"]))
        elif zone_id is not None:
            share = self.area_profile.loc[self.area_of_zone(zone_id), "Developed_Share"]
            a["Developed_Area"] = int(share >= 0.5)
        else:
            a["Developed_Area"] = 1

        for test in BLOOD_TESTS:
            if given.get(test) is not None:
                a[test] = float(given[test])
        a["_fever"] = fever
        a["_assumed"] = assumed
        return a

    def predict_symptoms(self, answers, zone_id=None, week=None):
        a = self.patient_features(answers, zone_id)
        has_blood = all(t in a for t in BLOOD_TESTS)
        X = pd.DataFrame([a])
        if has_blood:
            p_dengue = float(self.clinical.predict_proba(X[CLINICAL_FEATURES])[0, 1])
        elif "Platelet_Count" in a:
            p_dengue = float(self.clinical_platelet.predict_proba(X[PLATELET_FEATURES])[0, 1])
        else:
            p_dengue = float(self.symptom.predict_proba(X[SYMPTOM_FEATURES])[0, 1])

        if "Platelet_Count" in a:
            platelets = a["Platelet_Count"]
            p_low = 1.0 if platelets < LOW_PLATELETS else 0.0
        else:
            platelets = None
            p_low = float(self.platelet.predict_proba(X[SYMPTOM_FEATURES])[0, 1])

        warning = [w for w in WARNING_SIGNS if answers.get(w)]
        critical = platelets is not None and platelets < CRITICAL_PLATELETS
        hyperpyrexia = a["_temp_given"] >= DANGER_TEMP_C
        level = probability_level(p_dengue)
        long_fever = a["Fever_Days"] >= 3 or a["Body_Temp_C"] >= 39.0

        if warning:
            advice = ("Warning signs present (" + ", ".join(w.replace("_", " ").lower() for w in warning)
                      + "). Go to a hospital now: use the Emergency Finder.")
        elif critical:
            advice = (f"Your platelet count ({platelets:,.0f}) is dangerously low. "
                      "Go to a hospital now: use the Emergency Finder.")
        elif hyperpyrexia:
            advice = (f"A temperature of {c_to_f(a['_temp_given']):.1f} °F is dangerously high. "
                      "Go to a hospital now: use the Emergency Finder.")
        elif level == "High":
            advice = "High chance of dengue. See a doctor today and get an NS1 / CBC test."
        elif platelets is not None and platelets < LOW_PLATELETS:
            advice = ("Your platelets are low, which can be a sign of dengue. See a doctor today "
                      "and get an NS1 test.")
        elif level == "Medium":
            advice = ("Possible dengue. See a doctor and get an NS1 / CBC test. Drink plenty of fluids "
                      "and take only paracetamol for fever (no ibuprofen or aspirin).")
        elif long_fever:
            advice = ("Dengue looks less likely, but a fever like yours still needs a doctor's "
                      "check and a CBC / NS1 test.")
        else:
            advice = "Dengue is unlikely. Rest, drink fluids and check again if new symptoms appear."
        if platelets is not None and not critical and platelets < LOW_PLATELETS and level == "High":
            advice += " Your platelets are low: a doctor should check them every day."

        notes = []
        if a["_assumed"]:
            notes.append("You did not give " + " or ".join(
                x.split(" ", 1)[1] if x[0].isdigit() else x.rsplit(" ", 2)[0] for x in a["_assumed"])
                + ", so we assumed " + " and ".join(a["_assumed"]) + ".")
        lo, hi = TRAINED_AGE_RANGE
        if not lo <= a["Age"] <= hi:
            notes.append(f"The model was trained on patients aged {lo}-{hi}, so this result is "
                         "less reliable for your age.")
        if platelets is not None and not has_blood:
            notes.append("Add your WBC count too for the most accurate blood-test model.")
        if "WBC_Count" in a and platelets is None:
            notes.append("A WBC count alone is not used: add your platelet count from the same "
                         "report to use the blood-test model.")

        if has_blood:
            method = "symptoms + blood test"
        elif platelets is not None:
            method = "symptoms + platelet count"
        else:
            method = "symptoms only"

        return {
            "probability": round(p_dengue, 4),
            "risk_level": level,
            "method": method,
            "low_platelet_probability": round(p_low, 4),
            "platelets_measured": platelets is not None,
            "warning_signs": warning,
            "urgent": bool(warning) or critical or hyperpyrexia,
            "advice": advice,
            "notes": notes,
            "inputs": {k: v for k, v in a.items() if not k.startswith("_")},
            "disclaimer": "Not a medical diagnosis. Always consult a doctor.",
        }

    def zone_insecticide(self, zone_id):
        env = self.zone_env[self.zone_env["Zone_ID"] == zone_id]
        if env.empty:
            raise KeyError(f"Unknown zone {zone_id}")
        X = env[RESISTANCE_FEATURES]
        p = float(self.resistance.predict_proba(X)[0, 1])
        resistant = p >= 0.5
        if resistant:
            rec = ("Permethrin resistance likely. Use a non-pyrethroid adulticide "
                   "(e.g. malathion), rotate insecticide classes, and focus on "
                   "larval source reduction. Confirm with a local bioassay.")
        else:
            rec = "Permethrin is still expected to work here. Combine spraying with larval source reduction."
        return {
            "zone_id": int(zone_id),
            "resistant": bool(resistant),
            "resistance_probability": round(p, 4),
            "recommendation": rec,
        }

    def risk_zones(self):
        return self.zone_risk.copy()


def train_outbreak(weather, zones):
    data = add_weather_lags(weather, zones)
    X, y = data[OUTBREAK_FEATURES], data["Outbreak"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = logreg_pipeline().fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    metrics = classification_metrics(y_te, (prob >= 0.5).astype(int), prob)
    return model, data, metrics


def _train_classifier(X, y, alpha=REGULARISATION):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = logreg_pipeline(class_weight="balanced", alpha=alpha).fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    metrics = classification_metrics(y_te, (prob >= 0.5).astype(int), prob)
    metrics["n_train"], metrics["n_test"] = len(X_tr), len(X_te)
    return model, metrics


def train_symptom(patients):
    return _train_classifier(patients[SYMPTOM_FEATURES], patients["Has_Disease"])


def train_clinical(patients):
    return _train_classifier(patients[CLINICAL_FEATURES], patients["Has_Disease"])


def train_clinical_platelet(patients):
    return _train_classifier(patients[PLATELET_FEATURES], patients["Has_Disease"])


def train_platelet(patients):
    y = (patients["Platelet_Count"] < LOW_PLATELETS).astype(int)
    return _train_classifier(patients[SYMPTOM_FEATURES], y)


def make_area_profile(patients):
    g = patients.groupby("Area")
    return pd.DataFrame({
        "Patients": g.size(),
        "Positivity": g["Has_Disease"].mean().round(3),
        "Developed_Share": g["Developed_Area"].mean().round(3),
        "Tinshed_Share": g["House_Tinshed"].mean().round(3),
    })


def train_resistance(ento, k=None):
    k = k or RESISTANCE_K
    X, y = ento[RESISTANCE_FEATURES], ento["Permethrin_Resistant"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=k)),
    ]).fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    metrics = classification_metrics(y_te, model.predict(X_te), prob)
    zone_env = ento.groupby("Zone_ID", as_index=False)[RESISTANCE_FEATURES].mean()
    return model, zone_env, metrics


def train_risk_zones(ento, zones, k=3):
    per_zone = ento.groupby("Zone_ID", as_index=False)[RISK_FEATURES].mean()
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KMeans(n_clusters=k, n_init=10, random_state=SEED)),
    ]).fit(per_zone[RISK_FEATURES])
    labels = model.predict(per_zone[RISK_FEATURES])

    centroids = model.named_steps["scaler"].inverse_transform(
        model.named_steps["model"].cluster_centers_)
    order = np.argsort(centroids.sum(axis=1))
    names = {int(c): RISK_LEVELS[i] for i, c in enumerate(order)} if k == 3 else \
            {int(c): f"Level {i + 1}" for i, c in enumerate(order)}

    result = per_zone.copy()
    result["cluster"] = labels
    result["risk_level"] = [names[int(c)] for c in labels]
    result = result.merge(zones[["Zone_ID", "Zone_Name", "Ward", "Ward_Node",
                                 "Latitude", "Longitude"]], on="Zone_ID")
    X_scaled = model.named_steps["scaler"].transform(per_zone[RISK_FEATURES])
    metrics = {
        "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
        "inertia": round(float(model.named_steps["model"].inertia_), 4),
        "zones_per_level": result["risk_level"].value_counts().to_dict(),
    }
    return model, result, metrics


def train_all(data_dir=DATA_DIR):
    d = load_data(data_dir)
    outbreak, zone_weather, m_out = train_outbreak(d["weather_cases"], d["zones"])
    patients = d["patients_kaggle"]
    symptom, m_sym = train_symptom(patients)
    clinical, m_cli = train_clinical(patients)
    clinical_platelet, m_cpl = train_clinical_platelet(patients)
    platelet, m_plt = train_platelet(patients)
    resistance, zone_env, m_res = train_resistance(d["entomology_survey"])
    kmeans, zone_risk, m_km = train_risk_zones(d["entomology_survey"], d["zones"])
    return Models(
        outbreak=outbreak, symptom=symptom, clinical=clinical,
        clinical_platelet=clinical_platelet, platelet=platelet,
        resistance=resistance, kmeans=kmeans,
        zone_weather=zone_weather, zone_env=zone_env, zone_risk=zone_risk,
        zones=d["zones"], area_profile=make_area_profile(patients),
        metrics={"outbreak": m_out, "symptom": m_sym, "clinical": m_cli,
                 "clinical_platelet": m_cpl, "platelet": m_plt,
                 "resistance": m_res, "risk_zones": m_km},
    )


@lru_cache(maxsize=None)
def get_models(data_dir=DATA_DIR):
    return train_all(data_dir)


if __name__ == "__main__":
    m = get_models()
    print("MosquitoSafe BD - test-set metrics (20% hold-out, seed 42; patient models on real Kaggle data)")
    print("-" * 60)
    for name, met in m.metrics.items():
        print(f"{name:<12}{met}")
    print()
    print("Example zone 0, week 30 outbreak:", m.zone_outbreak(0, week=30))
    print("Example zone 0 insecticide:      ", m.zone_insecticide(0))
    print("Example patient (fever 4 days, severe joint pain, eye pain, headache):")
    print(m.predict_symptoms({"Fever": 1, "Fever_Days": 4, "Body_Temp_C": 39.2,
                              "Joint_Pain": 2, "Eye_Pain": 1, "Headache": 1, "Age": 35}, zone_id=0))
