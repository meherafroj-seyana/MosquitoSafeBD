import itertools

import numpy as np
import pytest

from ai_models import (CLINICAL_FEATURES, HOUSE_TYPES, LEAKY_LAB_TESTS, SYMPTOM_FEATURES,
                       SYMPTOMS, WARNING_SIGNS)


def test_outbreak_quality(models):
    assert models.metrics["outbreak"]["roc_auc"] > 0.95
    assert models.metrics["outbreak"]["f1"] > 0.85


def test_symptom_recall(models):
    assert models.metrics["symptom"]["recall"] > 0.85
    assert models.metrics["symptom"]["roc_auc"] > 0.90


def test_clinical_and_platelet_models(models):
    assert models.metrics["clinical"]["recall"] > 0.90
    assert models.metrics["platelet"]["recall"] > 0.70


def test_patient_models_trained_on_real_kaggle_rows(models):
    assert models.metrics["symptom"]["n_train"] + models.metrics["symptom"]["n_test"] == 1000


def test_leaky_lab_tests_never_used_as_features():
    for test in LEAKY_LAB_TESTS:
        assert test not in SYMPTOM_FEATURES and test not in CLINICAL_FEATURES


def test_resistance_accuracy(models):
    assert models.metrics["resistance"]["accuracy"] > 0.70


def test_kmeans_silhouette(models):
    assert models.metrics["risk_zones"]["silhouette"] > 0.25


def test_symptom_probabilities_in_range(models):
    rng = np.random.default_rng(0)
    for _ in range(200):
        answers = {k: int(rng.integers(0, 2)) for k in SYMPTOMS + WARNING_SIGNS + ["Fever"]}
        answers.update(Age=int(rng.integers(1, 90)), Fever_Days=int(rng.integers(0, 10)),
                       Body_Temp_C=float(rng.uniform(35.5, 41.5)),
                       Joint_Pain=int(rng.integers(0, 3)),
                       House_Type=HOUSE_TYPES[int(rng.integers(0, 3))])
        if rng.random() < 0.5:
            answers.update(Platelet_Count=int(rng.integers(20_000, 400_000)),
                           WBC_Count=int(rng.integers(1_500, 13_000)))
        r = models.predict_symptoms(answers, zone_id=int(rng.integers(0, 100)))
        for key in ("probability", "low_platelet_probability"):
            assert 0.0 <= r[key] <= 1.0
        assert r["risk_level"] in {"Low", "Medium", "High"}


def test_outbreak_probabilities_in_range(models):
    for zone, week in itertools.product(range(0, 100, 7), range(1, 53, 5)):
        r = models.zone_outbreak(zone, week)
        assert 0.0 <= r["probability"] <= 1.0
        assert r["is_outbreak"] == (r["probability"] >= 0.5)


def test_resistance_probabilities_in_range(models):
    for zone in range(100):
        r = models.zone_insecticide(zone)
        assert 0.0 <= r["resistance_probability"] <= 1.0
        assert r["recommendation"]


def test_monsoon_riskier_than_winter(models):
    winter = np.mean([models.zone_outbreak(z, 3)["probability"] for z in range(100)])
    monsoon = np.mean([models.zone_outbreak(z, 31)["probability"] for z in range(100)])
    assert monsoon > winter + 0.3


def test_classic_dengue_scores_higher_than_no_symptoms(models):
    none = models.predict_symptoms({}, zone_id=0, week=30)
    classic = models.predict_symptoms({"Fever": 1, "Fever_Days": 4, "Body_Temp_C": 39.3,
                                       "Joint_Pain": 1, "Eye_Pain": 1, "Rash": 1,
                                       "Headache": 1}, zone_id=0, week=30)
    assert classic["probability"] > none["probability"]
    assert classic["risk_level"] == "High"


def test_warning_sign_makes_result_urgent(models):
    r = models.predict_symptoms({"Fever": 1, "Bleeding": 1}, zone_id=0, week=30)
    assert r["urgent"]
    assert "Bleeding" in r["warning_signs"]
    assert "hospital" in r["advice"].lower()


def test_blood_test_switches_to_clinical_model(models):
    r = models.predict_symptoms({"Fever": 1, "Platelet_Count": 200_000, "WBC_Count": 7_000}, zone_id=0)
    assert r["method"] == "symptoms + blood test" and r["platelets_measured"]
    assert models.predict_symptoms({"Fever": 1}, zone_id=0)["method"] == "symptoms only"


def test_platelet_count_alone_changes_dengue_chance(models):
    base = {"Fever": 1, "Fever_Days": 5}
    probs = [models.predict_symptoms({**base, "Platelet_Count": p}, zone_id=0) for p in (250_000, 80_000, 40_000)]
    assert all(r["method"] == "symptoms + platelet count" for r in probs)
    assert probs[0]["probability"] < probs[1]["probability"] < probs[2]["probability"]


def test_wbc_alone_is_reported_not_used(models):
    r = models.predict_symptoms({"Fever": 1, "WBC_Count": 3_000}, zone_id=0)
    assert r["method"] == "symptoms only" and any("WBC" in n for n in r["notes"])


def test_critical_platelets_are_urgent(models):
    r = models.predict_symptoms({"Fever": 1, "Platelet_Count": 40_000, "WBC_Count": 3_000}, zone_id=0)
    assert r["urgent"] and "hospital" in r["advice"].lower()


def test_fahrenheit_input_matches_celsius(models):
    f = models.predict_symptoms({"Fever": 1, "Body_Temp_F": 102.2}, zone_id=0)
    c = models.predict_symptoms({"Fever": 1, "Body_Temp_C": 39.0}, zone_id=0)
    assert abs(f["probability"] - c["probability"]) < 1e-6
    hot = models.predict_symptoms({"Fever": 1, "Body_Temp_F": 106.0}, zone_id=0)
    assert hot["urgent"] and "°F" in hot["advice"]
    assumed = models.predict_symptoms({"Fever": 1}, zone_id=0)
    assert any("101.7 °F" in n for n in assumed["notes"])


def test_very_high_temperature_is_urgent(models):
    assert models.predict_symptoms({"Fever": 1, "Body_Temp_C": 41.5}, zone_id=0)["urgent"]


def test_assumed_values_are_reported_not_presented_as_facts(models):
    r = models.predict_symptoms({"Fever": 1}, zone_id=0)
    assert any("assumed" in n for n in r["notes"])
    assert "3 day" not in r["advice"]


def test_age_outside_training_range_is_flagged(models):
    r = models.predict_symptoms({"Age": 2, "Fever": 1}, zone_id=0)
    assert any("aged" in n for n in r["notes"])


def test_low_platelets_never_called_unlikely(models):
    r = models.predict_symptoms({"Fever": 1, "Fever_Days": 2, "Platelet_Count": 80_000}, zone_id=0)
    assert "unlikely" not in r["advice"].lower()


def test_risk_zones_cover_all_zones(models):
    rz = models.risk_zones()
    assert len(rz) == 100 and rz["Zone_ID"].is_unique
    assert set(rz["risk_level"]) == {"Low", "Medium", "High"}


def test_high_risk_cluster_has_most_mosquitoes(models):
    rz = models.risk_zones()
    total = rz["Aegypti_Count"] + rz["Albopictus_Count"]
    mean = total.groupby(rz["risk_level"]).mean()
    assert mean["Low"] < mean["Medium"] < mean["High"]


def test_unknown_zone_raises(models):
    with pytest.raises(KeyError):
        models.zone_outbreak(999)
    with pytest.raises(KeyError):
        models.zone_insecticide(999)
