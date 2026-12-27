import pytest
import networkx as nx
import numpy as np
import pandas as pd

from data_generator import (MAX_SPEED_KMH, N_AREAS, OUTBREAK_THRESHOLD, build_road_graph,
                            generate_all)


def test_same_seed_gives_same_data(data):
    again = generate_all()
    for name in data:
        pd.testing.assert_frame_equal(data[name], again[name], obj=name)


def test_different_seed_gives_different_data(data):
    other = generate_all(seed=7)
    assert not data["weather_cases"].equals(other["weather_cases"])


def test_row_counts(data):
    assert len(data["zones"]) == 100
    assert len(data["weather_cases"]) == 100 * 52
    assert len(data["entomology_survey"]) == 100 * 52
    assert len(data["patients_kaggle"]) == 1000
    assert "patients" not in data
    assert len(data["hospitals"]) == 5
    assert len(data["graph_nodes"]) == N_AREAS + 5


def test_outbreak_label_matches_threshold(data):
    w = data["weather_cases"]
    assert (w["Outbreak"] == (w["Actual_Cases"] > OUTBREAK_THRESHOLD).astype(int)).all()


def test_values_in_valid_ranges(data):
    z, w = data["zones"], data["weather_cases"]
    assert z["Urbanisation_Score"].between(0, 1).all()
    assert z["Water_Index"].between(0, 1).all()
    assert (w["Rainfall_mm"] >= 0).all()
    assert w["Humidity_pct"].between(0, 100).all()
    assert (w["Actual_Cases"] >= 0).all()


def test_area_positivity_links_real_data_to_cases(data):
    z = data["zones"].merge(
        data["weather_cases"].groupby("Zone_ID", as_index=False)["Actual_Cases"].mean(), on="Zone_ID")
    assert z["Area_Positivity"].corr(z["Actual_Cases"]) > 0.3


def test_rain_drives_cases(data):
    w = data["weather_cases"]
    assert w["Rainfall_mm"].corr(w["Actual_Cases"]) > 0.5


def test_hard_hospital_cases_exist(data):
    h = data["hospitals"].set_index("Hospital_ID")
    assert h.loc["H4", "Available_Beds"] == 0
    assert not h.loc["H5", "Has_Specialist"]
    assert h.loc["H5", "Available_Beds"] > 0


def test_graph_connected(data):
    G = build_road_graph(data["graph_nodes"], data["graph_edges"])
    assert nx.is_connected(G)


def test_edge_times_keep_heuristic_admissible(data):
    e = data["graph_edges"]
    fastest = e["Distance_km"] / MAX_SPEED_KMH * 60
    assert (e["Travel_Time_min"] >= fastest - 0.02).all()


def test_kaggle_patients_cleaned(data):
    k = data["patients_kaggle"]
    assert len(k) == 1000 and k["Patient_ID"].is_unique
    assert k["Area_Node"].between(0, N_AREAS - 1).all()
    assert set(k["Joint_Pain"]) <= {0, 1, 2}
    for col in ["Is_Male", "Developed_Area", "Headache", "Eye_Pain", "Muscle_Pain", "Rash",
                "NS1", "IgM", "IgG", "Has_Disease"]:
        assert set(k[col]) <= {0, 1}, col
    assert (k[["House_Building", "House_Other", "House_Tinshed"]].sum(axis=1) == 1).all()
    assert not k.isna().any().any()


def test_zones_and_graph_use_kaggle_areas(data):
    areas = set(data["patients_kaggle"]["Area"])
    assert set(data["zones"]["Ward"]) == areas
    wards = data["graph_nodes"].query("Type == 'Ward'")
    assert set(wards["Name"]) == areas
    assert set(data["hospitals"]["Near_Ward"]) <= areas


def test_clean_rejects_unknown_area():
    from data_generator import clean_kaggle, load_kaggle
    raw = load_kaggle().head(5).copy()
    raw.loc[0, "Area"] = "Atlantis"
    with pytest.raises(ValueError, match="Atlantis"):
        clean_kaggle(raw)
