import argparse
import os

import numpy as np
import pandas as pd

SEED = 42
N_ZONES = 100
N_WEEKS = 52
OUTBREAK_THRESHOLD = 50
MAX_SPEED_KMH = 40.0

ROOT = os.path.dirname(os.path.abspath(__file__))
KAGGLE_PATH = os.path.join(ROOT, "data", "kaggle_dataset-Test.csv")

AREAS = [
    ("Adabor",              23.7746, 90.3586),
    ("Badda",               23.7806, 90.4265),
    ("Banasree",            23.7637, 90.4357),
    ("Bangshal",            23.7186, 90.4040),
    ("Biman Bandar",        23.8510, 90.4080),
    ("Bosila",              23.7400, 90.3480),
    ("Cantonment",          23.8230, 90.3990),
    ("Chawkbazar",          23.7175, 90.3960),
    ("Demra",               23.7230, 90.4930),
    ("Dhanmondi",           23.7461, 90.3742),
    ("Gendaria",            23.7060, 90.4210),
    ("Gulshan",             23.7925, 90.4078),
    ("Hazaribagh",          23.7340, 90.3640),
    ("Jatrabari",           23.7104, 90.4349),
    ("Kadamtali",           23.6930, 90.4380),
    ("Kafrul",              23.7880, 90.3860),
    ("Kalabagan",           23.7490, 90.3830),
    ("Kamrangirchar",       23.7140, 90.3700),
    ("Keraniganj",          23.6980, 90.3460),
    ("Khilgaon",            23.7516, 90.4252),
    ("Khilkhet",            23.8300, 90.4220),
    ("Lalbagh",             23.7190, 90.3882),
    ("Mirpur",              23.8040, 90.3660),
    ("Mohammadpur",         23.7662, 90.3589),
    ("Motijheel",           23.7330, 90.4172),
    ("New Market",          23.7330, 90.3850),
    ("Pallabi",             23.8250, 90.3610),
    ("Paltan",              23.7365, 90.4115),
    ("Ramna",               23.7430, 90.4040),
    ("Rampura",             23.7612, 90.4214),
    ("Sabujbagh",           23.7380, 90.4320),
    ("Shahbagh",            23.7380, 90.3958),
    ("Sher-e-Bangla Nagar", 23.7700, 90.3770),
    ("Shyampur",            23.6900, 90.4270),
    ("Sutrapur",            23.7090, 90.4140),
    ("Tejgaon",             23.7640, 90.3925),
]
N_AREAS = len(AREAS)
AREA_INDEX = {name: i for i, (name, _, _) in enumerate(AREAS)}

HOSPITALS = [
    ("H1", "Hospital H1 (Shahbagh)",  "Shahbagh"),
    ("H2", "Hospital H2 (Dhanmondi)", "Dhanmondi"),
    ("H3", "Hospital H3 (Mirpur)",    "Mirpur"),
    ("H4", "Hospital H4 (Motijheel)", "Motijheel"),
    ("H5", "Hospital H5 (Khilkhet)",  "Khilkhet"),
]

KAGGLE_COLUMNS = {
    "Fever_Duration": "Fever_Days",
    "Body_Temperature": "Body_Temp_C",
    "Retro_Orbital_Pain": "Eye_Pain",
    "Myalgia": "Muscle_Pain",
    "Outcome": "Has_Disease",
}
JOINT_PAIN_LEVELS = {"Absent": 0, "Moderate": 1, "Severe": 2}
HOUSE_TYPES = ["Building", "Other", "Tinshed"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_kaggle(path=KAGGLE_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Kaggle dataset not found: {path}")
    return pd.read_csv(path)


def clean_kaggle(raw):
    df = raw.copy()
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
    df = df.dropna().drop_duplicates()

    unknown = sorted(set(df["Area"]) - set(AREA_INDEX))
    if unknown:
        raise ValueError(f"Areas missing from AREAS: {unknown}")
    bad_joint = sorted(set(df["Joint_Pain"]) - set(JOINT_PAIN_LEVELS))
    if bad_joint:
        raise ValueError(f"Unexpected Joint_Pain values: {bad_joint}")

    valid = (
        df["Age"].between(0, 120)
        & df["Body_Temperature"].between(34, 43)
        & df["Fever_Duration"].between(0, 30)
        & (df["Platelet_Count"] > 0)
        & (df["WBC_Count"] > 0)
        & df["Gender"].isin(["Male", "Female"])
        & df["AreaType"].isin(["Developed", "Undeveloped"])
        & df["HouseType"].isin(HOUSE_TYPES)
    )
    df = df[valid].rename(columns=KAGGLE_COLUMNS).reset_index(drop=True)

    out = pd.DataFrame({
        "Patient_ID": [f"K{i:04d}" for i in range(1, len(df) + 1)],
        "Age": df["Age"].astype(int),
        "Gender": df["Gender"],
        "Is_Male": (df["Gender"] == "Male").astype(int),
        "Area": df["Area"],
        "Area_Node": df["Area"].map(AREA_INDEX).astype(int),
        "Developed_Area": (df["AreaType"] == "Developed").astype(int),
        "House_Type": df["HouseType"],
        "Fever_Days": df["Fever_Days"].astype(int),
        "Body_Temp_C": df["Body_Temp_C"].astype(float),
        "Headache": df["Headache"].astype(int),
        "Eye_Pain": df["Eye_Pain"].astype(int),
        "Muscle_Pain": df["Muscle_Pain"].astype(int),
        "Rash": df["Rash"].astype(int),
        "Joint_Pain": df["Joint_Pain"].map(JOINT_PAIN_LEVELS).astype(int),
        "Platelet_Count": df["Platelet_Count"].astype(int),
        "WBC_Count": df["WBC_Count"].astype(int),
        "NS1": df["NS1"].astype(int),
        "IgM": df["IgM"].astype(int),
        "IgG": df["IgG"].astype(int),
        "Has_Disease": df["Has_Disease"].astype(int),
    })
    for h in HOUSE_TYPES:
        out[f"House_{h}"] = (out["House_Type"] == h).astype(int)
    return out


def area_profile(patients):
    g = patients.groupby("Area")
    prof = pd.DataFrame({
        "Kaggle_Patients": g.size(),
        "Area_Positivity": g["Has_Disease"].mean(),
        "Developed_Share": g["Developed_Area"].mean(),
        "Tinshed_Share": g["House_Tinshed"].mean(),
    })
    return prof.reindex([a for a, _, _ in AREAS]).fillna(
        {"Kaggle_Patients": 0, "Area_Positivity": patients["Has_Disease"].mean(),
         "Developed_Share": patients["Developed_Area"].mean(),
         "Tinshed_Share": patients["House_Tinshed"].mean()})


def _rescale(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else x * 0 + 0.5


def make_zones(rng, profile):
    dev = _rescale(profile["Developed_Share"])
    tin = _rescale(profile["Tinshed_Share"])
    rows = []
    for zone_id in range(N_ZONES):
        area_idx = zone_id % N_AREAS
        area, lat, lon = AREAS[area_idx]
        p = profile.loc[area]

        z_lat = lat + rng.normal(0, 0.004)
        z_lon = lon + rng.normal(0, 0.004)

        urban = np.clip(0.15 + 0.80 * dev[area] + rng.normal(0, 0.05), 0, 1)
        water = np.clip(0.15 + 0.70 * tin[area] + rng.normal(0, 0.05), 0, 1)
        density = int(np.clip(rng.normal(25000 + 45000 * urban, 6000), 5000, 90000))

        rows.append({
            "Zone_ID": zone_id,
            "Zone_Name": f"{area}-{zone_id // N_AREAS + 1}",
            "Ward": area,
            "Ward_Node": area_idx,
            "Latitude": round(z_lat, 5),
            "Longitude": round(z_lon, 5),
            "Urbanisation_Score": round(float(urban), 3),
            "Water_Index": round(float(water), 3),
            "Population_Density": density,
            "Area_Positivity": round(float(p["Area_Positivity"]), 3),
        })
    return pd.DataFrame(rows)


def make_weather_cases(rng, zones):
    weeks = np.arange(1, N_WEEKS + 1)
    dates = pd.date_range("2026-01-05", periods=N_WEEKS, freq="W-MON")
    months = dates.month.values

    season = np.sin((weeks - 10) / 52 * 2 * np.pi)
    monsoon = np.exp(-((weeks - 29) ** 2) / (2 * 7.0 ** 2))

    rows = []
    for _, z in zones.iterrows():
        temp = 25.5 + 5.5 * season + rng.normal(0, 1.0, N_WEEKS)
        rain = np.clip(8 + 140 * monsoon + rng.normal(0, 15, N_WEEKS), 0, None)
        hum = np.clip(62 + 25 * monsoon + rng.normal(0, 4, N_WEEKS), 35, 99)

        rain_lag = np.concatenate([np.full(2, rain[0]), rain[:-2]])
        temp_lag = np.concatenate([np.full(2, temp[0]), temp[:-2]])

        log_lambda = (
            0.9
            + 0.014 * rain_lag
            + 0.060 * (temp_lag - 25)
            + 0.015 * (hum - 60)
            + 1.20 * z["Urbanisation_Score"]
            + 0.90 * z["Water_Index"]
            + 2.00 * (z["Area_Positivity"] - 0.533)
        )
        expected = np.exp(log_lambda)
        cases = rng.negative_binomial(n=12, p=12 / (12 + expected))

        for i in range(N_WEEKS):
            rows.append({
                "Zone_ID": int(z["Zone_ID"]),
                "Week": int(weeks[i]),
                "Date": dates[i].date().isoformat(),
                "Month": int(months[i]),
                "Temperature_C": round(float(temp[i]), 1),
                "Rainfall_mm": round(float(rain[i]), 1),
                "Humidity_pct": round(float(hum[i]), 1),
                "Actual_Cases": int(cases[i]),
                "Outbreak": int(cases[i] > OUTBREAK_THRESHOLD),
            })
    return pd.DataFrame(rows)


def make_entomology(rng, zones, weather):
    merged = weather.merge(zones, on="Zone_ID")
    n = len(merged)

    rain = merged["Rainfall_mm"].values
    urban = merged["Urbanisation_Score"].values
    water = merged["Water_Index"].values

    aeg_mu = np.exp(1.5 + 0.012 * rain + 1.4 * urban + 1.0 * water)
    alb_mu = np.exp(1.2 + 0.010 * rain + 1.2 * (1 - urban) + 0.6 * water)
    aegypti = rng.poisson(aeg_mu)
    albopictus = rng.poisson(alb_mu)

    urban_meas = np.clip(urban + rng.normal(0, 0.05, n), 0, 1)
    water_meas = np.clip(water + rng.normal(0, 0.05, n), 0, 1)

    p_res = sigmoid(-8.0 + 11.0 * urban_meas + 3.0 * water_meas)
    resistant = rng.binomial(1, p_res)

    dominant = np.where(aegypti >= albopictus, "Aedes aegypti", "Aedes albopictus")

    return pd.DataFrame({
        "Sample_ID": np.arange(1, n + 1),
        "Zone_ID": merged["Zone_ID"].values,
        "Week": merged["Week"].values,
        "Aegypti_Count": aegypti,
        "Albopictus_Count": albopictus,
        "Dominant_Species": dominant,
        "Urbanisation_Score": np.round(urban_meas, 3),
        "Water_Index": np.round(water_meas, 3),
        "Permethrin_Resistant": resistant,
    })


def make_hospitals(rng):
    rows = []
    for i, (hid, name, area) in enumerate(HOSPITALS):
        beds = int(rng.integers(5, 40))
        specialist = bool(rng.random() < 0.7)
        if i == 3:
            beds = 0
        if i == 4:
            specialist = False
        rows.append({
            "Hospital_ID": hid,
            "Name": name,
            "Graph_Node": N_AREAS + i,
            "Near_Ward": area,
            "Available_Beds": beds,
            "Has_Specialist": specialist,
            "Oral_Stock": int(rng.integers(50, 300)),
            "Saline_Stock": int(rng.integers(20, 150)),
            "Injection_Stock": int(rng.integers(10, 100)),
        })
    return pd.DataFrame(rows)


def make_graph_tables(rng, hospitals):
    nodes = []
    for i, (area, lat, lon) in enumerate(AREAS):
        nodes.append({"Node_ID": i, "Name": area, "Type": "Ward", "Latitude": lat, "Longitude": lon})
    for _, h in hospitals.iterrows():
        _, lat, lon = AREAS[AREA_INDEX[h["Near_Ward"]]]
        nodes.append({
            "Node_ID": int(h["Graph_Node"]), "Name": h["Name"], "Type": "Hospital",
            "Latitude": round(lat + 0.0025, 5), "Longitude": round(lon + 0.0015, 5),
        })
    nodes = pd.DataFrame(nodes)

    lat = nodes["Latitude"].values
    lon = nodes["Longitude"].values
    n = len(nodes)
    dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])

    edge_set = set()
    for i in range(n):
        nearest = np.argsort(dist[i])[1:4]
        for j in nearest:
            edge_set.add(tuple(sorted((i, int(j)))))

    edges = []
    for a, b in sorted(edge_set):
        d = float(dist[a, b])
        speed = rng.uniform(15, MAX_SPEED_KMH)
        congestion = rng.uniform(1.0, 1.6)
        minutes = d / speed * 60 * congestion
        edges.append({
            "Source": a, "Target": b,
            "Distance_km": round(d, 3),
            "Travel_Time_min": round(minutes, 2),
        })
    edges = pd.DataFrame(edges)

    edges = _connect_components(nodes, edges, dist, rng)
    return nodes, edges


def _connect_components(nodes, edges, dist, rng):
    parent = list(range(len(nodes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(edges["Source"], edges["Target"]):
        parent[find(a)] = find(b)

    extra = []
    while len({find(i) for i in range(len(nodes))}) > 1:
        roots = {find(i) for i in range(len(nodes))}
        r0 = find(0)
        best = None
        for i in range(len(nodes)):
            for j in range(len(nodes)):
                if find(i) == r0 and find(j) != r0:
                    if best is None or dist[i, j] < dist[best]:
                        best = (i, j)
        i, j = best
        d = float(dist[i, j])
        minutes = d / rng.uniform(15, MAX_SPEED_KMH) * 60 * rng.uniform(1.0, 1.6)
        extra.append({"Source": i, "Target": j, "Distance_km": round(d, 3),
                      "Travel_Time_min": round(minutes, 2)})
        parent[find(i)] = find(j)
        if len(roots) == 1:
            break
    if extra:
        edges = pd.concat([edges, pd.DataFrame(extra)], ignore_index=True)
    return edges


def build_road_graph(nodes, edges):
    import networkx as nx

    G = nx.Graph()
    for _, r in nodes.iterrows():
        G.add_node(int(r["Node_ID"]), name=r["Name"], type=r["Type"],
                   lat=float(r["Latitude"]), lon=float(r["Longitude"]))
    for _, e in edges.iterrows():
        G.add_edge(int(e["Source"]), int(e["Target"]),
                   travel_time=float(e["Travel_Time_min"]),
                   distance=float(e["Distance_km"]))
    return G


def astar_heuristic(G):
    def h(u, v):
        a, b = G.nodes[u], G.nodes[v]
        d = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
        return float(d / MAX_SPEED_KMH * 60)
    return h


def generate_all(seed=SEED, kaggle_path=KAGGLE_PATH):
    rng = np.random.default_rng(seed)
    kaggle = clean_kaggle(load_kaggle(kaggle_path))
    profile = area_profile(kaggle)
    zones = make_zones(rng, profile)
    weather = make_weather_cases(rng, zones)
    ento = make_entomology(rng, zones, weather)
    hospitals = make_hospitals(rng)
    nodes, edges = make_graph_tables(rng, hospitals)
    return {
        "zones": zones,
        "weather_cases": weather,
        "entomology_survey": ento,
        "patients_kaggle": kaggle,
        "hospitals": hospitals,
        "graph_nodes": nodes,
        "graph_edges": edges,
    }


def _same_layout(path, df):
    try:
        old = pd.read_csv(path)
    except Exception:
        return False
    return (list(old.columns) == list(df.columns)
            and old["Hospital_ID"].tolist() == df["Hospital_ID"].tolist()
            and old["Graph_Node"].tolist() == df["Graph_Node"].tolist())


def save_all(data, out_dir="data", keep_existing=()):
    os.makedirs(out_dir, exist_ok=True)
    kept = []
    for name, df in data.items():
        path = os.path.join(out_dir, f"{name}.csv")
        if name in keep_existing and os.path.exists(path) and _same_layout(path, df):
            kept.append(name)
            continue
        df.to_csv(path, index=False)
    return kept


def print_summary(data):
    w, e = data["weather_cases"], data["entomology_survey"]
    k = data["patients_kaggle"]
    total = sum(len(df) for df in data.values())
    print("MosquitoSafe BD data (real Kaggle patients + synthetic environment, seed = %d)" % SEED)
    print("-" * 52)
    for name, df in data.items():
        print(f"{name + '.csv':<24}{len(df):>7,} rows  {df.shape[1]:>3} cols")
    print("-" * 52)
    print(f"{'Total':<24}{total:>7,} rows")
    print()
    print(f"Outbreak weeks (cases > {OUTBREAK_THRESHOLD}): {w['Outbreak'].mean():.1%}")
    print(f"Permethrin-resistant samples: {e['Permethrin_Resistant'].mean():.1%}")
    print(f"Corr(rainfall, cases):        {w['Rainfall_mm'].corr(w['Actual_Cases']):.2f}")
    print()
    print(f"Kaggle patients (real):       {len(k):,} in {k['Area'].nunique()} Dhaka areas")
    print(f"Kaggle dengue positive:       {k['Has_Disease'].mean():.1%}")
    print(f"Kaggle platelets < 100,000:   {(k['Platelet_Count'] < 100_000).mean():.1%}")
    print(f"Kaggle NS1 = Outcome:         {(k['NS1'] == k['Has_Disease']).mean():.1%}  (leakage: not used as a feature)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MosquitoSafe BD synthetic data")
    parser.add_argument("--out", default="data", help="output folder (default: data)")
    parser.add_argument("--reset", action="store_true",
                        help="also overwrite hospitals.csv (discards staff edits)")
    args = parser.parse_args()

    datasets = generate_all()
    kept = save_all(datasets, args.out, keep_existing=() if args.reset else ("hospitals",))
    print_summary(datasets)
    print(f"\nSaved CSV files to ./{args.out}/")
    if kept:
        print(f"Kept existing {', '.join(k + '.csv' for k in kept)} (staff edits). "
              "Use --reset to regenerate it.")
