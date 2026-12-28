"""
app.py
======
MosquitoSafe BD - Streamlit dashboard.

Run:   streamlit run app.py      ->  http://localhost:8501

Three role views (pick one in the sidebar):
    Citizen          Symptom Checker, Emergency Finder, Medicine Order
    Health Official  Risk Map, Outbreak Predictor, Insecticide Advisor, Spray Planner
    Hospital Staff   Capacity, Inventory, Order Fulfilment

The app calls ai_models / optimization / storage directly, so it works
without the API.  Hospital and order changes go to data/*.csv, which the API
reads too, so both always show the same state.

Look and feel (CSS, KPI cards, badges, chart theme) lives in ui.py; this file
only decides what to show.  Theme colours and font: .streamlit/config.toml.
"""

import os
import datetime as dt

import altair as alt
import folium
import pandas as pd
import streamlit as st
from folium.plugins import Fullscreen
from streamlit_folium import st_folium

import storage
import ui
from ai_models import OUTBREAK_FEATURES, RESISTANCE_K, get_models
from optimization import (DEFAULT_MAX_DEPTH, N_WARDS, SPRAY_MIN_PER_WARD, greedy_spray_route,
                          load_graph, plan_spray_route, route_to_hospital,
                          ward_risk_from_zones)

FAVICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "favicon.png")
st.set_page_config(page_title="MosquitoSafe BD", page_icon=FAVICON, layout="wide")
ui.inject_css()
ui.enable_altair_theme()

# ---------------------------------------------------------------------------
# Colours (dataviz reference palette; risk uses status colours + text labels)
# ---------------------------------------------------------------------------
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}
RISK_COLOR = {"Low": STATUS["good"], "Medium": STATUS["warning"], "High": STATUS["critical"]}
RISK_TONE = {"Low": "good", "Medium": "warning", "High": "critical"}
SERIES_1 = "#257de0"      # blue: main route / single series
SERIES_2 = "#f47230"      # orange: comparison route
ROAD = "#9aa7b8"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DHAKA = (23.775, 90.395)
ITEM_LABEL = {"oral": "Oral medication", "saline": "IV saline", "injection": "Injection"}
JOINT_LABELS = ["None", "Moderate", "Severe"]
HOUSE_LABEL = {"Building": "Building / flat", "Tinshed": "Tin-shed house", "Other": "Other"}
ROLES = ["Citizen", "Health Official", "Hospital Staff"]
ROLE_ICON = {"Citizen": "person", "Health Official": "monitoring", "Hospital Staff": "local_hospital"}

# Free basemap (no API key): Esri light-grey canvas + place-name labels
TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
LABELS = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
TILE_ATTR = "&copy; Esri, &copy; OpenStreetMap contributors"


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training models...")
def models():
    return get_models()


@st.cache_resource
def graph():
    return load_graph()


@st.cache_data
def zone_options():
    z = models().zones
    return {int(r.Zone_ID): f"{r.Zone_Name} (zone {r.Zone_ID})" for r in z.itertuples()}


def nice_time(stamp):
    t = pd.to_datetime(stamp, errors="coerce")
    return str(stamp) if pd.isna(t) else t.strftime("%d %b %Y, %H:%M")


@st.cache_data
def area_options():
    z = models().zones.sort_values("Zone_ID")
    first = z.groupby("Ward")["Zone_ID"].first()
    return {int(first[a]): a for a in sorted(first.index)}


@st.cache_data
def all_insecticide():
    df = pd.DataFrame([models().zone_insecticide(z) for z in models().zones["Zone_ID"]])
    return df.rename(columns={"zone_id": "Zone_ID"})


@st.cache_data
def zone_year(zone_id):
    """Outbreak probability + actual cases for every week of one zone."""
    m = models()
    zw = m.zone_weather[m.zone_weather["Zone_ID"] == zone_id].sort_values("Week").copy()
    zw["Probability"] = m.outbreak.predict_proba(zw[OUTBREAK_FEATURES])[:, 1]
    return zw


def week_date(week):
    return (dt.date(2026, 1, 5) + dt.timedelta(weeks=week - 1)).strftime("%d %b %Y")


def prob_color(p):
    return SEQ_BLUE[min(int(p * len(SEQ_BLUE)), len(SEQ_BLUE) - 1)]


def hospital_status(row):
    if row["Available_Beds"] <= 0:
        return "Full", STATUS["critical"]
    if not row["Has_Specialist"]:
        return "No specialist", STATUS["warning"]
    return "Ready", STATUS["good"]


def card(key):
    """A white rounded card (styled in ui.CSS via the 'card' key prefix)."""
    return st.container(border=True, key=f"card-{key}")


# ---------------------------------------------------------------------------
# Map helpers
# ---------------------------------------------------------------------------
def base_map(zoom=12):
    m = folium.Map(location=DHAKA, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer(TILES, attr=TILE_ATTR, name="Base", max_zoom=16).add_to(m)
    folium.TileLayer(LABELS, attr=TILE_ATTR, name="Labels", overlay=True, max_zoom=16).add_to(m)
    Fullscreen(position="topright").add_to(m)
    G = graph()
    for a, b, d in G.edges(data=True):
        folium.PolyLine([(G.nodes[a]["lat"], G.nodes[a]["lon"]), (G.nodes[b]["lat"], G.nodes[b]["lon"])],
                        color=ROAD, weight=2, opacity=0.7,
                        tooltip=f"{d['travel_time']:.1f} min").add_to(m)
    return m


def add_hospitals(m, hospitals):
    G = graph()
    for _, h in hospitals.iterrows():
        n = G.nodes[int(h["Graph_Node"])]
        label, color = hospital_status(h)
        folium.CircleMarker(
            (n["lat"], n["lon"]), radius=10, color="#ffffff", weight=3, fill=True,
            fill_color=color, fill_opacity=1,
            tooltip=f"<b>{h['Name']}</b><br>{label} · {h['Available_Beds']} beds",
        ).add_to(m)


def add_path(m, path, color, label, weight=5):
    G = graph()
    pts = [(G.nodes[n]["lat"], G.nodes[n]["lon"]) for n in path]
    if len(pts) > 1:
        folium.PolyLine(pts, color=color, weight=weight, opacity=0.95, tooltip=label).add_to(m)
    folium.CircleMarker(pts[0], radius=8, color="#ffffff", weight=3, fill=True,
                        fill_color=color, fill_opacity=1,
                        tooltip=f"Start: {G.nodes[path[0]]['name']}").add_to(m)


def show_map(m, key, height=480):
    st_folium(m, key=key, height=height, use_container_width=True, returned_objects=[])


def show_route(result, key):
    """Recommended-hospital card + route map."""
    if result is None:
        ui.alert("No hospital has a free bed right now. Call 999 / 16263 (Shastho Batayon).", "critical", "emergency")
        return
    left, right = st.columns([2, 3], gap="medium")
    with left:
        with card(f"{key}-hero"):
            ui.card_title("Recommended hospital", "local_hospital")
            status = (ui.badge("Specialist rule relaxed", "warning", "warning") if result.relaxed
                      else ui.badge("Free bed + specialist", "good", "check_circle"))
            st.html(f'<div style="margin:4px 0 8px 0">{status}</div>')
            st.metric("Hospital", result.hospital_name)
            c2, c3 = st.columns(2)
            c2.metric("Travel time", f"{result.travel_time:.0f} min")
            c3.metric("Stops", len(result.path) - 1)
            st.html('<div class="card-sub" style="margin-top:10px">Route (A* search)</div>')
            ui.route_steps(result.path_names)
            if result.relaxed:
                ui.alert("No hospital with a free bed has a specialist on duty right now, "
                         "so this is the nearest hospital with a free bed.", "warning")
            with st.expander("Other hospitals that qualify"):
                st.dataframe(pd.DataFrame(result.candidates, columns=["Hospital", "Travel time (min)"]),
                             hide_index=True, width="stretch")
    with right:
        with card(f"{key}-map"):
            m = base_map()
            add_hospitals(m, storage.load_hospitals())
            add_path(m, result.path, SERIES_1, f"Route: {result.travel_time:.1f} min")
            show_map(m, key, 430)
            ui.legend([(SERIES_1, "Your route"), (STATUS["good"], "Ready"),
                       (STATUS["warning"], "No specialist"), (STATUS["critical"], "Full")])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
M = models()
ZONES = zone_options()
AREAS = area_options()

with st.sidebar:
    ui.sidebar_brand()
    ui.sidebar_label("Navigation")
    role = st.radio("I am a...", ROLES, label_visibility="collapsed")
    ui.radio_icons([ROLE_ICON[r] for r in ROLES])
    ui.sidebar_label("Time")
    week = st.slider("Current week (2026)", 1, 52, 30,
                     help="All predictions use this week's weather and case counts.")
    st.html(f'<span class="sb-chip">Week {week} · starts {week_date(week)}</span>')
    ui.sidebar_label("Model status")
    mt = M.metrics
    ui.sidebar_models_card([
        ("Symptoms", "recall", f"{mt['symptom']['recall']:.3f}"),
        ("Blood test", "recall", f"{mt['clinical']['recall']:.3f}"),
        ("Low platelets", "recall", f"{mt['platelet']['recall']:.3f}"),
        ("Outbreak", "ROC-AUC", f"{mt['outbreak']['roc_auc']:.3f}"),
        ("Resistance", "accuracy", f"{mt['resistance']['accuracy']:.3f}"),
        ("Risk zones", "silhouette", f"{mt['risk_zones']['silhouette']:.3f}"),
    ], n_models=6)
    ui.sidebar_disclaimer()

HEADER_CHIPS = [("calendar_month", f"Week {week} · {week_date(week)}"),
                ("database", "Real patients (Kaggle) + synthetic environment"),
                ("location_on", "Dhaka · 36 areas")]


# ===========================================================================
# CITIZEN
# ===========================================================================
def citizen_view():
    ui.page_header("Citizen", "Check your symptoms, find the right hospital, and order medicine.",
                   HEADER_CHIPS)
    tab_sym, tab_er, tab_med = st.tabs(["Symptom Checker", "Emergency Finder", "Medicine Order"])
    ui.tab_icons(["stethoscope", "emergency", "medication"])

    # ---- Symptom checker ---------------------------------------------------
    with tab_sym:
        with st.form("symptoms", border=False):
            with card("sym-zone"):
                ui.card_title("Where do you live?", "location_on",
                              "Used to find your nearest hospital if you need one.")
                zone = st.selectbox("Your area", list(AREAS), format_func=AREAS.get, index=None,
                                    placeholder="Select your area", key="sym_zone",
                                    label_visibility="collapsed")
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1, card("sym-symptoms"):
                ui.card_title("Fever & symptoms", "thermometer")
                fever = st.checkbox("Fever")
                temp = st.number_input("Temperature (°F)", 93.0, 111.0, value=None, step=0.1, format="%.1f",
                                       placeholder="Not measured (normal is 98.6)", key="nostep_temp",
                                       help="Fever starts at 100.4 °F. 105.8 °F or more is an emergency.")
                fever_days = st.number_input("Days of fever", 0, 30, value=None, placeholder="Not sure",
                                             key="nostep_days")
                headache = st.checkbox("Headache")
                eye = st.checkbox("Pain behind the eyes")
                muscle = st.checkbox("Muscle or body pain")
                rash = st.checkbox("Skin rash")
                joint = st.radio("Joint pain", JOINT_LABELS, horizontal=True)
            with c2, card("sym-warning"):
                ui.card_title("Danger signs", "warning", "Tick any you have: they need a hospital now.")
                abdo = st.checkbox("Severe stomach pain")
                bleed = st.checkbox("Bleeding gums / nose")
                pvomit = st.checkbox("Vomiting again and again")
                ui.card_title("About you", "person")
                a1, a2 = st.columns(2)
                age = a1.number_input("Age", 0, 120, 30)
                gender = a2.selectbox("Gender", ["Female", "Male"])
                house = st.selectbox("Home type", list(HOUSE_LABEL), format_func=HOUSE_LABEL.get)
            with c3, card("sym-blood"):
                ui.card_title("Blood test (optional)", "bloodtype",
                              "From a recent CBC report. Leave empty if you don't have one.")
                platelets = st.number_input("Platelet count (per µL)", 1_000, 1_000_000, value=None,
                                            step=1_000, placeholder="e.g. 150000", key="nostep_plt")
                wbc = st.number_input("WBC count (per µL)", 100, 100_000, value=None, step=100,
                                      placeholder="e.g. 6500", key="nostep_wbc")
                st.caption("Normal platelets: 150,000–450,000. Below 100,000 is low.")
            submitted = st.form_submit_button("Check my risk", type="primary", key="btn_check")
        ui.button_icon("btn_check", "neurology")

        nothing_entered = submitted and not any([fever, headache, eye, muscle, rash, joint != "None",
                                                 abdo, bleed, pvomit, temp, fever_days, platelets, wbc])
        if nothing_entered:
            st.session_state.pop("sym_result", None)
            ui.alert("Tick the symptoms you have (or enter a temperature or blood test) first, "
                     "then press **Check my risk**.", "info", "touch_app")
        if submitted and not nothing_entered:
            answers = {
                "Fever": int(fever), "Headache": int(headache), "Eye_Pain": int(eye),
                "Muscle_Pain": int(muscle), "Rash": int(rash),
                "Joint_Pain": JOINT_LABELS.index(joint),
                "Abdominal_Pain": int(abdo), "Bleeding": int(bleed), "Persistent_Vomiting": int(pvomit),
                "Age": int(age), "Gender": gender, "House_Type": house,
                "Body_Temp_F": temp, "Fever_Days": fever_days,
                "Platelet_Count": platelets, "WBC_Count": wbc,
            }
            st.session_state.sym_result = (M.predict_symptoms(answers, zone_id=zone, week=week), zone)

        if "sym_result" in st.session_state:
            r, zone = st.session_state.sym_result
            with card("sym-result"):
                ui.card_title("Your result", "neurology",
                              f"Logistic regression trained on 1,000 real Dhaka patients · {r['method']}.")
                c1, c2, c3 = st.columns([1.1, 1.1, 1.6], gap="medium")
                c1.html(ui.prob_ring(r["probability"], "Chance of dengue", RISK_TONE[r["risk_level"]],
                                     ui.badge(f"{r['risk_level']} risk", RISK_TONE[r["risk_level"]])))
                if r["urgent"]:
                    c1.caption("The danger sign needs a hospital whatever the dengue chance.")
                if r["platelets_measured"]:
                    plt = r["inputs"]["Platelet_Count"]
                    low = plt < 100_000
                    c2.html(f'<div class="card-sub">Your platelet count</div>'
                            f'<div class="hero-name">{plt:,.0f}</div>'
                            + ui.badge("Low" if low else "Normal range", "critical" if low else "good"))
                else:
                    p_low = r["low_platelet_probability"]
                    c2.html(ui.prob_ring(p_low, "Chance of low platelets",
                                         "critical" if p_low >= 0.6 else ("warning" if p_low >= 0.3 else "good"),
                                         "Below 100,000. A CBC test confirms it."))
                with c3:
                    if r["warning_signs"]:
                        st.html("<div class='card-sub'>Danger signs reported</div>" + " ".join(
                            ui.badge(w.replace("_", " "), "critical", "error") for w in r["warning_signs"]))
                    if r["urgent"]:
                        ui.alert(r["advice"], "critical", "emergency")
                    elif r["risk_level"] == "High":
                        ui.alert(r["advice"], "warning", "priority_high")
                    else:
                        ui.alert(r["advice"], "info")
                    for note in r["notes"]:
                        ui.note(note)
                    st.caption(r["disclaimer"])
            if r["urgent"]:
                st.subheader("Nearest hospital that can take you")
                if zone is None:
                    ui.alert("Select your area at the top of the form and press **Check my risk** "
                               "again to see the nearest hospital and the route. Emergency: call 999.",
                             "warning", "location_on")
                else:
                    start = int(M.zones.loc[M.zones["Zone_ID"] == zone, "Ward_Node"].iloc[0])
                    show_route(route_to_hospital(start, graph(), storage.load_hospitals()), "sym_route")

    # ---- Emergency finder ----------------------------------------------------
    with tab_er:
        with card("er-pick"):
            ui.card_title("Emergency Finder", "emergency",
                          "Nearest hospital with a free bed and a specialist on duty (constraint "
                          "satisfaction), then the fastest road route (A* search).")
            zone = st.selectbox("Your area", list(AREAS), format_func=AREAS.get, index=None,
                                placeholder="Select your area", key="er_zone")
        if zone is None:
            ui.alert("Select your area above to see the nearest hospital that can take you.",
                     "info", "location_on")
        else:
            start = int(M.zones.loc[M.zones["Zone_ID"] == zone, "Ward_Node"].iloc[0])
            show_route(route_to_hospital(start, graph(), storage.load_hospitals()), "er_route")

    # ---- Medicine order --------------------------------------------------------
    with tab_med:
        hospitals = storage.load_hospitals()
        left, right = st.columns([3, 2], gap="medium")
        with left:
            with card("order-form"):
                ui.card_title("Place an order", "shopping_cart",
                              "Staff fulfil it from the hospital's stock.")
                with st.form("order", clear_on_submit=True, border=False):
                    hid = st.selectbox("Hospital", hospitals["Hospital_ID"],
                                       format_func=lambda h: hospitals.set_index("Hospital_ID").loc[h, "Name"])
                    item = st.radio("Item", list(ITEM_LABEL), format_func=ITEM_LABEL.get, horizontal=True)
                    qty = st.number_input("Quantity", 1, 1000, 1)
                    name = st.text_input("Your name", placeholder="e.g. Rahim Uddin")
                    contact = st.text_input("Phone (optional)", placeholder="e.g. 01712-345678")
                    if st.form_submit_button("Place order", type="primary"):
                        try:
                            o = storage.create_order(hid, item, qty, name, contact)
                            ui.alert(f"Order **#{o['Order_ID']}** placed. Status: Pending. "
                                     "Keep the number to track it.", "good")
                        except storage.StorageError as e:
                            ui.alert(str(e), "critical")
            with card("order-stock"):
                ui.card_title("Stock available now", "inventory_2")
                st.dataframe(hospitals[["Name", "Oral_Stock", "Saline_Stock", "Injection_Stock"]]
                             .rename(columns={"Oral_Stock": "Oral", "Saline_Stock": "Saline",
                                              "Injection_Stock": "Injection"}),
                             hide_index=True, width="stretch")
        with right, card("order-track"):
            ui.card_title("Track an order", "local_shipping")
            oid = st.number_input("Order number", 1, step=1)
            orders = storage.load_orders()
            match = orders[orders["Order_ID"].astype(int) == int(oid)] if not orders.empty else orders
            if match.empty:
                st.caption("No order with that number yet.")
            else:
                o = match.iloc[0]
                tone, ico = {"Pending": ("warning", "hourglass_top"), "Fulfilled": ("good", "check_circle"),
                             "Rejected": ("critical", "cancel")}[o["Status"]]
                st.html(f'<div style="margin:6px 0">{ui.badge(o["Status"], tone, ico)}</div>'
                        f'<div style="font-weight:600;font-size:1rem">{int(o["Quantity"])} × '
                        f'{ui.esc(ITEM_LABEL[o["Item"]])} from {ui.esc(o["Hospital_ID"])}</div>')
                st.caption(f"Placed {nice_time(o['Created_At'])} · updated {nice_time(o['Updated_At'])}")


# ===========================================================================
# HEALTH OFFICIAL
# ===========================================================================
def official_view():
    ui.page_header("Health Official",
                   "Zone risk, outbreak forecasts, insecticide resistance and spray planning.",
                   HEADER_CHIPS)
    rz = M.risk_zones()
    outbreaks = M.all_zone_outbreaks(week)
    ins = all_insecticide()

    n_high = int((rz["risk_level"] == "High").sum())
    n_out = int(outbreaks["is_outbreak"].sum())
    n_res = int(ins["resistant"].sum())
    beds = int(storage.load_hospitals()["Available_Beds"].sum())
    ui.kpi_cards([
        dict(label="High-risk zones (K-Means)", value=n_high, note="out of 100 zones",
             icon="crisis_alert", tone="critical"),
        dict(label=f"Predicted outbreaks, week {week}", value=n_out,
             note="zones with P(cases > 50) ≥ 50%", icon="trending_up",
             tone="warning" if n_out else "good"),
        dict(label="Permethrin-resistant zones", value=n_res, note=f"KNN, k = {RESISTANCE_K}",
             icon="science", tone="info"),
        dict(label="Free hospital beds", value=beds, note="across 5 hospitals, live",
             icon="bed", tone="good" if beds else "critical"),
    ])

    tab_map, tab_out, tab_ins, tab_spray = st.tabs(
        ["Risk Map", "Outbreak Predictor", "Insecticide Advisor", "Spray Planner"])
    ui.tab_icons(["map", "query_stats", "science", "route"])

    # ---- Risk map ------------------------------------------------------------
    with tab_map:
        data = rz.merge(outbreaks[["Zone_ID", "probability"]], on="Zone_ID")
        left, right = st.columns([3, 1.25], gap="medium")
        with left, card("riskmap"):
            ui.card_title("Zone risk map", "map")
            mode = st.segmented_control("Colour zones by",
                                        ["Risk group (K-Means)", f"Outbreak chance, week {week}"],
                                        default="Risk group (K-Means)")
            m = base_map()
            for _, z in data.iterrows():
                if mode and mode.startswith("Outbreak"):
                    color = prob_color(z["probability"])
                else:
                    color = RISK_COLOR[z["risk_level"]]
                folium.CircleMarker(
                    (z["Latitude"], z["Longitude"]), radius=8, color="#ffffff", weight=2,
                    fill=True, fill_color=color, fill_opacity=0.95,
                    tooltip=(f"<b>{z['Zone_Name']}</b><br>{z['risk_level']} risk group<br>"
                             f"Outbreak chance (week {week}): {z['probability']:.0%}<br>"
                             f"Aegypti {z['Aegypti_Count']:.0f} · Albopictus {z['Albopictus_Count']:.0f} per trap"),
                ).add_to(m)
            show_map(m, "risk_map", 520)
            if mode and mode.startswith("Outbreak"):
                ui.legend([(c, f"{i / len(SEQ_BLUE):.0%}–{(i + 1) / len(SEQ_BLUE):.0%}")
                           for i, c in enumerate(SEQ_BLUE)])
            else:
                ui.legend([(RISK_COLOR[l], f"{l} ({int((rz['risk_level'] == l).sum())} zones)")
                           for l in RISK_COLOR])
                st.caption("K-Means (k = 3) groups zones by their average weekly *Aedes aegypti* and "
                           "*Aedes albopictus* trap counts.")
        with right:
            with card("risk-top"):
                ui.card_title("Highest outbreak chance", "local_fire_department", f"Week {week}, top 10 zones")
                top = data.sort_values("probability", ascending=False).head(10)
                ui.rank_list([(z["Zone_Name"], z["probability"], f"{z['probability']:.0%}")
                              for _, z in top.iterrows()], SERIES_1)
            with card("risk-groups"):
                ui.card_title("Risk groups", "donut_small")
                for lvl in ["High", "Medium", "Low"]:
                    sub = rz[rz["risk_level"] == lvl]
                    st.html(f'<div style="display:flex;justify-content:space-between;align-items:center;'
                            f'padding:5px 0">{ui.badge(lvl, RISK_TONE[lvl])}<span style="font-size:0.82rem;'
                            f'color:#5b6b80">{len(sub)} zones · {sub["Aegypti_Count"].mean():.0f} aegypti / trap'
                            f'</span></div>')
        with st.expander("Table view"):
            st.dataframe(data[["Zone_ID", "Zone_Name", "Ward", "risk_level", "probability",
                               "Aegypti_Count", "Albopictus_Count"]]
                         .rename(columns={"risk_level": "Risk group", "probability": "Outbreak chance",
                                          "Aegypti_Count": "Aegypti / trap", "Albopictus_Count": "Albopictus / trap"})
                         .round(2), hide_index=True, width="stretch")

    # ---- Outbreak predictor ---------------------------------------------------
    with tab_out:
        zone = st.selectbox("Zone", list(ZONES), format_func=ZONES.get, key="out_zone")
        res = M.zone_outbreak(zone, week)
        yr = zone_year(zone)
        c1, c2 = st.columns([1, 2.3], gap="medium")
        with c1, card("out-now"):
            ui.card_title(f"Week {week} forecast", "query_stats")
            st.html(ui.prob_ring(res["probability"], "Outbreak chance", RISK_TONE[res["risk_level"]],
                                 ui.badge(f"{res['risk_level']} risk", RISK_TONE[res["risk_level"]])))
            actual = int(yr.loc[yr["Week"] == week, "Actual_Cases"].iloc[0])
            st.metric("Actual cases that week", actual,
                      "outbreak (> 50)" if actual > 50 else "no outbreak", delta_color="off")
        with c2, card("out-year"):
            ui.card_title("The year at a glance", "timeline",
                          "Dashed red line: outbreak threshold (50 cases). Dashed grey line: selected week.")
            rule = alt.Chart(pd.DataFrame({"Week": [week]})).mark_rule(color="#64748b", strokeDash=[4, 4]).encode(x="Week")
            prob = alt.Chart(yr).mark_line(color=SERIES_1, strokeWidth=2, point=alt.OverlayMarkDef(size=30, color=SERIES_1)).encode(
                x=alt.X("Week:Q", scale=alt.Scale(domain=[1, 52], nice=False)),
                y=alt.Y("Probability:Q", title="Outbreak chance", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                tooltip=[alt.Tooltip("Week:Q"), alt.Tooltip("Date:N"),
                         alt.Tooltip("Probability:Q", format=".0%"), alt.Tooltip("Actual_Cases:Q", title="Actual cases")],
            ).properties(height=200, title="Predicted outbreak chance across 2026")
            cases = alt.Chart(yr).mark_bar(color=SERIES_1, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
                x=alt.X("Week:Q", scale=alt.Scale(domain=[1, 52], nice=False)),
                y=alt.Y("Actual_Cases:Q", title="Cases"),
                tooltip=["Week:Q", alt.Tooltip("Actual_Cases:Q", title="Actual cases")],
            ).properties(height=140, title="Actual weekly cases")
            threshold = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(color=STATUS["critical"], strokeDash=[4, 4]).encode(y="y")
            st.altair_chart(prob + rule, width="stretch")
            st.altair_chart(cases + threshold + rule, width="stretch")

        with card("out-whatif"):
            ui.card_title("What if the weather changes?", "tune",
                          "Move the sliders to see how the logistic regression reacts. Cases follow "
                          "weather by about 2 weeks, so the earlier rainfall matters most.")
            row = yr[yr["Week"] == week].iloc[0]
            s1, s2, s3, s4, s5 = st.columns(5)
            f = {
                "Temperature_C": s1.slider("Temp now (°C)", 15.0, 38.0, float(row["Temperature_C"])),
                "Rainfall_mm": s2.slider("Rain now (mm)", 0.0, 250.0, float(row["Rainfall_mm"])),
                "Humidity_pct": s3.slider("Humidity (%)", 35.0, 99.0, float(row["Humidity_pct"])),
                "Temperature_lag2": s4.slider("Temp 2 weeks ago", 15.0, 38.0, float(row["Temperature_lag2"])),
                "Rainfall_lag2": s5.slider("Rain 2 weeks ago", 0.0, 250.0, float(row["Rainfall_lag2"])),
                "Urbanisation_Score": float(row["Urbanisation_Score"]),
                "Water_Index": float(row["Water_Index"]),
            }
            p = M.predict_outbreak(f)
            st.metric("Outbreak chance with these values", f"{p:.0%}",
                      f"{p - res['probability']:+.0%} vs actual weather")

    # ---- Insecticide advisor --------------------------------------------------
    with tab_ins:
        c1, c2 = st.columns([1, 1.3], gap="medium")
        with c1, card("ins-verdict"):
            ui.card_title("Insecticide Advisor", "science",
                          f"KNN (k = {RESISTANCE_K}) predicts from a zone's urbanisation and water index "
                          "whether its mosquitoes resist permethrin, the most-used spray.")
            zone = st.selectbox("Zone", list(ZONES), format_func=ZONES.get, key="ins_zone")
            r = M.zone_insecticide(zone)
            if r["resistant"]:
                ui.alert(f"**Resistant** ({r['resistance_probability']:.0%} of nearest samples)\n\n"
                         + r["recommendation"], "critical", "gpp_bad")
            else:
                ui.alert(f"**Susceptible** ({1 - r['resistance_probability']:.0%} of nearest samples)\n\n"
                         + r["recommendation"], "good", "verified_user")
            env = M.zone_env[M.zone_env["Zone_ID"] == zone].iloc[0]
            e1, e2 = st.columns(2)
            e1.metric("Urbanisation", f"{env['Urbanisation_Score']:.2f}")
            e2.metric("Water index", f"{env['Water_Index']:.2f}")
        with c2, card("ins-map"):
            ui.card_title("Resistance across Dhaka", "map")
            data = ins.merge(M.zones[["Zone_ID", "Zone_Name", "Latitude", "Longitude"]], on="Zone_ID")
            m = base_map(11)
            for _, z in data.iterrows():
                folium.CircleMarker(
                    (z["Latitude"], z["Longitude"]), radius=6, color="#ffffff", weight=2, fill=True,
                    fill_color=STATUS["critical"] if z["resistant"] else STATUS["good"], fill_opacity=0.95,
                    tooltip=f"<b>{z['Zone_Name']}</b><br>{'Resistant' if z['resistant'] else 'Susceptible'}"
                            f" ({z['resistance_probability']:.0%})",
                ).add_to(m)
            show_map(m, "ins_map", 420)
            ui.legend([(STATUS["critical"], f"Resistant ({int(data['resistant'].sum())})"),
                       (STATUS["good"], f"Susceptible ({int((~data['resistant']).sum())})")])

    # ---- Spray planner ----------------------------------------------------------
    with tab_spray:
        G = graph()
        wards = {n: G.nodes[n]["name"] for n in range(N_WARDS)}
        with card("spray-controls"):
            ui.card_title("Spray Planner", "route",
                          f"Plans a spray route through high-risk wards. Cost = travel time + "
                          f"{SPRAY_MIN_PER_WARD} min per ward sprayed. Ward risk = sum of its zones "
                          f"(High 3, Medium 1, Low 0).")
            c1, c2, c3 = st.columns(3)
            start = c1.selectbox("Start ward (depot)", list(wards), format_func=wards.get)
            budget = c2.slider("Time budget (min)", 15, 300, 120, 15)
            depth = c3.slider("Max road segments (depth limit)", 3, 10, DEFAULT_MAX_DEPTH)
        risk = ward_risk_from_zones(rz)
        enum = plan_spray_route(start, risk, budget=budget, max_depth=depth, G=G)
        greedy = greedy_spray_route(start, risk, budget=budget, G=G)

        left, right = st.columns([3, 2], gap="medium")
        with left, card("spray-map"):
            ui.card_title("Routes on the map", "map")
            m = base_map()
            for n in range(N_WARDS):
                if risk.get(n, 0) > 0:
                    folium.CircleMarker((G.nodes[n]["lat"], G.nodes[n]["lon"]), radius=4 + risk[n],
                                        color="#ffffff", weight=2, fill=True, fill_color="#64748b",
                                        fill_opacity=0.35, tooltip=f"{wards[n]}: risk {risk[n]:.0f}").add_to(m)
            add_path(m, greedy.path, SERIES_2, "Greedy route", weight=4)
            add_path(m, enum.path, SERIES_1, "Path enumeration route", weight=6)
            show_map(m, "spray_map", 480)
            ui.legend([(SERIES_1, "Path enumeration"), (SERIES_2, "Greedy baseline"),
                       ("#b8c2cf", "Ward risk (circle size)")])
        with right:
            with card("spray-compare"):
                ui.card_title("Method comparison", "compare_arrows")
                st.html("".join(ui.method_card(p.algorithm, colr, [
                    ("Risk covered", f"{p.risk_covered:g}"), ("Wards sprayed", str(len(p.sprayed))),
                    ("Cost (min)", f"{p.cost:.0f} / {budget}"), ("Routes checked", f"{p.paths_checked:,}")])
                    for p, colr in [(enum, SERIES_1), (greedy, SERIES_2)]))
                st.html('<div class="card-sub" style="margin-top:10px">Path enumeration route</div>')
                ui.route_steps(enum.path_names)
                st.html('<div class="card-sub" style="margin-top:8px">Greedy route</div>')
                ui.route_steps(greedy.path_names)
                with st.expander("Full comparison table"):
                    table = pd.DataFrame([{
                        "Method": p.algorithm, "Risk covered": p.risk_covered,
                        "Wards sprayed": len(p.sprayed), "Cost (min)": p.cost,
                        "Routes checked": p.paths_checked, "Runtime (ms)": round(p.runtime_ms, 1),
                    } for p in (enum, greedy)])
                    st.dataframe(table, hide_index=True, width="stretch")
            with card("spray-wardrisk"):
                wr = pd.DataFrame({"Ward": [wards[n] for n in risk], "Risk": list(risk.values())})
                st.altair_chart(
                    alt.Chart(wr).mark_bar(color=SERIES_1, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                        x=alt.X("Risk:Q"), y=alt.Y("Ward:N", sort="-x", title=None),
                        tooltip=["Ward", "Risk"]).properties(height=360, title="Ward risk score"),
                    width="stretch")


# ===========================================================================
# HOSPITAL STAFF
# ===========================================================================
def staff_view():
    ui.page_header("Hospital Staff",
                   "Keep beds and stock up to date: the Emergency Finder uses them immediately.",
                   HEADER_CHIPS)
    hospitals = storage.load_hospitals()
    names = hospitals.set_index("Hospital_ID")["Name"].to_dict()
    if "staff_flash" in st.session_state:
        st.toast(st.session_state.pop("staff_flash"))
    hid = st.selectbox("Your hospital", list(names), format_func=names.get)
    h = hospitals.set_index("Hospital_ID").loc[hid]
    label, _ = hospital_status(h)

    ui.kpi_cards([
        dict(label="Free beds", value=int(h["Available_Beds"]), note="used by the CSP",
             icon="bed", tone="good" if h["Available_Beds"] > 0 else "critical"),
        dict(label="Specialist", value="On duty" if h["Has_Specialist"] else "Off duty",
             note="required by the strict CSP", icon="stethoscope",
             tone="good" if h["Has_Specialist"] else "warning"),
        dict(label="Oral stock", value=int(h["Oral_Stock"]), note="units", icon="pill", tone="info"),
        dict(label="Saline stock", value=int(h["Saline_Stock"]), note="units", icon="water_drop", tone="info"),
        dict(label="Injection stock", value=int(h["Injection_Stock"]), note="units", icon="syringe", tone="info"),
    ])
    ui.alert(f"Status for the Emergency Finder: **{label}**"
             + ("" if label == "Ready" else " (patients will only be sent here if no ready hospital exists)"
                if label == "No specialist" else " (no patients will be sent here)"),
             {"Ready": "good", "No specialist": "warning", "Full": "critical"}[label])

    tab_cap, tab_orders = st.tabs(["Capacity & Inventory", "Order Fulfilment"])
    ui.tab_icons(["bed", "inventory_2"])

    with tab_cap:
        left, right = st.columns([3, 2], gap="medium")
        with left, card("cap-form"):
            ui.card_title("Update capacity and stock", "edit_note")
            with st.form("capacity", border=False):
                a, b = st.columns(2)
                beds = a.number_input("Free beds", 0, 1000, int(h["Available_Beds"]))
                spec = b.toggle("Specialist on duty", bool(h["Has_Specialist"]))
                a, b, c3 = st.columns(3)
                oral = a.number_input("Oral medication", 0, 100000, int(h["Oral_Stock"]))
                saline = b.number_input("IV saline", 0, 100000, int(h["Saline_Stock"]))
                inj = c3.number_input("Injections", 0, 100000, int(h["Injection_Stock"]))
                save = st.form_submit_button("Save", type="primary", key="btn_save")
                ui.button_icon("btn_save", "save")
                if save:
                    storage.update_hospital(hid, beds=beds, has_specialist=spec, oral_stock=oral,
                                            saline_stock=saline, injection_stock=inj)
                    st.session_state.staff_flash = "Saved. The Emergency Finder uses the new numbers now."
                    st.rerun()
        with right, card("cap-stock"):
            ui.card_title("Inventory levels", "inventory_2",
                          "Bar length is relative to the best-stocked hospital for that item.")
            for item, col in [("Oral medication", "Oral_Stock"), ("IV saline", "Saline_Stock"),
                              ("Injections", "Injection_Stock")]:
                ui.stock_bars([(item, int(h[col]), SERIES_1)], int(hospitals[col].max()))

    with tab_orders:
        orders = storage.load_orders()
        mine = orders[orders["Hospital_ID"] == hid] if not orders.empty else orders
        pending = mine[mine["Status"] == "Pending"] if not mine.empty else mine
        with card("orders-pending"):
            ui.card_title(f"Pending orders ({len(pending)})", "pending_actions")
            if pending.empty:
                st.caption("Nothing to fulfil.")
            for _, o in pending.iterrows():
                stock_col = storage.ITEMS[o["Item"]]
                enough = int(h[stock_col]) >= int(o["Quantity"])
                with st.container(border=True):
                    c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="center")
                    c1.html(f'<div style="font-weight:700">#{int(o["Order_ID"])} · {int(o["Quantity"])} × '
                            f'{ui.esc(ITEM_LABEL[o["Item"]])} {ui.badge("Pending", "warning", "hourglass_top")}</div>'
                            f'<div class="card-sub">{ui.esc(o["Customer_Name"])} {ui.esc(o["Contact"])} · '
                            f'{ui.esc(nice_time(o["Created_At"]))}</div>'
                            + ("" if enough else ui.badge(f"Only {int(h[stock_col])} in stock", "critical", "error")))
                    for col, label, status, kw in [(c2, "Fulfil", "Fulfilled", dict(disabled=not enough, type="primary")),
                                                   (c3, "Reject", "Rejected", {})]:
                        if col.button(label, key=f"{label[0].lower()}{o['Order_ID']}", **kw):
                            try:
                                storage.set_order_status(int(o["Order_ID"]), status)
                                st.session_state.staff_flash = (f"Order #{int(o['Order_ID'])} {status.lower()}."
                                                                + (" Stock updated." if status == "Fulfilled" else ""))
                            except storage.StorageError as e:
                                st.session_state.staff_flash = str(e)
                            st.rerun()
        with card("orders-history"):
            ui.card_title("History", "history")
            done = mine[mine["Status"] != "Pending"] if not mine.empty else mine
            if done.empty:
                st.caption("No fulfilled or rejected orders yet.")
            else:
                hist = done.drop(columns=["Hospital_ID"]).copy()
                hist["Item"] = hist["Item"].map(ITEM_LABEL)
                for col in ("Created_At", "Updated_At"):
                    hist[col] = hist[col].map(nice_time)
                st.dataframe(hist.rename(columns={"Order_ID": "Order", "Created_At": "Placed",
                                                  "Customer_Name": "Customer", "Updated_At": "Updated"}),
                             hide_index=True, width="stretch")


{"Citizen": citizen_view, "Health Official": official_view, "Hospital Staff": staff_view}[role]()
