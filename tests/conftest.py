import os

import pytest

from data_generator import generate_all, save_all

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
REQUIRED = ["zones", "weather_cases", "entomology_survey", "patients_kaggle",
            "hospitals", "graph_nodes", "graph_edges"]


@pytest.fixture(scope="session", autouse=True)
def ensure_data():
    if not all(os.path.exists(os.path.join(DATA_DIR, f"{n}.csv")) for n in REQUIRED):
        save_all(generate_all(), DATA_DIR, keep_existing=("hospitals",))


@pytest.fixture(scope="session")
def data():
    return generate_all()


@pytest.fixture(scope="session")
def models():
    from ai_models import get_models
    return get_models()


@pytest.fixture(scope="session")
def graph():
    from optimization import load_graph
    return load_graph()


@pytest.fixture()
def hospitals():
    from data_generator import generate_all as gen
    h = gen()["hospitals"].copy()
    h["Has_Specialist"] = h["Has_Specialist"].astype(bool)
    return h
