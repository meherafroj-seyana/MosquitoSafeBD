import shutil

import pytest
from streamlit.testing.v1 import AppTest

import storage
from tests.conftest import DATA_DIR, ROOT

APP = f"{ROOT}/app.py"


@pytest.fixture()
def temp_storage(tmp_path, monkeypatch):
    shutil.copy(f"{DATA_DIR}/hospitals.csv", tmp_path / "hospitals.csv")
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    return tmp_path


def run(role, week=30):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(role)
    at.sidebar.slider[0].set_value(week)
    at.run()
    return at


@pytest.mark.parametrize("role", ["Citizen", "Health Official", "Hospital Staff"])
@pytest.mark.parametrize("week", [3, 30])
def test_role_view_runs(temp_storage, role, week):
    at = run(role, week)
    assert not at.exception, at.exception
    assert at.title[0].value == role


def test_symptom_checker_urgent_shows_route(temp_storage):
    at = run("Citizen")
    next(sb for sb in at.selectbox if sb.label == "Your area").set_value(0)
    labels = {cb.label: cb for cb in at.checkbox}
    labels["Fever"].check()
    labels["Bleeding gums / nose"].check()
    at.button[0].click()
    at.run()
    assert not at.exception, at.exception
    assert any("Warning signs" in m.value for m in at.markdown)
    assert any(m.label == "Travel time" for m in at.metric)


def test_order_then_fulfil(temp_storage):
    at = run("Citizen")
    at.text_input[0].input("Test User")
    submit = next(b for b in at.button if b.label == "Place order")
    submit.click()
    at.run()
    assert not at.exception, at.exception
    assert len(storage.load_orders()) == 1

    at = run("Hospital Staff")
    assert not at.exception, at.exception
    fulfil = next(b for b in at.button if b.label == "Fulfil")
    fulfil.click()
    at.run()
    assert storage.load_orders().iloc[0]["Status"] == "Fulfilled"
