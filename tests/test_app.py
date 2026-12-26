"""End-to-end über Streamlits AppTest: Standardseite, jeder Button, jeder Regler an Minimum und Maximum, jede Form, jede Lernereinstellung, der teuerste Fall."""

import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import bsz_constants as C
import bsz_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))


def _app(run=True) -> AppTest:
    at = AppTest.from_file(APP_PATH)
    if run:
        at.run(timeout=TIMEOUT)
        assert not at.exception, [str(e) for e in at.exception]
    return at


def test_die_seite_zeigt_alle_abschnitte_und_verdikte():
    at = _app()
    texte = [m.value for m in at.markdown]
    for kopf in ("## 1️⃣ Der Roboter und sein Bonus", "## 2️⃣ Wo kippt es?", "## 3️⃣ Dasselbe, anders gebaut: Was kostet das Wegfahren?", "## 4️⃣ Findet der Lerner die Schleife?"):
        assert kopf in texte
    assert "🚧 Wo die Annahmen enden" in [s.value for s in at.subheader]
    assert len(at.metric) == 4
    assert len(at.success) + len(at.info) + len(at.warning) + len(at.error) >= 4
    assert len(at.dataframe) == 2
    assert len(at.get("plotly_chart")) == 5


def test_die_aufklappbaren_teile_und_ihre_reihenfolge():
    labels = [e.label for e in _app().expander]
    assert labels[:2] == ["💬 In einfachen Worten", "So ist die Demo aufgebaut"]
    assert any(l.startswith("🧮 Beispiel von Hand") for l in labels) and any(l.startswith("📚 Mehr für Fachleute") for l in labels)
    assert labels[-1] == "📐 Mathematische Formulierung"


def test_startseite_zeigt_die_schleife_und_die_formel():
    at = _app()
    assert [m.value for m in at.metric][-1] == "2,236"
    assert any("gibt das Ziel auf" in e.value for e in at.error)
    assert any("Über der Schwelle findet der Roboter die Schleife" in e.value for e in at.error)


def test_jeder_button_laeuft_durch():
    n = len(_app().button)
    assert n == len(C.PRESETS) + 2
    for index in range(n):
        at = _app()
        label = at.button[index].label
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("key", ["raster_slider", "b_slider"])
@pytest.mark.parametrize("kante", ["min", "max"])
def test_schieberegler_an_den_grenzen(key, kante):
    at = _app()
    s = at.sidebar.slider(key=key)
    s.set_value(s.min if kante == "min" else s.max).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("p", C.P_WERTE)
def test_jedes_rutschen(p):
    at = _app()
    at.sidebar.select_slider(key="p_slider").set_value(p).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("seed", [0, C.SEED_MAX])
def test_kleinster_und_groesster_seed(seed):
    at = _app()
    at.sidebar.number_input(key="seed_input").set_value(seed).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("form", list(C.FORMEN))
def test_jede_form_bei_kleinem_und_grossem_bonus(form):
    for b in (0.25, 6.0):
        at = _app()
        at.sidebar.selectbox(key="form_select").set_value(form)
        at.sidebar.slider(key="b_slider").set_value(b).run(timeout=TIMEOUT)
        assert not at.exception, (form, b, [str(e) for e in at.exception])


def test_bonus_null_gibt_den_besten_weg():
    at = _app()
    at.sidebar.slider(key="b_slider").set_value(0.0).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("Ohne Bonus fährt der Roboter den besten Weg" in m.value for m in at.info)


@pytest.mark.parametrize("einstellung", list(C.LERNER_EINSTELLUNGEN))
def test_jede_lernereinstellung_bei_beiden_rutschwerten(einstellung):
    at = _app()
    at.selectbox(key="lerner_select").set_value(einstellung).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    for p in C.LERNER_P:
        at.radio(key="lerner_p").set_value(p).run(timeout=TIMEOUT)
        assert not at.exception, (einstellung, p, [str(e) for e in at.exception])


@pytest.mark.parametrize("episoden", [C.LIVE_EPISODEN_MIN, C.LIVE_EPISODEN_MAX])
def test_live_lerner_an_den_grenzen(episoden):
    at = _app()
    at.slider(key="live_episoden").set_value(episoden)
    at.sidebar.slider(key="raster_slider").set_value(C.RASTER_MIN)
    at.button(key="live_knopf").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any(m.value.startswith(f"Nach {episoden} Episoden") for m in at.markdown)


def test_live_lerner_zeigt_den_hinweis_nach_geaenderter_seitenleiste():
    at = _app()
    at.slider(key="live_episoden").set_value(C.LIVE_EPISODEN_MIN)
    at.button(key="live_knopf").click().run(timeout=TIMEOUT)
    at.sidebar.slider(key="b_slider").set_value(1.0).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("alten Einstellungen" in i.value for i in at.info)


def test_teuerster_fall_unter_zwei_minuten():
    """Alle Regler am Maximum (Raster 14, Rutschen 0,2, Bonus 6, größter Seed, Form mit Abzug 0,9, 500 Episoden) und der Live-Lerner: CPU-Zeit unter zwei Minuten."""
    at = _app()
    at.sidebar.slider(key="raster_slider").set_value(C.RASTER_MAX)
    at.sidebar.select_slider(key="p_slider").set_value(C.P_WERTE[-1])
    at.sidebar.number_input(key="seed_input").set_value(C.SEED_MAX)
    at.sidebar.slider(key="b_slider").set_value(C.B_MAX)
    at.sidebar.selectbox(key="form_select").set_value("abzug90")
    at.slider(key="live_episoden").set_value(C.LIVE_EPISODEN_MAX)
    start = time.process_time()
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    at.button(key="live_knopf").click().run(timeout=TIMEOUT)
    dauer = time.process_time() - start
    assert not at.exception, [str(e) for e in at.exception]
    assert dauer < 120, f"{dauer:.0f} s"


def test_alle_setting_specs_stehen_in_der_seitenleiste():
    at = _app()
    assert all(any(w.key == k for art in ("slider", "select_slider", "number_input", "selectbox") for w in getattr(at.sidebar, art)) for k in P.SETTING_SPECS)
