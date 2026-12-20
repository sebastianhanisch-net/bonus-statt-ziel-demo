"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, jeder Regler der Seitenleiste in SETTING_SPECS, Permalink."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bsz_constants as C
import bsz_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "multiselect", "radio", "toggle", "checkbox", "text_input")
ZUM_START = [n for n, pr in C.PRESETS.items() if (pr["raster"], pr["p"], pr["seed"], pr["b"], pr["form"]) == (C.DEFAULT_RASTER, C.DEFAULT_P, C.DEFAULT_SEED, C.DEFAULT_B, C.DEFAULT_FORM)]


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _anderer_wert(key, regler):
    if key == "form_select":
        return "pot" if regler.value != "pot" else "nur"
    spec = P.SETTING_SPECS[key]
    return spec.hi if regler.value != spec.hi else spec.lo


def test_der_startzustand_ist_genau_ein_preset():
    assert len(ZUM_START) == 1


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_das_passende_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == ZUM_START


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    assert not at.exception
    pr = C.PRESETS[name]
    assert _regler(at, "raster_slider").value == pr["raster"] and _regler(at, "b_slider").value == pr["b"]
    assert _regler(at, "p_slider").value == pr["p"] and _regler(at, "form_select").value == pr["form"] and _regler(at, "seed_input").value == pr["seed"]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    regler = _regler(at, state_key)
    regler.set_value(_anderer_wert(state_key, regler)).run()
    assert not at.exception
    assert "primary" not in _typen(at).values()
    name = list(C.PRESETS)[0]
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_regler_des_hauptbereichs_stehen_nicht_in_der_seitenleiste():
    at = _app()
    assert {w.key for w in at.main.selectbox} >= {"lerner_select"} and at.main.radio(key="lerner_p")
    assert "lerner_select" not in P.SETTING_SPECS and "lerner_p" not in P.SETTING_SPECS


def test_permalink_setzt_die_regler():
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in {"r": "7", "p": "0.1", "seed": "11", "b": "4.5", "f": "abzug50"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    assert at.sidebar.slider(key="raster_slider").value == 7 and at.sidebar.select_slider(key="p_slider").value == 0.1
    assert at.sidebar.number_input(key="seed_input").value == 11 and at.sidebar.slider(key="b_slider").value == 4.5
    assert at.sidebar.selectbox(key="form_select").value == "abzug50"


def test_permalink_mit_unsinn_und_ausserhalb_der_grenzen():
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in {"r": "99", "p": "0.13", "seed": "-5", "b": "abc", "f": "quatsch"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    assert at.sidebar.slider(key="raster_slider").value == C.RASTER_MAX and at.sidebar.select_slider(key="p_slider").value == 0.1
    assert at.sidebar.number_input(key="seed_input").value == 0 and at.sidebar.slider(key="b_slider").value == C.DEFAULT_B
    assert at.sidebar.selectbox(key="form_select").value == C.DEFAULT_FORM
